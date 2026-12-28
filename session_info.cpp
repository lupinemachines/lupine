#include "client_api.h"
#include "session_info_internal.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda.h>

#include "client_routing.h"
#include "codegen/gen_rpc_ids.h"
#include "rpc.h"
#include "transport.h"

namespace {

constexpr uint16_t kDefaultLupinePort = 14833;
constexpr const char *kSnapshotSemantics = "point_in_time_snapshot";

static_assert(sizeof(lupine_server_info_v1) == 104,
              "lupine_server_info_v1 ABI size changed unexpectedly");
static_assert(sizeof(lupine_device_info_v1) == 72,
              "lupine_device_info_v1 ABI size changed unexpectedly");
static_assert(sizeof(lupine_session_info_v1) == 64,
              "lupine_session_info_v1 ABI size changed unexpectedly");

struct cached_device_metadata {
  bool populated = false;
  std::string name;
  std::string uuid;
  std::string pci_bus_id;
  uint64_t total_memory_bytes = 0;
  int32_t cc_major = 0;
  int32_t cc_minor = 0;
};

struct session_info_cache_state {
  std::mutex mutex;
  uint64_t open_generation = 0;
  uint64_t table_generation = 0;
  std::unordered_map<uint32_t, cached_device_metadata> devices;
  std::unordered_map<uint32_t, int32_t> driver_versions;
};

session_info_cache_state &metadata_cache() {
  static auto *cache = new session_info_cache_state();
  return *cache;
}

void ensure_cache_generation_locked(session_info_cache_state &cache,
                                    uint64_t open_gen, uint64_t table_gen) {
  if (cache.open_generation != open_gen ||
      cache.table_generation != table_gen) {
    cache.open_generation = open_gen;
    cache.table_generation = table_gen;
    cache.devices.clear();
    cache.driver_versions.clear();
  }
}

struct session_info_allocation : lupine_session_info_v1 {
  std::vector<lupine_server_info_v1> server_storage;
  std::vector<lupine_device_info_v1> device_storage;
  // std::deque never invalidates pointers to existing elements on push_back.
  std::deque<std::string> string_storage;

  session_info_allocation() : lupine_session_info_v1{} {}

  const char *intern(std::string value) {
    string_storage.push_back(std::move(value));
    return string_storage.back().c_str();
  }
};

std::string trim_ascii(std::string value) {
  size_t begin = 0;
  while (begin < value.size() &&
         std::isspace(static_cast<unsigned char>(value[begin]))) {
    ++begin;
  }
  size_t end = value.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(value[end - 1]))) {
    --end;
  }
  return value.substr(begin, end - begin);
}

uint16_t parse_port(const std::string &raw_port) {
  if (raw_port.empty()) {
    return 0;
  }
  char *end = nullptr;
  unsigned long parsed = strtoul(raw_port.c_str(), &end, 10);
  if (end == raw_port.c_str() || parsed > 65535ul) {
    return 0;
  }
  return static_cast<uint16_t>(parsed);
}

bool query_remote_driver_version(conn_t *conn, int32_t *out_version) {
  if (conn == nullptr || out_version == nullptr) {
    return false;
  }
  int version = 0;
  uint8_t present = 1;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, RPC_cuDriverGetVersion, RPC_SCOPE_NONE) <
          0 ||
      rpc_write(conn, &present, sizeof(present)) < 0 ||
      rpc_write(conn, &version, sizeof(version)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &version, sizeof(version)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0) {
    return false;
  }
  if (rc != CUDA_SUCCESS) {
    return false;
  }
  *out_version = static_cast<int32_t>(version);
  return true;
}

bool query_remote_device_name(conn_t *conn, CUdevice dev, std::string *out) {
  char name[256] = {};
  int len = static_cast<int>(sizeof(name));
  uint8_t name_null = 0;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, RPC_cuDeviceGetName, RPC_SCOPE_NONE) <
          0 ||
      rpc_write(conn, &len, sizeof(len)) < 0 ||
      rpc_write(conn, &name_null, sizeof(name_null)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, name, sizeof(name)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0) {
    return false;
  }
  if (rc != CUDA_SUCCESS) {
    return false;
  }
  name[sizeof(name) - 1] = '\0';
  *out = name;
  return true;
}

bool query_remote_device_uuid(conn_t *conn, CUdevice dev, std::string *out) {
  CUuuid uuid = {};
  uint8_t uuid_null = 0;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, RPC_cuDeviceGetUuid_v2, RPC_SCOPE_NONE) <
          0 ||
      rpc_write(conn, &uuid_null, sizeof(uuid_null)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &uuid, sizeof(uuid.bytes)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0) {
    return false;
  }
  if (rc != CUDA_SUCCESS) {
    return false;
  }
  *out = lupine_format_gpu_uuid(
      reinterpret_cast<const unsigned char *>(uuid.bytes));
  return true;
}

bool query_remote_device_total_mem(conn_t *conn, CUdevice dev, uint64_t *out) {
  size_t bytes = 0;
  uint8_t present = 1;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, RPC_cuDeviceTotalMem_v2,
                                 RPC_SCOPE_NONE) < 0 ||
      rpc_write(conn, &present, sizeof(present)) < 0 ||
      rpc_write(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0) {
    return false;
  }
  if (rc != CUDA_SUCCESS) {
    return false;
  }
  *out = static_cast<uint64_t>(bytes);
  return true;
}

bool query_remote_device_pci_bus_id(conn_t *conn, CUdevice dev,
                                    std::string *out) {
  char bus_id[64] = {};
  int len = static_cast<int>(sizeof(bus_id));
  uint8_t is_null = 0;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, RPC_cuDeviceGetPCIBusId,
                                 RPC_SCOPE_NONE) < 0 ||
      rpc_write(conn, &len, sizeof(len)) < 0 ||
      rpc_write(conn, &is_null, sizeof(is_null)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, bus_id, sizeof(bus_id)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0) {
    return false;
  }
  if (rc != CUDA_SUCCESS) {
    return false;
  }
  bus_id[sizeof(bus_id) - 1] = '\0';
  *out = bus_id;
  return true;
}

bool query_remote_device_attr(conn_t *conn, CUdevice dev,
                              CUdevice_attribute attrib, int32_t *out) {
  int val = 0;
  uint8_t present = 1;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, RPC_cuDeviceGetAttribute,
                                 RPC_SCOPE_NONE) < 0 ||
      rpc_write(conn, &present, sizeof(present)) < 0 ||
      rpc_write(conn, &val, sizeof(val)) < 0 ||
      rpc_write(conn, &attrib, sizeof(attrib)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &val, sizeof(val)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0) {
    return false;
  }
  if (rc != CUDA_SUCCESS) {
    return false;
  }
  *out = static_cast<int32_t>(val);
  return true;
}

cached_device_metadata query_local_device_metadata(CUdevice local_device) {
  cached_device_metadata meta;
  char name[256] = {};
  if (lupine_call_real_cuda_fn("cuDeviceGetName", name,
                               static_cast<int>(sizeof(name)),
                               local_device) == CUDA_SUCCESS) {
    name[sizeof(name) - 1] = '\0';
    meta.name = name;
  }
  CUuuid uuid = {};
  if (lupine_call_real_cuda_fn("cuDeviceGetUuid_v2", &uuid, local_device) ==
      CUDA_SUCCESS) {
    meta.uuid = lupine_format_gpu_uuid(
        reinterpret_cast<const unsigned char *>(uuid.bytes));
  }
  size_t total_mem = 0;
  if (lupine_call_real_cuda_fn("cuDeviceTotalMem_v2", &total_mem,
                               local_device) == CUDA_SUCCESS) {
    meta.total_memory_bytes = static_cast<uint64_t>(total_mem);
  }
  char bus_id[64] = {};
  if (lupine_call_real_cuda_fn("cuDeviceGetPCIBusId", bus_id,
                               static_cast<int>(sizeof(bus_id)),
                               local_device) == CUDA_SUCCESS) {
    bus_id[sizeof(bus_id) - 1] = '\0';
    meta.pci_bus_id = bus_id;
  }
  int major = 0;
  int minor = 0;
  if (lupine_call_real_cuda_fn("cuDeviceGetAttribute", &major,
                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                               local_device) == CUDA_SUCCESS &&
      lupine_call_real_cuda_fn("cuDeviceGetAttribute", &minor,
                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                               local_device) == CUDA_SUCCESS) {
    meta.cc_major = major;
    meta.cc_minor = minor;
  }
  meta.populated = true;
  return meta;
}

cached_device_metadata query_remote_device_metadata(conn_t *conn,
                                                    CUdevice remote_device) {
  cached_device_metadata meta;
  if (conn == nullptr) {
    return meta;
  }
  (void)query_remote_device_name(conn, remote_device, &meta.name);
  (void)query_remote_device_uuid(conn, remote_device, &meta.uuid);
  (void)query_remote_device_total_mem(conn, remote_device,
                                      &meta.total_memory_bytes);
  (void)query_remote_device_pci_bus_id(conn, remote_device, &meta.pci_bus_id);
  int32_t major = 0;
  int32_t minor = 0;
  if (query_remote_device_attr(conn, remote_device,
                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                               &major) &&
      query_remote_device_attr(conn, remote_device,
                               CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                               &minor)) {
    meta.cc_major = major;
    meta.cc_minor = minor;
  }
  meta.populated = !meta.name.empty() || !meta.uuid.empty() ||
                   meta.total_memory_bytes != 0;
  return meta;
}

bool server_allows_rpc(const lupine_client_server_snapshot &srv) {
  return srv.conn != nullptr && !srv.closed && srv.h2.active &&
         !srv.h2.transport_failed && !srv.h2.checkpoint_pending &&
         !srv.h2.requests_paused;
}

} // namespace

lupine_sanitized_endpoint
lupine_sanitize_endpoint(const std::string &raw_host,
                         const std::string &raw_port) {
  lupine_sanitized_endpoint out;
  std::string host = trim_ascii(raw_host);
  if (host.rfind("https://", 0) == 0) {
    host.erase(0, 8);
  } else if (host.rfind("http://", 0) == 0) {
    host.erase(0, 7);
  }
  // Drop any fragment, query, or path that may carry tokens/parameters.
  size_t cut = host.find_first_of("/?#");
  if (cut != std::string::npos) {
    host.erase(cut);
  }
  // Drop any userinfo credentials ("user:pass@host").
  size_t at = host.rfind('@');
  if (at != std::string::npos) {
    host.erase(0, at + 1);
  }
  host = trim_ascii(host);

  std::string port_str = trim_ascii(raw_port);
  size_t port_cut = port_str.find_first_of("/?#");
  if (port_cut != std::string::npos) {
    port_str.erase(port_cut);
  }

  // Handle bracketed IPv6 literal (with optional embedded port).
  if (!host.empty() && host.front() == '[') {
    size_t close = host.find(']');
    if (close != std::string::npos) {
      if (port_str.empty() && close + 1 < host.size() &&
          host[close + 1] == ':') {
        port_str = host.substr(close + 2);
      }
      host = host.substr(1, close - 1);
    }
  } else {
    size_t first_colon = host.find(':');
    if (first_colon != std::string::npos &&
        first_colon == host.rfind(':')) {
      if (port_str.empty()) {
        port_str = host.substr(first_colon + 1);
      }
      host.erase(first_colon);
    }
  }

  out.host = std::move(host);
  out.port = parse_port(port_str);
  if (out.host.empty()) {
    return out;
  }
  const bool ipv6 = out.host.find(':') != std::string::npos;
  if (out.port != 0 && out.port != kDefaultLupinePort) {
    out.label = (ipv6 ? "[" + out.host + "]" : out.host) + ":" +
                std::to_string(out.port);
  } else {
    out.label = out.host;
  }
  return out;
}

std::string lupine_format_gpu_uuid(const unsigned char bytes[16]) {
  static constexpr char kHex[] = "0123456789abcdef";
  if (bytes == nullptr) {
    return {};
  }
  std::string out;
  out.reserve(40);
  out.append("GPU-");
  for (size_t i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) {
      out.push_back('-');
    }
    out.push_back(kHex[bytes[i] >> 4]);
    out.push_back(kHex[bytes[i] & 0x0f]);
  }
  return out;
}

lupine_health_state_v1 lupine_derive_session_health(
    const lupine_server_info_v1 *servers, uint32_t server_count,
    bool local_cuda_available, uint32_t local_device_count) {
  if (server_count == 0) {
    return (local_cuda_available && local_device_count > 0)
               ? LUPINE_HEALTH_HEALTHY
               : LUPINE_HEALTH_DISCONNECTED;
  }
  uint32_t healthy = 0;
  uint32_t degraded = 0;
  uint32_t draining = 0;
  uint32_t disconnected = 0;
  for (uint32_t i = 0; i < server_count; ++i) {
    switch (servers[i].health) {
    case LUPINE_HEALTH_HEALTHY:
      ++healthy;
      break;
    case LUPINE_HEALTH_DEGRADED:
      ++degraded;
      break;
    case LUPINE_HEALTH_DRAINING:
      ++draining;
      break;
    case LUPINE_HEALTH_DISCONNECTED:
      ++disconnected;
      break;
    default:
      ++degraded;
      break;
    }
  }
  if (draining > 0) {
    return LUPINE_HEALTH_DRAINING;
  }
  if (disconnected == server_count && local_device_count == 0) {
    return LUPINE_HEALTH_DISCONNECTED;
  }
  if (disconnected > 0 || degraded > 0) {
    return LUPINE_HEALTH_DEGRADED;
  }
  return healthy == server_count ? LUPINE_HEALTH_HEALTHY
                                 : LUPINE_HEALTH_UNKNOWN;
}

extern "C" LUPINE_CLIENT_API int
lupine_session_info_capture_v1(uint32_t flags,
                               lupine_session_info_v1 **out_info) {
  if (out_info == nullptr) {
    return -EINVAL;
  }
  *out_info = nullptr;
  if ((flags & ~LUPINE_SESSION_INFO_NO_CONNECT) != 0) {
    return -EINVAL;
  }

  const bool allow_connect = (flags & LUPINE_SESSION_INFO_NO_CONNECT) == 0;
  if (allow_connect) {
    // Ensure CUDA driver state on all configured servers (and local driver if
    // present) is initialized before enumerating the virtual device table.
    // cuInit(0) is idempotent and cached per connection.
    (void)cuInit(0);
  }

  // Snapshot the exact virtual device table used by CUDA routing.
  const std::vector<lupine_virtual_device_mapping> virtual_devices =
      lupine_snapshot_virtual_devices(allow_connect);
  // Snapshot all transport connections atomically under the transport lock.
  const std::vector<lupine_client_server_snapshot> transport_servers =
      lupine_client_transport_snapshot_servers();

  const uint64_t open_gen = lupine_client_transport_open_generation();
  const uint64_t table_gen = lupine_device_table_generation();
  const uint64_t generation = lupine_client_transport_state_generation() +
                              rpc_http2_state_generation() + table_gen;

  const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();

  auto *alloc = new (std::nothrow) session_info_allocation();
  if (alloc == nullptr) {
    return -ENOMEM;
  }

  // Count visible virtual devices per server and local host.
  std::vector<uint32_t> server_device_counts(transport_servers.size(), 0);
  uint32_t local_device_count = 0;
  for (const auto &dev : virtual_devices) {
    if (dev.local) {
      ++local_device_count;
    } else if (dev.server_index >= 0 &&
               static_cast<size_t>(dev.server_index) <
                   server_device_counts.size()) {
      ++server_device_counts[static_cast<size_t>(dev.server_index)];
    }
  }

  // Build per-server info entries.
  alloc->server_storage.resize(transport_servers.size());
  std::vector<std::string> server_labels(transport_servers.size());
  std::vector<lupine_locality_v1> server_localities(transport_servers.size(),
                                                    LUPINE_LOCALITY_REMOTE);

  for (size_t i = 0; i < transport_servers.size(); ++i) {
    const auto &srv = transport_servers[i];
    const lupine_sanitized_endpoint ep =
        lupine_sanitize_endpoint(srv.endpoint.host, srv.endpoint.port);
    server_labels[i] = ep.label;

    const bool same_host =
        srv.shm_lanes_attached || srv.shared_host_active || srv.hairpin;
    const lupine_locality_v1 locality =
        same_host ? LUPINE_LOCALITY_SAME_HOST : LUPINE_LOCALITY_REMOTE;
    server_localities[i] = locality;

    const bool disconnected =
        srv.closed || !srv.h2.active || srv.h2.transport_failed;
    const bool draining =
        !disconnected && (srv.h2.checkpoint_pending || srv.h2.requests_paused);
    const bool degraded =
        !disconnected && !draining &&
        (srv.first_async_error != 0 || (srv.bulk_dialed && srv.bulk_failed));

    lupine_health_state_v1 health = LUPINE_HEALTH_HEALTHY;
    lupine_drain_state_v1 drain = LUPINE_DRAIN_NONE;
    if (disconnected) {
      health = LUPINE_HEALTH_DISCONNECTED;
      drain = LUPINE_DRAIN_CLOSED;
    } else if (draining) {
      health = LUPINE_HEALTH_DRAINING;
      drain = LUPINE_DRAIN_DRAINING;
    } else if (degraded) {
      health = LUPINE_HEALTH_DEGRADED;
      drain = LUPINE_DRAIN_NONE;
    }

    uint64_t caps = LUPINE_CAP_CHECKPOINT_HANDOFF;
    if (srv.tls_enabled) {
      caps |= LUPINE_CAP_TLS;
    }
    if (srv.h2.zstd_enabled) {
      caps |= LUPINE_CAP_ZSTD;
    } else {
      caps |= LUPINE_CAP_IDENTITY_ENCODING;
    }
    if (srv.va_arena_bytes != 0) {
      caps |= LUPINE_CAP_VA_ARENA;
    }
    const bool concurrent_managed =
        srv.va_arena_bytes != 0 && !virtual_devices.empty() &&
        std::all_of(virtual_devices.begin(), virtual_devices.end(),
                    [&](const auto &dev) {
                      return !dev.local &&
                             dev.server_index ==
                                 static_cast<int32_t>(srv.index);
                    });
    if (concurrent_managed) {
      caps |= LUPINE_CAP_CONCURRENT_MANAGED_ACCESS;
    }
    if (srv.shm_lanes_attached) {
      caps |= LUPINE_CAP_SHM_LANES;
    }
    if (srv.shared_host_active) {
      caps |= LUPINE_CAP_SHARED_HOST_MEMORY;
    }
    const bool has_tunneled_bulk = srv.bulk_tunneled || srv.h2.has_bulk_tunnel;
    const bool has_direct_bulk =
        !srv.tls_enabled && !srv.endpoint.connect_headers &&
        srv.h2.has_bulk_token;
    if (has_direct_bulk || has_tunneled_bulk) {
      caps |= LUPINE_CAP_BULK_LANES;
    }
    if (has_direct_bulk && (srv.bulk_raw || srv.h2.bulk_raw)) {
      caps |= LUPINE_CAP_RAW_BULK;
    }
    if (has_tunneled_bulk) {
      caps |= LUPINE_CAP_TUNNELED_BULK;
    }

    // Query or reuse cached CUDA driver version without blocking during drain.
    int32_t driver_version = 0;
    {
      auto &cache = metadata_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      ensure_cache_generation_locked(cache, open_gen, table_gen);
      auto it = cache.driver_versions.find(srv.index);
      if (it != cache.driver_versions.end()) {
        driver_version = it->second;
      }
    }
    if (driver_version == 0 && server_allows_rpc(srv)) {
      if (query_remote_driver_version(srv.conn, &driver_version)) {
        auto &cache = metadata_cache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        ensure_cache_generation_locked(cache, open_gen, table_gen);
        cache.driver_versions[srv.index] = driver_version;
      }
    }

    lupine_server_info_v1 &entry = alloc->server_storage[i];
    entry.struct_size = sizeof(lupine_server_info_v1);
    entry.index = srv.index;
    entry.label = alloc->intern(ep.label);
    entry.host = alloc->intern(ep.host);
    entry.port = ep.port;
    entry.connected = disconnected ? 0u : 1u;
    entry.tls_enabled = srv.tls_enabled ? 1u : 0u;
    entry.locality = static_cast<uint32_t>(locality);
    entry.tls_version = alloc->intern(srv.tls_version);
    entry.protocol =
        alloc->intern(srv.shm_lanes_attached ? "shm+http2" : "http2");
    entry.content_encoding =
        alloc->intern(srv.h2.zstd_enabled ? "zstd" : "identity");
    entry.backend_version = alloc->intern(srv.h2.backend_version);
    entry.driver_version = driver_version;
    entry.http_status = srv.h2.response_status;
    entry.health = static_cast<uint32_t>(health);
    entry.drain_state = static_cast<uint32_t>(drain);
    entry.device_count = server_device_counts[i];
    entry.bulk_lane_count = srv.bulk_lane_count;
    entry.capabilities = caps;
    entry.va_arena_bytes = static_cast<uint64_t>(srv.va_arena_bytes);
  }

  // Build per-device info entries matching virtual CUDA ordinals 1:1.
  alloc->device_storage.resize(virtual_devices.size());
  for (size_t i = 0; i < virtual_devices.size(); ++i) {
    const auto &mapped = virtual_devices[i];
    cached_device_metadata meta;
    {
      auto &cache = metadata_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      ensure_cache_generation_locked(cache, open_gen, table_gen);
      auto it = cache.devices.find(mapped.virtual_index);
      if (it != cache.devices.end() && it->second.populated) {
        meta = it->second;
      }
    }
    if (!meta.populated) {
      if (mapped.local) {
        meta = query_local_device_metadata(mapped.route_device);
      } else if (mapped.server_index >= 0 &&
                 static_cast<size_t>(mapped.server_index) <
                     transport_servers.size()) {
        const auto &srv =
            transport_servers[static_cast<size_t>(mapped.server_index)];
        if (server_allows_rpc(srv)) {
          meta = query_remote_device_metadata(srv.conn, mapped.route_device);
        }
      }
      if (meta.populated) {
        auto &cache = metadata_cache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        ensure_cache_generation_locked(cache, open_gen, table_gen);
        cache.devices[mapped.virtual_index] = meta;
      }
    }

    lupine_locality_v1 dev_locality = LUPINE_LOCALITY_UNKNOWN;
    std::string owning_label = "local";
    if (mapped.local) {
      dev_locality = LUPINE_LOCALITY_LOCAL;
    } else if (mapped.server_index >= 0 &&
               static_cast<size_t>(mapped.server_index) <
                   server_localities.size()) {
      dev_locality = server_localities[static_cast<size_t>(mapped.server_index)];
      owning_label = server_labels[static_cast<size_t>(mapped.server_index)];
    }

    lupine_device_info_v1 &entry = alloc->device_storage[i];
    entry.struct_size = sizeof(lupine_device_info_v1);
    entry.virtual_index = mapped.virtual_index;
    entry.server_index = mapped.server_index;
    entry.backend_device_index = mapped.backend_device_index;
    entry.locality = static_cast<uint32_t>(dev_locality);
    entry.compute_capability_major = meta.cc_major;
    entry.compute_capability_minor = meta.cc_minor;
    entry.reserved0 = 0;
    entry.total_memory_bytes = meta.total_memory_bytes;
    entry.name = alloc->intern(meta.name);
    entry.uuid = alloc->intern(meta.uuid);
    entry.pci_bus_id = alloc->intern(meta.pci_bus_id);
    entry.server_label = alloc->intern(owning_label);
  }

  const bool local_avail = lupine_local_cuda_available();
  const bool span_routes =
      !virtual_devices.empty() &&
      std::any_of(virtual_devices.begin(), virtual_devices.end(),
                  [&](const auto &dev) {
                    return dev.local != virtual_devices.front().local ||
                           dev.server_index !=
                               virtual_devices.front().server_index;
                  });

  lupine_session_info_v1 &pub = *alloc;
  pub.struct_size = sizeof(lupine_session_info_v1);
  pub.abi_version = LUPINE_SESSION_INFO_ABI_VERSION_1;
  pub.generation = generation;
  pub.captured_at_unix_ms = static_cast<int64_t>(now_ms);
  pub.health = static_cast<uint32_t>(lupine_derive_session_health(
      alloc->server_storage.data(),
      static_cast<uint32_t>(alloc->server_storage.size()), local_avail,
      local_device_count));
  pub.local_cuda_available = local_avail ? 1u : 0u;
  pub.visible_devices_filtered =
      getenv("CUDA_VISIBLE_DEVICES") != nullptr ? 1u : 0u;
  pub.devices_span_routes = span_routes ? 1u : 0u;
  pub.reserved0 = 0;
  pub.snapshot_semantics = kSnapshotSemantics;
  pub.server_count = static_cast<uint32_t>(alloc->server_storage.size());
  pub.device_count = static_cast<uint32_t>(alloc->device_storage.size());
  pub.servers =
      alloc->server_storage.empty() ? nullptr : alloc->server_storage.data();
  pub.devices =
      alloc->device_storage.empty() ? nullptr : alloc->device_storage.data();

  *out_info = &pub;
  return 0;
}

extern "C" LUPINE_CLIENT_API void
lupine_session_info_free_v1(lupine_session_info_v1 *info) {
  if (info == nullptr) {
    return;
  }
  delete static_cast<session_info_allocation *>(info);
}

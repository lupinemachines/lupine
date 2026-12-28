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
#include <memory>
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
  bool has_name = false;
  bool has_uuid = false;
  bool has_pci_bus_id = false;
  bool has_total_mem = false;
  bool has_cc = false;
  std::string name;
  std::string uuid;
  std::string pci_bus_id;
  uint64_t total_memory_bytes = 0;
  int32_t cc_major = 0;
  int32_t cc_minor = 0;

  bool complete() const {
    return has_name && has_uuid && has_pci_bus_id && has_total_mem && has_cc;
  }
};

struct session_info_cache_state {
  std::mutex mutex;
  uint64_t open_generation = 0;
  std::unordered_map<uint32_t, cached_device_metadata> devices;
  std::unordered_map<int, int32_t> driver_versions; // keyed by conn_index
};

session_info_cache_state &metadata_cache() {
  static auto *cache = new session_info_cache_state();
  return *cache;
}

void sync_cache_gen_locked(session_info_cache_state &cache, uint64_t open_gen) {
  if (cache.open_generation != open_gen) {
    cache.open_generation = open_gen;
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

struct pinned_conn {
  conn_t *conn = nullptr;
  explicit pinned_conn(int conn_index) {
    if (conn_index >= 0) {
      conn = lupine_client_transport_pin_connection(
          static_cast<unsigned int>(conn_index));
    }
  }
  ~pinned_conn() {
    if (conn != nullptr) {
      lupine_client_transport_unpin_connection();
    }
  }
  pinned_conn(const pinned_conn &) = delete;
  pinned_conn &operator=(const pinned_conn &) = delete;
};

uint64_t combined_generation() {
  return lupine_client_transport_state_generation() +
         rpc_http2_state_generation() + lupine_device_table_generation();
}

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

// Strict ASCII-digit port parser (rejects trailing junk like "1234pass").
uint16_t parse_strict_port(const std::string &raw_port) {
  std::string s = trim_ascii(raw_port);
  if (s.empty() || s.size() > 5) {
    return 0;
  }
  unsigned long val = 0;
  for (unsigned char c : s) {
    if (!std::isdigit(c)) {
      return 0;
    }
    val = val * 10 + static_cast<unsigned long>(c - '0');
  }
  return (val >= 1 && val <= 65535) ? static_cast<uint16_t>(val) : 0;
}

bool server_allows_rpc(const lupine_client_server_snapshot &srv) {
  return srv.conn_index >= 0 && !srv.closed && srv.h2.active &&
         !srv.h2.transport_failed && !srv.h2.checkpoint_pending &&
         !srv.h2.requests_paused;
}

// Read-only hardware/driver metadata RPCs bypass lupine_prepare_rpc() so they
// never trigger cross-server dirty-host flushes or block on another draining
// server.
bool query_remote_driver_version(conn_t *conn, int32_t *out_version) {
  int version = 0;
  uint8_t present = 1;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (rpc_write_start_request_on(conn, RPC_cuDriverGetVersion, RPC_SCOPE_NONE) <
          0 ||
      rpc_write(conn, &present, sizeof(present)) < 0 ||
      rpc_write(conn, &version, sizeof(version)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &version, sizeof(version)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0 ||
      rc != CUDA_SUCCESS) {
    return false;
  }
  *out_version = static_cast<int32_t>(version);
  return true;
}

bool query_remote_string_prop(conn_t *conn, int op, CUdevice dev, size_t cap,
                              std::string *out) {
  std::vector<char> buf(cap, '\0');
  int len = static_cast<int>(cap);
  uint8_t is_null = 0;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (rpc_write_start_request_on(conn, op, RPC_SCOPE_NONE) < 0 ||
      rpc_write(conn, &len, sizeof(len)) < 0 ||
      rpc_write(conn, &is_null, sizeof(is_null)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, buf.data(), cap) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0 ||
      rc != CUDA_SUCCESS) {
    return false;
  }
  buf.back() = '\0';
  *out = buf.data();
  return true;
}

bool query_remote_uuid(conn_t *conn, CUdevice dev, std::string *out) {
  CUuuid uuid = {};
  uint8_t is_null = 0;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (rpc_write_start_request_on(conn, RPC_cuDeviceGetUuid_v2, RPC_SCOPE_NONE) <
          0 ||
      rpc_write(conn, &is_null, sizeof(is_null)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &uuid, sizeof(uuid.bytes)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0 ||
      rc != CUDA_SUCCESS) {
    return false;
  }
  *out = lupine_format_gpu_uuid(
      reinterpret_cast<const unsigned char *>(uuid.bytes));
  return true;
}

bool query_remote_total_mem(conn_t *conn, CUdevice dev, uint64_t *out) {
  size_t bytes = 0;
  uint8_t present = 1;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (rpc_write_start_request_on(conn, RPC_cuDeviceTotalMem_v2,
                                 RPC_SCOPE_NONE) < 0 ||
      rpc_write(conn, &present, sizeof(present)) < 0 ||
      rpc_write(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0 ||
      rc != CUDA_SUCCESS) {
    return false;
  }
  *out = static_cast<uint64_t>(bytes);
  return true;
}

bool query_remote_attr(conn_t *conn, CUdevice dev, CUdevice_attribute attrib,
                       int32_t *out) {
  int val = 0;
  uint8_t present = 1;
  CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (rpc_write_start_request_on(conn, RPC_cuDeviceGetAttribute,
                                 RPC_SCOPE_NONE) < 0 ||
      rpc_write(conn, &present, sizeof(present)) < 0 ||
      rpc_write(conn, &val, sizeof(val)) < 0 ||
      rpc_write(conn, &attrib, sizeof(attrib)) < 0 ||
      rpc_write(conn, &dev, sizeof(dev)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &val, sizeof(val)) < 0 ||
      rpc_read(conn, &rc, sizeof(rc)) < 0 || rpc_read_end(conn) < 0 ||
      rc != CUDA_SUCCESS) {
    return false;
  }
  *out = static_cast<int32_t>(val);
  return true;
}

void fill_local_device_metadata(CUdevice dev, cached_device_metadata *meta) {
  if (!meta->has_name) {
    char name[256] = {};
    if (lupine_call_real_cuda_fn("cuDeviceGetName", name,
                                 static_cast<int>(sizeof(name)),
                                 dev) == CUDA_SUCCESS) {
      name[sizeof(name) - 1] = '\0';
      meta->name = name;
      meta->has_name = true;
    }
  }
  if (!meta->has_uuid) {
    CUuuid uuid = {};
    if (lupine_call_real_cuda_fn("cuDeviceGetUuid_v2", &uuid, dev) ==
        CUDA_SUCCESS) {
      meta->uuid = lupine_format_gpu_uuid(
          reinterpret_cast<const unsigned char *>(uuid.bytes));
      meta->has_uuid = true;
    }
  }
  if (!meta->has_total_mem) {
    size_t total_mem = 0;
    if (lupine_call_real_cuda_fn("cuDeviceTotalMem_v2", &total_mem, dev) ==
        CUDA_SUCCESS) {
      meta->total_memory_bytes = static_cast<uint64_t>(total_mem);
      meta->has_total_mem = true;
    }
  }
  if (!meta->has_pci_bus_id) {
    char bus_id[64] = {};
    if (lupine_call_real_cuda_fn("cuDeviceGetPCIBusId", bus_id,
                                 static_cast<int>(sizeof(bus_id)),
                                 dev) == CUDA_SUCCESS) {
      bus_id[sizeof(bus_id) - 1] = '\0';
      meta->pci_bus_id = bus_id;
      meta->has_pci_bus_id = true;
    }
  }
  if (!meta->has_cc) {
    int major = 0;
    int minor = 0;
    if (lupine_call_real_cuda_fn("cuDeviceGetAttribute", &major,
                                 CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                 dev) == CUDA_SUCCESS &&
        lupine_call_real_cuda_fn("cuDeviceGetAttribute", &minor,
                                 CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                 dev) == CUDA_SUCCESS) {
      meta->cc_major = major;
      meta->cc_minor = minor;
      meta->has_cc = true;
    }
  }
}

void fill_remote_device_metadata(conn_t *conn, CUdevice dev,
                                 cached_device_metadata *meta) {
  if (!meta->has_name &&
      query_remote_string_prop(conn, RPC_cuDeviceGetName, dev, 256,
                               &meta->name)) {
    meta->has_name = true;
  }
  if (!meta->has_uuid && query_remote_uuid(conn, dev, &meta->uuid)) {
    meta->has_uuid = true;
  }
  if (!meta->has_total_mem &&
      query_remote_total_mem(conn, dev, &meta->total_memory_bytes)) {
    meta->has_total_mem = true;
  }
  if (!meta->has_pci_bus_id &&
      query_remote_string_prop(conn, RPC_cuDeviceGetPCIBusId, dev, 64,
                               &meta->pci_bus_id)) {
    meta->has_pci_bus_id = true;
  }
  if (!meta->has_cc) {
    int32_t major = 0;
    int32_t minor = 0;
    if (query_remote_attr(conn, dev,
                          CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                          &major) &&
        query_remote_attr(conn, dev,
                          CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                          &minor)) {
      meta->cc_major = major;
      meta->cc_minor = minor;
      meta->has_cc = true;
    }
  }
}

// Phase 1 (DEFAULT mode only): warms immutable driver version and GPU hardware
// metadata using pinned connection handles so Phase 2 is strictly lock-safe
// and RPC-free.
void warm_metadata_cache(
    uint64_t open_gen,
    const std::vector<lupine_client_server_snapshot> &servers,
    const std::vector<lupine_virtual_device_mapping> &devices) {
  std::unordered_map<int, const lupine_client_server_snapshot *> srv_by_conn;
  for (const auto &srv : servers) {
    if (srv.conn_index >= 0) {
      srv_by_conn[srv.conn_index] = &srv;
    }
  }

  // Warm per-server CUDA driver version.
  for (const auto &srv : servers) {
    if (!server_allows_rpc(srv)) {
      continue;
    }
    bool have_ver = false;
    {
      auto &cache = metadata_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      sync_cache_gen_locked(cache, open_gen);
      have_ver = cache.driver_versions.count(srv.conn_index) != 0;
    }
    if (!have_ver) {
      pinned_conn pin(srv.conn_index);
      int32_t ver = 0;
      if (pin.conn != nullptr && query_remote_driver_version(pin.conn, &ver)) {
        auto &cache = metadata_cache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        sync_cache_gen_locked(cache, open_gen);
        cache.driver_versions[srv.conn_index] = ver;
      }
    }
  }

  // Warm per-device immutable hardware metadata (per-field completion so
  // transient failures never freeze partial entries).
  for (const auto &mapped : devices) {
    cached_device_metadata meta;
    {
      auto &cache = metadata_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      sync_cache_gen_locked(cache, open_gen);
      auto it = cache.devices.find(mapped.virtual_index);
      if (it != cache.devices.end()) {
        meta = it->second;
      }
    }
    if (meta.complete()) {
      continue;
    }
    if (mapped.local) {
      fill_local_device_metadata(mapped.route_device, &meta);
    } else {
      auto it = srv_by_conn.find(mapped.conn_index);
      if (it == srv_by_conn.end() || !server_allows_rpc(*it->second)) {
        continue;
      }
      pinned_conn pin(mapped.conn_index);
      if (pin.conn == nullptr) {
        continue;
      }
      fill_remote_device_metadata(pin.conn, mapped.route_device, &meta);
    }
    auto &cache = metadata_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    sync_cache_gen_locked(cache, open_gen);
    cache.devices[mapped.virtual_index] = std::move(meta);
  }
}

} // namespace

lupine_sanitized_endpoint
lupine_sanitize_endpoint(const std::string &raw_host,
                         const std::string &raw_port) {
  lupine_sanitized_endpoint out;
  std::string host = trim_ascii(raw_host);
  std::string port_str = trim_ascii(raw_port);

  // If an earlier parser split "user:pass@host" on the userinfo colon,
  // recombine before stripping credentials so username/password never leak.
  if (port_str.find('@') != std::string::npos) {
    host = host + ":" + port_str;
    port_str.clear();
  }

  // Strip any URI scheme ("http://", "https://", etc.).
  const size_t scheme = host.find("://");
  if (scheme != std::string::npos) {
    host.erase(0, scheme + 3);
  }

  // Strip userinfo credentials BEFORE cutting on path/query/fragment when
  // credentials contain unencoded '/', '?', or '#' characters.
  const size_t first_at = host.find('@');
  const size_t first_sep = host.find_first_of("/?#");
  if (first_at != std::string::npos) {
    if (first_sep != std::string::npos && first_at < first_sep) {
      host.erase(first_sep);
      host.erase(0, host.rfind('@') + 1);
    } else {
      host.erase(0, host.rfind('@') + 1);
      const size_t cut = host.find_first_of("/?#");
      if (cut != std::string::npos) {
        host.erase(cut);
      }
    }
  } else if (first_sep != std::string::npos) {
    host.erase(first_sep);
  }
  host = trim_ascii(host);

  // Extract bracketed IPv6 literal or single-colon host:port.
  if (!host.empty() && host.front() == '[') {
    const size_t close = host.find(']');
    if (close == std::string::npos) {
      return out;
    }
    if (close + 1 < host.size() && host[close + 1] == ':') {
      port_str = host.substr(close + 2);
    }
    host = host.substr(1, close - 1);
  } else {
    const size_t first_colon = host.find(':');
    if (first_colon != std::string::npos && first_colon == host.rfind(':')) {
      port_str = host.substr(first_colon + 1);
      host.erase(first_colon);
    }
  }

  // Reject/redact any host still containing credentials, separators, or spaces.
  if (host.empty() ||
      host.find_first_of("@/?# \t\r\n") != std::string::npos) {
    return out;
  }

  out.host = std::move(host);
  out.port = parse_strict_port(port_str);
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

  try {
    const bool allow_connect = (flags & LUPINE_SESSION_INFO_NO_CONNECT) == 0;
    if (allow_connect) {
      // Avoid calling cuInit(0) once already initialized (on hybrid hosts it
      // temporarily unsets/restores CUDA_VISIBLE_DEVICES).
      if (!lupine_cuda_is_initialized()) {
        (void)cuInit(0);
      }
      const auto warm_devices = lupine_snapshot_virtual_devices(true);
      const auto warm_servers = lupine_client_transport_snapshot_servers();
      warm_metadata_cache(lupine_client_transport_open_generation(), warm_servers,
                          warm_devices);
    }

    // Phase 2: pure in-memory snapshot loop. Retries if any state/topology
    // transition occurred mid-read so generation matches the captured fields.
    std::vector<lupine_client_server_snapshot> transport_servers;
    std::vector<lupine_virtual_device_mapping> raw_devices;
    uint64_t generation = 0;
    uint64_t open_gen = 0;
    for (int attempt = 0; attempt < 8; ++attempt) {
      const uint64_t gen_before = combined_generation();
      open_gen = lupine_client_transport_open_generation();
      transport_servers = lupine_client_transport_snapshot_servers();
      raw_devices = lupine_snapshot_virtual_devices(false);
      const uint64_t gen_after = combined_generation();
      generation = gen_after;
      if (gen_before == gen_after) {
        break;
      }
    }

    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();

    auto alloc = std::make_unique<session_info_allocation>();

    // Map active transport conn_index -> configured server index in servers[].
    std::unordered_map<int, uint32_t> conn_to_server_idx;
    for (size_t i = 0; i < transport_servers.size(); ++i) {
      if (transport_servers[i].conn_index >= 0) {
        conn_to_server_idx[transport_servers[i].conn_index] =
            static_cast<uint32_t>(i);
      }
    }

    // Filter out orphaned remote devices after a full transport close (when
    // no servers remain in the pool).
    std::vector<lupine_virtual_device_mapping> visible_devices;
    visible_devices.reserve(raw_devices.size());
    std::vector<uint32_t> server_device_counts(transport_servers.size(), 0);
    uint32_t local_device_count = 0;
    for (const auto &dev : raw_devices) {
      if (dev.local) {
        visible_devices.push_back(dev);
        ++local_device_count;
      } else {
        auto it = conn_to_server_idx.find(dev.conn_index);
        if (it != conn_to_server_idx.end()) {
          visible_devices.push_back(dev);
          ++server_device_counts[it->second];
        }
      }
    }

    // Copy cached metadata once under lock.
    std::unordered_map<int, int32_t> cached_driver_versions;
    std::unordered_map<uint32_t, cached_device_metadata> cached_devices;
    {
      auto &cache = metadata_cache();
      std::lock_guard<std::mutex> lock(cache.mutex);
      if (cache.open_generation == open_gen) {
        cached_driver_versions = cache.driver_versions;
        cached_devices = cache.devices;
      }
    }

    // Build per-server entries in configured order.
    alloc->server_storage.resize(transport_servers.size());
    std::vector<std::string> server_labels(transport_servers.size());
    std::vector<lupine_locality_v1> server_localities(transport_servers.size(),
                                                      LUPINE_LOCALITY_REMOTE);

    for (size_t i = 0; i < transport_servers.size(); ++i) {
      const auto &srv = transport_servers[i];
      const lupine_sanitized_endpoint ep =
          lupine_sanitize_endpoint(srv.endpoint.host, srv.endpoint.port);
      server_labels[i] = ep.label;

      const bool has_conn = srv.conn_index >= 0;
      const bool same_host =
          has_conn &&
          (srv.shm_lanes_attached || srv.shared_host_active || srv.hairpin);
      const lupine_locality_v1 locality =
          same_host ? LUPINE_LOCALITY_SAME_HOST : LUPINE_LOCALITY_REMOTE;
      server_localities[i] = locality;

      const bool disconnected =
          !has_conn || srv.closed || !srv.h2.active || srv.h2.transport_failed;
      const bool draining = !disconnected &&
                            (srv.h2.checkpoint_pending || srv.h2.requests_paused);
      const bool degraded = !disconnected && !draining && srv.bulk_failed;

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
      }

      uint64_t caps = 0;
      if (has_conn) {
        if (srv.tls_enabled) {
          caps |= LUPINE_CAP_TLS;
        }
        caps |= srv.h2.zstd_enabled ? LUPINE_CAP_ZSTD
                                    : LUPINE_CAP_IDENTITY_ENCODING;
        if (srv.va_arena_bytes != 0) {
          caps |= LUPINE_CAP_VA_ARENA;
          if (!visible_devices.empty() &&
              std::all_of(visible_devices.begin(), visible_devices.end(),
                          [&](const auto &dev) {
                            return !dev.local &&
                                   dev.conn_index == srv.conn_index;
                          })) {
            caps |= LUPINE_CAP_CONCURRENT_MANAGED_ACCESS;
          }
        }
        if (srv.shm_lanes_attached) {
          caps |= LUPINE_CAP_SHM_LANES;
        }
        if (srv.shared_host_active) {
          caps |= LUPINE_CAP_SHARED_HOST_MEMORY;
        }
        const bool has_direct_bulk =
            !srv.tls_enabled && !srv.endpoint.connect_headers &&
            srv.h2.has_bulk_token;
        if (has_direct_bulk || srv.bulk_tunneled) {
          caps |= LUPINE_CAP_BULK_LANES;
        }
#ifndef _WIN32
        if (has_direct_bulk && !srv.bulk_tunneled &&
            (srv.bulk_raw || srv.h2.bulk_raw)) {
          caps |= LUPINE_CAP_RAW_BULK;
        }
#endif
        if (srv.bulk_tunneled) {
          caps |= LUPINE_CAP_TUNNELED_BULK;
        }
      } else if (srv.tls_enabled) {
        caps |= LUPINE_CAP_TLS;
      }

      int32_t driver_version = 0;
      if (has_conn) {
        auto it = cached_driver_versions.find(srv.conn_index);
        if (it != cached_driver_versions.end()) {
          driver_version = it->second;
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
      entry.protocol = alloc->intern(
          !has_conn ? "" : (srv.shm_lanes_attached ? "shm+http2" : "http2"));
      entry.content_encoding = alloc->intern(
          !has_conn ? "" : (srv.h2.zstd_enabled ? "zstd" : "identity"));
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

    // Build per-device entries matching virtual CUDA ordinals 1:1.
    alloc->device_storage.resize(visible_devices.size());
    for (size_t i = 0; i < visible_devices.size(); ++i) {
      const auto &mapped = visible_devices[i];
      cached_device_metadata meta;
      if (auto it = cached_devices.find(mapped.virtual_index);
          it != cached_devices.end()) {
        meta = it->second;
      }

      int32_t server_idx = -1;
      lupine_locality_v1 dev_locality = LUPINE_LOCALITY_LOCAL;
      std::string owning_label = "local";
      if (!mapped.local) {
        server_idx = static_cast<int32_t>(conn_to_server_idx[mapped.conn_index]);
        dev_locality = server_localities[static_cast<size_t>(server_idx)];
        owning_label = server_labels[static_cast<size_t>(server_idx)];
      }

      lupine_device_info_v1 &entry = alloc->device_storage[i];
      entry.struct_size = sizeof(lupine_device_info_v1);
      entry.virtual_index = mapped.virtual_index;
      entry.server_index = server_idx;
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
        !visible_devices.empty() &&
        std::any_of(visible_devices.begin(), visible_devices.end(),
                    [&](const auto &dev) {
                      return dev.local != visible_devices.front().local ||
                             dev.conn_index !=
                                 visible_devices.front().conn_index;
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

    *out_info = alloc.release();
    return 0;
  } catch (const std::bad_alloc &) {
    return -ENOMEM;
  } catch (...) {
    return -EIO;
  }
}

extern "C" LUPINE_CLIENT_API void
lupine_session_info_free_v1(lupine_session_info_v1 *info) {
  if (info == nullptr) {
    return;
  }
  delete static_cast<session_info_allocation *>(info);
}

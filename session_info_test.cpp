// Native mocked unit tests for the session topology, negotiated capabilities,
// and server health C API (client_api.h / session_info.cpp).
//
// Runs on CPU-only machines over loopback TCP using mock HTTP/2 Lupine RPC
// servers that speak the real wire protocol, covering:
//   - endpoint sanitization (no credentials, tokens, paths, or fragments)
//   - canonical GPU UUID formatting matching NVML
//   - multi-server / multi-GPU virtual ordinal mapping matching CUDA
//   - negotiated capabilities, locality, and TLS/connection state
//   - non-blocking checkpoint drain/resume state transitions
//   - single-server disconnect degradation & snapshot immutability
//   - CUDA_VISIBLE_DEVICES filtering/reordering and full reconnect updates

#include "client_api.h"
#include "client_routing.h"
#include "codegen/gen_rpc_ids.h"
#include "events.h"
#include "monitoring.h"
#include "process_handoff.h"
#include "rpc.h"
#include "session_info_internal.h"
#include "test_platform.h"
#include "transport.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda.h>

// Minimal CUDA client runtime hooks needed by routing.cpp and session_info.cpp
// when linked standalone without cuda_client.cpp.
namespace {

std::atomic<bool> g_mock_local_cuda{false};

lupine_client_transport_config mock_transport_config() {
  lupine_client_transport_config cfg;
  cfg.dial_policy = lupine_client_dial_policy::single_attempt;
  cfg.strict_endpoints = true;
  cfg.connection_kind = "cuda";
  cfg.w_offset = 0;
  return cfg;
}

} // namespace

int rpc_open() {
  return lupine_client_transport_open(mock_transport_config());
}

int rpc_size() { return static_cast<int>(lupine_client_transport_size()); }

conn_t *rpc_client_get_connection(unsigned int index) {
  if (rpc_open() < 0) {
    return nullptr;
  }
  return lupine_client_transport_connection(index);
}

bool lupine_local_cuda_available() { return g_mock_local_cuda.load(); }

extern "C" void *lupine_real_cuda_symbol(const char *) { return nullptr; }
extern "C" int lupine_prepare_rpc(conn_t *) { return 0; }
extern "C" CUcontext lupine_current_context_hint() { return nullptr; }
CUcontext lupine_default_context_hint_value() { return nullptr; }
CUcontext lupine_global_default_context_hint_value() { return nullptr; }
void lupine_accept_current_context_hint(CUcontext) {}
extern "C" void lupine_retire_stale_fetch_stream(CUstream) {}

std::string lupine_uuid_hex(const CUuuid *uuid) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  if (uuid == nullptr) {
    return out;
  }
  out.reserve(32);
  for (unsigned char byte : uuid->bytes) {
    out.push_back(kHex[byte >> 4]);
    out.push_back(kHex[byte & 0x0f]);
  }
  return out;
}

extern "C" CUresult cuInit(unsigned int flags) {
  if (flags != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (rpc_open() != 0) {
    return CUDA_ERROR_DEVICE_UNAVAILABLE;
  }
  for (int i = 0; i < rpc_size(); ++i) {
    conn_t *conn = rpc_client_get_connection(static_cast<unsigned int>(i));
    CUresult rc = CUDA_ERROR_DEVICE_UNAVAILABLE;
    if (rpc_write_start_request(conn, RPC_cuInit) < 0 ||
        rpc_write(conn, &flags, sizeof(flags)) < 0 ||
        rpc_wait_for_response(conn) < 0 || rpc_read(conn, &rc, sizeof(rc)) < 0 ||
        rpc_read_end(conn) < 0 || rc != CUDA_SUCCESS) {
      return CUDA_ERROR_DEVICE_UNAVAILABLE;
    }
  }
  return CUDA_SUCCESS;
}

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  std::printf("%-5s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) {
    ++failures;
  }
}

bool contains_secret(const lupine_session_info_v1 *info,
                     const std::string &secret) {
  auto has = [&](const char *s) {
    return s != nullptr && std::string(s).find(secret) != std::string::npos;
  };
  if (has(info->snapshot_semantics)) {
    return true;
  }
  for (uint32_t i = 0; i < info->server_count; ++i) {
    const auto &s = info->servers[i];
    if (has(s.label) || has(s.host) || has(s.tls_version) || has(s.protocol) ||
        has(s.content_encoding) || has(s.backend_version)) {
      return true;
    }
  }
  for (uint32_t i = 0; i < info->device_count; ++i) {
    const auto &d = info->devices[i];
    if (has(d.name) || has(d.uuid) || has(d.pci_bus_id) ||
        has(d.server_label)) {
      return true;
    }
  }
  return false;
}

struct mock_gpu {
  std::string name;
  unsigned char uuid[16] = {};
  uint64_t total_mem = 0;
  std::string pci_bus_id;
  int cc_major = 8;
  int cc_minor = 9;
};

struct listener {
  lupine_socket_t fd = LUPINE_INVALID_SOCKET;
  std::string port;
};

bool open_listener(listener *out) {
  if (lupine_socket_init() < 0) {
    return false;
  }
  lupine_socket_t fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd == LUPINE_INVALID_SOCKET) {
    return false;
  }
  sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t len = sizeof(addr);
  if (bind(fd, reinterpret_cast<sockaddr *>(&addr), len) != 0 ||
      listen(fd, 8) != 0 ||
      getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) != 0) {
    lupine_socket_close(fd);
    return false;
  }
  out->fd = fd;
  out->port = std::to_string(ntohs(addr.sin_port));
  return true;
}

struct mock_rpc_server {
  listener sock;
  std::string backend_version;
  std::string bulk_token;
  int driver_version = 13000;
  std::vector<mock_gpu> gpus;
  conn_t peer = {};
  std::atomic<bool> inited{false};
  std::atomic<bool> stop{false};
  std::atomic<bool> hold_drain{false};
  std::atomic<bool> drain_received{false};
  std::thread accept_thread;
  std::mutex lanes_mutex;
  std::vector<std::thread> lane_threads;

  mock_rpc_server(std::string ver, int drv_ver, std::vector<mock_gpu> devices,
                  std::string tok = {})
      : backend_version(std::move(ver)), bulk_token(std::move(tok)),
        driver_version(drv_ver), gpus(std::move(devices)) {
    if (!open_listener(&sock)) {
      return;
    }
    accept_thread = std::thread([this]() { run(); });
  }

  ~mock_rpc_server() {
    shutdown_peer();
    if (accept_thread.joinable()) {
      accept_thread.join();
    }
    std::vector<std::thread> to_join;
    {
      std::lock_guard<std::mutex> lock(lanes_mutex);
      to_join.swap(lane_threads);
    }
    for (auto &t : to_join) {
      if (t.joinable()) {
        t.join();
      }
    }
    if (inited.load()) {
      rpc_conn_destroy(&peer);
    }
    if (sock.fd != LUPINE_INVALID_SOCKET) {
      lupine_socket_close(sock.fd);
    }
  }

  void shutdown_peer() {
    stop.store(true);
    hold_drain.store(false);
    if (inited.load()) {
      rpc_shutdown_transport_socket(&peer);
    }
    if (sock.fd != LUPINE_INVALID_SOCKET) {
      lupine_socket_shutdown_both(sock.fd);
    }
  }

  void send_control(char cmd, const std::string &ckpt) {
    (void)lupine_handoff_send_control(&peer, cmd, ckpt);
  }

  void handle_op(int op) {
    if (op == LUPINE_RPC_CLIENT_METADATA) {
      lupine_client_metadata_header hdr = {};
      if (rpc_read(&peer, &hdr, sizeof(hdr)) == 0 &&
          rpc_drain(&peer, hdr.payload_size) == 0) {
        (void)rpc_read_end(&peer);
      }
      return;
    }
    if (op == LUPINE_HANDOFF_DRAIN_REQUEST) {
      int req = rpc_read_end(&peer);
      drain_received.store(true);
      while (hold_drain.load() && !stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      int res = 0;
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          rpc_write(&peer, &res, sizeof(res)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuInit) {
      unsigned int flags = 0;
      if (rpc_read(&peer, &flags, sizeof(flags)) < 0)
        return;
      int req = rpc_read_end(&peer);
      CUresult rc = flags == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDriverGetVersion) {
      uint8_t present = 0;
      int dummy = 0;
      if (rpc_read(&peer, &present, sizeof(present)) < 0 ||
          (present && rpc_read(&peer, &dummy, sizeof(dummy)) < 0))
        return;
      int req = rpc_read_end(&peer);
      int ver = driver_version;
      CUresult rc = CUDA_SUCCESS;
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          (!present || rpc_write(&peer, &ver, sizeof(ver)) == 0) &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceGetCount) {
      int req = rpc_read_end(&peer);
      int count = static_cast<int>(gpus.size());
      CUresult rc = CUDA_SUCCESS;
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          rpc_write(&peer, &count, sizeof(count)) == 0 &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceGet) {
      int ordinal = 0;
      if (rpc_read(&peer, &ordinal, sizeof(ordinal)) < 0)
        return;
      int req = rpc_read_end(&peer);
      CUdevice dev = static_cast<CUdevice>(ordinal);
      CUresult rc = (ordinal >= 0 && ordinal < static_cast<int>(gpus.size()))
                        ? CUDA_SUCCESS
                        : CUDA_ERROR_INVALID_DEVICE;
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          rpc_write(&peer, &dev, sizeof(dev)) == 0 &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceGetName) {
      int len = 0;
      uint8_t is_null = 0;
      CUdevice dev = 0;
      if (rpc_read(&peer, &len, sizeof(len)) < 0 ||
          rpc_read(&peer, &is_null, sizeof(is_null)) < 0 ||
          rpc_read(&peer, &dev, sizeof(dev)) < 0)
        return;
      int req = rpc_read_end(&peer);
      std::vector<char> buf(len > 0 ? static_cast<size_t>(len) : 0, '\0');
      CUresult rc = CUDA_ERROR_INVALID_DEVICE;
      if (dev >= 0 && static_cast<size_t>(dev) < gpus.size()) {
        if (!buf.empty()) {
          std::snprintf(buf.data(), buf.size(), "%s",
                        gpus[static_cast<size_t>(dev)].name.c_str());
        }
        rc = CUDA_SUCCESS;
      }
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          (is_null || buf.empty() || rpc_write(&peer, buf.data(), buf.size()) == 0) &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceGetUuid_v2) {
      uint8_t is_null = 0;
      CUdevice dev = 0;
      if (rpc_read(&peer, &is_null, sizeof(is_null)) < 0 ||
          rpc_read(&peer, &dev, sizeof(dev)) < 0)
        return;
      int req = rpc_read_end(&peer);
      CUuuid uuid = {};
      CUresult rc = CUDA_ERROR_INVALID_DEVICE;
      if (dev >= 0 && static_cast<size_t>(dev) < gpus.size()) {
        std::memcpy(uuid.bytes, gpus[static_cast<size_t>(dev)].uuid, 16);
        rc = CUDA_SUCCESS;
      }
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          (is_null || rpc_write(&peer, &uuid, 16) == 0) &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceTotalMem_v2) {
      uint8_t present = 0;
      size_t bytes = 0;
      CUdevice dev = 0;
      if (rpc_read(&peer, &present, sizeof(present)) < 0 ||
          (present && rpc_read(&peer, &bytes, sizeof(bytes)) < 0) ||
          rpc_read(&peer, &dev, sizeof(dev)) < 0)
        return;
      int req = rpc_read_end(&peer);
      CUresult rc = CUDA_ERROR_INVALID_DEVICE;
      if (dev >= 0 && static_cast<size_t>(dev) < gpus.size()) {
        bytes = static_cast<size_t>(gpus[static_cast<size_t>(dev)].total_mem);
        rc = CUDA_SUCCESS;
      }
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          (!present || rpc_write(&peer, &bytes, sizeof(bytes)) == 0) &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceGetPCIBusId) {
      int len = 0;
      uint8_t is_null = 0;
      CUdevice dev = 0;
      if (rpc_read(&peer, &len, sizeof(len)) < 0 ||
          rpc_read(&peer, &is_null, sizeof(is_null)) < 0 ||
          rpc_read(&peer, &dev, sizeof(dev)) < 0)
        return;
      int req = rpc_read_end(&peer);
      std::vector<char> buf(len > 0 ? static_cast<size_t>(len) : 0, '\0');
      CUresult rc = CUDA_ERROR_INVALID_DEVICE;
      if (dev >= 0 && static_cast<size_t>(dev) < gpus.size()) {
        if (!buf.empty()) {
          std::snprintf(buf.data(), buf.size(), "%s",
                        gpus[static_cast<size_t>(dev)].pci_bus_id.c_str());
        }
        rc = CUDA_SUCCESS;
      }
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          (is_null || buf.empty() || rpc_write(&peer, buf.data(), buf.size()) == 0) &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    if (op == RPC_cuDeviceGetAttribute) {
      uint8_t present = 0;
      int val = 0;
      CUdevice_attribute attr = static_cast<CUdevice_attribute>(0);
      CUdevice dev = 0;
      if (rpc_read(&peer, &present, sizeof(present)) < 0 ||
          (present && rpc_read(&peer, &val, sizeof(val)) < 0) ||
          rpc_read(&peer, &attr, sizeof(attr)) < 0 ||
          rpc_read(&peer, &dev, sizeof(dev)) < 0)
        return;
      int req = rpc_read_end(&peer);
      CUresult rc = CUDA_ERROR_INVALID_DEVICE;
      if (dev >= 0 && static_cast<size_t>(dev) < gpus.size()) {
        const auto &gpu = gpus[static_cast<size_t>(dev)];
        if (attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) {
          val = gpu.cc_major;
          rc = CUDA_SUCCESS;
        } else if (attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) {
          val = gpu.cc_minor;
          rc = CUDA_SUCCESS;
        } else {
          rc = CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      if (req >= 0 && rpc_write_start_response(&peer, req) == 0 &&
          (!present || rpc_write(&peer, &val, sizeof(val)) == 0) &&
          rpc_write(&peer, &rc, sizeof(rc)) == 0) {
        (void)rpc_write_end(&peer);
      }
      return;
    }
    rpc_shutdown_transport_socket(&peer);
  }

  void run() {
    lupine_socket_t fd = accept(sock.fd, nullptr, nullptr);
    if (fd == LUPINE_INVALID_SOCKET) {
      return;
    }
    rpc_conn_init(&peer, fd, 1);
    inited.store(true);
    rpc_http2_server_metadata meta = {};
    meta.backend_version =
        backend_version.empty() ? nullptr : backend_version.c_str();
    meta.bulk_token = bulk_token.empty() ? nullptr : bulk_token.c_str();
    if (rpc_http2_server_init_with_metadata(&peer, &meta) != 0) {
      return;
    }
    while (!peer.closed && !stop.load()) {
      int32_t stream_id = rpc_http2_accept_stream(&peer);
      if (stream_id < 0) {
        break;
      }
      std::lock_guard<std::mutex> lock(lanes_mutex);
      lane_threads.emplace_back([this, stream_id]() {
        if (rpc_bind_http2_stream(&peer, stream_id) != 0) {
          return;
        }
        while (!peer.closed && !stop.load()) {
          int op = rpc_dispatch(&peer, 0);
          if (op < 0) {
            break;
          }
          handle_op(op);
          rpc_async_sequence_end(&peer);
        }
        rpc_unbind_http2_stream(&peer);
      });
    }
  }
};

void test_endpoint_sanitization() {
  auto a = lupine_sanitize_endpoint("gpu.example", "14833");
  check(a.host == "gpu.example" && a.port == 14833 && a.label == "gpu.example",
        "sanitize default port omits :14833 in label");

  auto b = lupine_sanitize_endpoint("user:s3cr3t-pass@gpu.example", "15400");
  check(b.host == "gpu.example" && b.port == 15400 &&
            b.label == "gpu.example:15400",
        "sanitize strips user:pass@ credentials");

  auto c = lupine_sanitize_endpoint(
      "https://bearer-tok@gpu-host.internal:8443/rpc?api_key=xyz#wl-secret",
      "");
  check(c.host == "gpu-host.internal" && c.port == 8443 &&
            c.label == "gpu-host.internal:8443",
        "sanitize strips scheme, userinfo, path, query, and fragment");

  auto d = lupine_sanitize_endpoint("token@[2001:db8::1]:9443/x?q=1", "");
  check(d.host == "2001:db8::1" && d.port == 9443 &&
            d.label == "[2001:db8::1]:9443",
        "sanitize handles bracketed IPv6 with credentials");

  auto e = lupine_sanitize_endpoint("::1", "15401");
  check(e.host == "::1" && e.port == 15401 && e.label == "[::1]:15401",
        "sanitize brackets IPv6 in label with custom port");
}

void test_uuid_formatting() {
  const unsigned char bytes[16] = {0x74, 0xbd, 0xd3, 0xd3, 0x3f, 0x40,
                                   0x9c, 0x98, 0x00, 0x19, 0xa3, 0x6a,
                                   0x16, 0xf7, 0x24, 0x3d};
  check(lupine_format_gpu_uuid(bytes) ==
            "GPU-74bdd3d3-3f40-9c98-0019-a36a16f7243d",
        "UUID formatting matches canonical NVML GPU-8-4-4-4-12 format");
}

void test_health_derivation() {
  lupine_server_info_v1 s[2] = {};
  s[0].health = LUPINE_HEALTH_HEALTHY;
  s[1].health = LUPINE_HEALTH_HEALTHY;
  check(lupine_derive_session_health(s, 2, false, 0) == LUPINE_HEALTH_HEALTHY,
        "all healthy servers -> HEALTHY");

  s[1].health = LUPINE_HEALTH_DRAINING;
  check(lupine_derive_session_health(s, 2, false, 0) == LUPINE_HEALTH_DRAINING,
        "any draining server -> DRAINING");

  s[1].health = LUPINE_HEALTH_DISCONNECTED;
  check(lupine_derive_session_health(s, 2, false, 0) == LUPINE_HEALTH_DEGRADED,
        "partial disconnect -> DEGRADED");

  s[0].health = LUPINE_HEALTH_DISCONNECTED;
  check(lupine_derive_session_health(s, 2, false, 0) ==
            LUPINE_HEALTH_DISCONNECTED,
        "all servers disconnected and no local GPUs -> DISCONNECTED");
  check(lupine_derive_session_health(s, 2, true, 1) == LUPINE_HEALTH_DEGRADED,
        "all servers disconnected with local GPU -> DEGRADED");

  check(lupine_derive_session_health(nullptr, 0, true, 1) ==
            LUPINE_HEALTH_HEALTHY,
        "no servers with local GPU -> HEALTHY");
  check(lupine_derive_session_health(nullptr, 0, false, 0) ==
            LUPINE_HEALTH_DISCONNECTED,
        "no servers and no local GPUs -> DISCONNECTED");
}

void test_abi_guards_and_no_connect() {
  lupine_session_info_free_v1(nullptr);
  lupine_session_info_v1 *info = nullptr;
  check(lupine_session_info_capture_v1(0, nullptr) < 0,
        "capture rejects NULL out_info");
  check(lupine_session_info_capture_v1(0x8000u, &info) < 0 && info == nullptr,
        "capture rejects unknown flag bits");

  check(lupine_session_info_capture_v1(LUPINE_SESSION_INFO_NO_CONNECT, &info) ==
                0 &&
            info != nullptr,
        "NO_CONNECT succeeds before any connection");
  check(info->struct_size == sizeof(lupine_session_info_v1) &&
            info->abi_version == LUPINE_SESSION_INFO_ABI_VERSION_1 &&
            info->server_count == 0 && info->device_count == 0 &&
            info->health == LUPINE_HEALTH_DISCONNECTED &&
            std::strcmp(info->snapshot_semantics, "point_in_time_snapshot") ==
                0,
        "NO_CONNECT snapshot reports empty disconnected state with ABI metadata");
  lupine_session_info_free_v1(info);
}

void test_multi_server_topology_drain_disconnect_and_reconnect() {
  const std::string bulk_secret = "0123456789abcdef0123456789abcdef";
  const std::string workload_secret = "wl-secret-token-999";
  lupine_test_setenv("LUPINE_WORKLOAD_ID", workload_secret.c_str());
  lupine_test_unsetenv("CUDA_VISIBLE_DEVICES");

  mock_gpu gpu0 = {"NVIDIA GeForce RTX 2070 SUPER",
                   {0x74, 0xbd, 0xd3, 0xd3, 0x3f, 0x40, 0x9c, 0x98, 0x00, 0x19,
                    0xa3, 0x6a, 0x16, 0xf7, 0x24, 0x3d},
                   8ULL * 1024 * 1024 * 1024,
                   "0000:01:00.0",
                   7,
                   5};
  mock_gpu gpu1 = {"NVIDIA GeForce RTX 4090",
                   {0x14, 0xab, 0x7d, 0x48, 0x34, 0x79, 0xe2, 0x5f, 0xfd, 0xac,
                    0x25, 0xca, 0x1c, 0xe3, 0x30, 0xff},
                   24ULL * 1024 * 1024 * 1024,
                   "0000:02:00.0",
                   8,
                   9};
  mock_gpu gpu2 = {"NVIDIA H100 80GB HBM3",
                   {0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
                    0x77, 0x88, 0x99, 0x00, 0xab, 0xcd},
                   80ULL * 1024 * 1024 * 1024,
                   "0000:81:00.0",
                   9,
                   0};

  mock_rpc_server srv0("13.0-mock", 13000, {gpu0, gpu1}, bulk_secret);
  mock_rpc_server srv1("12.8-mock", 12080, {gpu2});

  const std::string server_list =
      "127.0.0.1:" + srv0.sock.port + ",127.0.0.1:" + srv1.sock.port;
  lupine_test_setenv("LUPINE_SERVER", server_list.c_str());

  lupine_session_info_v1 *snap1 = nullptr;
  check(lupine_session_info_capture_v1(LUPINE_SESSION_INFO_DEFAULT, &snap1) ==
                0 &&
            snap1 != nullptr,
        "multi-server capture succeeds");

  int cuda_count = -1;
  check(cuDeviceGetCount(&cuda_count) == CUDA_SUCCESS && cuda_count == 3,
        "cuDeviceGetCount matches 3 virtual GPUs across 2 servers");

  check(snap1->server_count == 2 && snap1->device_count == 3 &&
            snap1->health == LUPINE_HEALTH_HEALTHY &&
            snap1->devices_span_routes == 1 &&
            snap1->visible_devices_filtered == 0 &&
            snap1->captured_at_unix_ms > 0,
        "multi-server snapshot header matches topology");

  // Verify server 0 and server 1 fields & capabilities.
  const auto &s0 = snap1->servers[0];
  const auto &s1 = snap1->servers[1];
  check(s0.index == 0 && std::string(s0.host) == "127.0.0.1" &&
            s0.port == static_cast<uint16_t>(std::stoi(srv0.sock.port)) &&
            s0.connected == 1 && s0.tls_enabled == 0 &&
            std::string(s0.protocol) == "http2" &&
            std::string(s0.content_encoding) == "zstd" &&
            std::string(s0.backend_version) == "13.0-mock" &&
            s0.driver_version == 13000 && s0.http_status == 200 &&
            s0.locality == LUPINE_LOCALITY_REMOTE &&
            s0.health == LUPINE_HEALTH_HEALTHY &&
            s0.drain_state == LUPINE_DRAIN_NONE && s0.device_count == 2 &&
            (s0.capabilities & LUPINE_CAP_ZSTD) != 0 &&
            (s0.capabilities & LUPINE_CAP_BULK_LANES) != 0 &&
            (s0.capabilities & LUPINE_CAP_RAW_BULK) != 0 &&
            (s0.capabilities & LUPINE_CAP_CHECKPOINT_HANDOFF) != 0 &&
            (s0.capabilities & LUPINE_CAP_TLS) == 0 &&
            (s0.capabilities & LUPINE_CAP_CONCURRENT_MANAGED_ACCESS) == 0,
        "server 0 metadata and negotiated capabilities match");

  check(s1.index == 1 && std::string(s1.host) == "127.0.0.1" &&
            s1.port == static_cast<uint16_t>(std::stoi(srv1.sock.port)) &&
            s1.connected == 1 && std::string(s1.backend_version) == "12.8-mock" &&
            s1.driver_version == 12080 && s1.device_count == 1 &&
            (s1.capabilities & LUPINE_CAP_BULK_LANES) == 0,
        "server 1 metadata and negotiated capabilities match");

  // Verify exact virtual device mappings and GPU metadata.
  const auto &d0 = snap1->devices[0];
  const auto &d1 = snap1->devices[1];
  const auto &d2 = snap1->devices[2];
  check(d0.virtual_index == 0 && d0.server_index == 0 &&
            d0.backend_device_index == 0 &&
            d0.locality == LUPINE_LOCALITY_REMOTE &&
            std::string(d0.name) == gpu0.name &&
            std::string(d0.uuid) ==
                "GPU-74bdd3d3-3f40-9c98-0019-a36a16f7243d" &&
            std::string(d0.pci_bus_id) == gpu0.pci_bus_id &&
            d0.total_memory_bytes == gpu0.total_mem &&
            d0.compute_capability_major == 7 &&
            d0.compute_capability_minor == 5,
        "virtual device 0 maps to server 0 device 0 with exact GPU metadata");
  check(d1.virtual_index == 1 && d1.server_index == 0 &&
            d1.backend_device_index == 1 &&
            std::string(d1.name) == gpu1.name &&
            std::string(d1.uuid) ==
                "GPU-14ab7d48-3479-e25f-fdac-25ca1ce330ff" &&
            d1.total_memory_bytes == gpu1.total_mem &&
            d1.compute_capability_major == 8 &&
            d1.compute_capability_minor == 9,
        "virtual device 1 maps to server 0 device 1 with exact GPU metadata");
  check(d2.virtual_index == 2 && d2.server_index == 1 &&
            d2.backend_device_index == 0 &&
            std::string(d2.name) == gpu2.name &&
            std::string(d2.uuid) ==
                "GPU-aabbccdd-1122-3344-5566-77889900abcd" &&
            d2.total_memory_bytes == gpu2.total_mem &&
            d2.compute_capability_major == 9 &&
            d2.compute_capability_minor == 0,
        "virtual device 2 maps to server 1 device 0 with exact GPU metadata");

  // Sensitive details must never leak into the snapshot.
  check(!contains_secret(snap1, bulk_secret) &&
            !contains_secret(snap1, workload_secret),
        "sensitive bulk_token and workload_id are omitted from snapshot");

  // Live checkpoint drain: hold the drain reply on server 0 and verify info()
  // does NOT block while reporting DRAINING and bumped generation.
  srv0.hold_drain.store(true);
  srv0.send_control('P', "ckpt-1");
  lupine_session_info_v1 *snap_drain = nullptr;
  for (int attempt = 0; attempt < 200; ++attempt) {
    if (snap_drain != nullptr) {
      lupine_session_info_free_v1(snap_drain);
      snap_drain = nullptr;
    }
    if (lupine_session_info_capture_v1(LUPINE_SESSION_INFO_NO_CONNECT,
                                       &snap_drain) == 0 &&
        snap_drain->health == LUPINE_HEALTH_DRAINING) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(snap_drain != nullptr &&
            snap_drain->health == LUPINE_HEALTH_DRAINING &&
            snap_drain->servers[0].health == LUPINE_HEALTH_DRAINING &&
            snap_drain->servers[0].drain_state == LUPINE_DRAIN_DRAINING &&
            snap_drain->servers[1].health == LUPINE_HEALTH_HEALTHY &&
            snap_drain->generation > snap1->generation &&
            std::string(snap_drain->devices[0].name) == gpu0.name,
        "draining server reports DRAINING without blocking and keeps cached device info");
  // Previous snapshot remains immutable!
  check(snap1->health == LUPINE_HEALTH_HEALTHY &&
            snap1->servers[0].health == LUPINE_HEALTH_HEALTHY,
        "earlier snapshot remains immutable after state transition");

  // Release drain and resume ('X') -> returns to HEALTHY with higher generation.
  srv0.hold_drain.store(false);
  for (int attempt = 0; attempt < 200 && !srv0.drain_received.load(); ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  srv0.send_control('X', "ckpt-1");
  lupine_session_info_v1 *snap_resumed = nullptr;
  for (int attempt = 0; attempt < 200; ++attempt) {
    if (snap_resumed != nullptr) {
      lupine_session_info_free_v1(snap_resumed);
      snap_resumed = nullptr;
    }
    if (lupine_session_info_capture_v1(LUPINE_SESSION_INFO_NO_CONNECT,
                                       &snap_resumed) == 0 &&
        snap_resumed->health == LUPINE_HEALTH_HEALTHY) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(snap_resumed != nullptr &&
            snap_resumed->health == LUPINE_HEALTH_HEALTHY &&
            snap_resumed->servers[0].drain_state == LUPINE_DRAIN_NONE &&
            snap_resumed->generation > snap_drain->generation,
        "resumed server returns to HEALTHY with incremented generation");

  // Disconnect server 1 mid-session -> server 1 DISCONNECTED, session DEGRADED.
  srv1.shutdown_peer();
  lupine_session_info_v1 *snap_disc = nullptr;
  for (int attempt = 0; attempt < 200; ++attempt) {
    if (snap_disc != nullptr) {
      lupine_session_info_free_v1(snap_disc);
      snap_disc = nullptr;
    }
    if (lupine_session_info_capture_v1(LUPINE_SESSION_INFO_NO_CONNECT,
                                       &snap_disc) == 0 &&
        snap_disc->servers[1].health == LUPINE_HEALTH_DISCONNECTED) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  check(snap_disc != nullptr &&
            snap_disc->health == LUPINE_HEALTH_DEGRADED &&
            snap_disc->servers[0].connected == 1 &&
            snap_disc->servers[0].health == LUPINE_HEALTH_HEALTHY &&
            snap_disc->servers[1].connected == 0 &&
            snap_disc->servers[1].health == LUPINE_HEALTH_DISCONNECTED &&
            snap_disc->servers[1].drain_state == LUPINE_DRAIN_CLOSED &&
            snap_disc->generation > snap_resumed->generation,
        "disconnecting one server degrades session and increments generation");

  const uint64_t pre_close_gen = snap_disc->generation;
  lupine_session_info_free_v1(snap1);
  lupine_session_info_free_v1(snap_drain);
  lupine_session_info_free_v1(snap_resumed);
  lupine_session_info_free_v1(snap_disc);

  // Full transport close + reconnect with CUDA_VISIBLE_DEVICES reordering.
  lupine_client_transport_close();
  lupine_session_info_v1 *snap_closed = nullptr;
  check(lupine_session_info_capture_v1(LUPINE_SESSION_INFO_NO_CONNECT,
                                       &snap_closed) == 0 &&
            snap_closed->server_count == 0 && snap_closed->device_count == 0 &&
            snap_closed->health == LUPINE_HEALTH_DISCONNECTED &&
            snap_closed->generation > pre_close_gen,
        "NO_CONNECT after transport close reports empty fleet and bumped generation");
  const uint64_t closed_gen = snap_closed->generation;
  lupine_session_info_free_v1(snap_closed);

  // Reconnect to fresh servers with CUDA_VISIBLE_DEVICES=2,0!
  mock_rpc_server srv2("13.1-reconnected", 13010, {gpu0, gpu1});
  mock_rpc_server srv3("13.1-reconnected", 13010, {gpu2});
  const std::string reconnected_list =
      "127.0.0.1:" + srv2.sock.port + ",127.0.0.1:" + srv3.sock.port;
  lupine_test_setenv("LUPINE_SERVER", reconnected_list.c_str());
  lupine_test_setenv("CUDA_VISIBLE_DEVICES", "2,0");

  lupine_session_info_v1 *snap_reconn = nullptr;
  check(lupine_session_info_capture_v1(LUPINE_SESSION_INFO_DEFAULT,
                                       &snap_reconn) == 0 &&
            snap_reconn != nullptr,
        "capture after reconnect succeeds");
  int reconnected_count = -1;
  check(cuDeviceGetCount(&reconnected_count) == CUDA_SUCCESS &&
            reconnected_count == 2,
        "CUDA_VISIBLE_DEVICES=2,0 exposes 2 virtual devices");
  check(snap_reconn->generation > closed_gen &&
            snap_reconn->visible_devices_filtered == 1 &&
            snap_reconn->server_count == 2 && snap_reconn->device_count == 2 &&
            snap_reconn->devices[0].virtual_index == 0 &&
            snap_reconn->devices[0].server_index == 1 &&
            snap_reconn->devices[0].backend_device_index == 0 &&
            std::string(snap_reconn->devices[0].name) == gpu2.name &&
            snap_reconn->devices[1].virtual_index == 1 &&
            snap_reconn->devices[1].server_index == 0 &&
            snap_reconn->devices[1].backend_device_index == 0 &&
            std::string(snap_reconn->devices[1].name) == gpu0.name &&
            snap_reconn->servers[0].device_count == 1 &&
            snap_reconn->servers[1].device_count == 1 &&
            std::string(snap_reconn->servers[0].backend_version) ==
                "13.1-reconnected",
        "reconnect + CUDA_VISIBLE_DEVICES updates topology, counts, and generation");
  lupine_session_info_free_v1(snap_reconn);
  lupine_client_transport_close();
  lupine_test_unsetenv("CUDA_VISIBLE_DEVICES");
  lupine_test_unsetenv("LUPINE_SERVER");
  lupine_test_unsetenv("LUPINE_WORKLOAD_ID");
}

} // namespace

int main() {
  test_endpoint_sanitization();
  test_uuid_formatting();
  test_health_derivation();
  test_abi_guards_and_no_connect();
  test_multi_server_topology_drain_disconnect_and_reconnect();
  return failures == 0 ? 0 : 1;
}

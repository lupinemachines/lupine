// LUPINE_TEST_CONNECTIONS 2
// Multi-server integration test verifying that lupine_session_info_capture_v1()
// reports live server state, negotiated capabilities, and virtual device
// mappings that match both CUDA and NVML enumeration exactly.

#include "../client_api.h"

#include <cuda.h>
#include <dlfcn.h>
#include <nvml.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}

std::string format_cuda_uuid(const CUuuid &uuid) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(40);
  out.append("GPU-");
  for (size_t i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) {
      out.push_back('-');
    }
    unsigned char byte = static_cast<unsigned char>(uuid.bytes[i]);
    out.push_back(kHex[byte >> 4]);
    out.push_back(kHex[byte & 0x0f]);
  }
  return out;
}

std::string lower_ascii(const char *text) {
  std::string out = text != nullptr ? text : "";
  for (char &c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

// Normalizes 4-digit and 8-digit PCI domain prefixes ("0000:01:00.0" vs
// "00000000:01:00.0") so CUDA and NVML PCI bus IDs compare cleanly.
std::string normalize_pci_bus_id(const char *text) {
  std::string s = lower_ascii(text);
  size_t colon = s.find(':');
  if (colon != std::string::npos && colon > 4) {
    size_t trim = colon - 4;
    bool all_zero = true;
    for (size_t i = 0; i < trim; ++i) {
      if (s[i] != '0') {
        all_zero = false;
        break;
      }
    }
    if (all_zero) {
      s.erase(0, trim);
    }
  }
  return s;
}

} // namespace

int main() {
  using capture_fn_t = int (*)(uint32_t, lupine_session_info_v1 **);
  using free_fn_t = void (*)(lupine_session_info_v1 *);

  auto capture_fn = reinterpret_cast<capture_fn_t>(
      dlsym(RTLD_DEFAULT, "lupine_session_info_capture_v1"));
  auto free_fn = reinterpret_cast<free_fn_t>(
      dlsym(RTLD_DEFAULT, "lupine_session_info_free_v1"));
  require(capture_fn != nullptr && free_fn != nullptr,
          "libcuda.so.1 did not export lupine_session_info_*_v1");

  // Capture BEFORE calling cuInit(0) to verify lazy session initialization.
  lupine_session_info_v1 *info = nullptr;
  require(capture_fn(LUPINE_SESSION_INFO_DEFAULT, &info) == 0 &&
              info != nullptr,
          "lupine_session_info_capture_v1 failed");

  require(info->struct_size >= sizeof(lupine_session_info_v1),
          "unexpected session info struct_size");
  require(info->abi_version == LUPINE_SESSION_INFO_ABI_VERSION_1,
          "unexpected ABI version");
  require(info->snapshot_semantics != nullptr &&
              std::strcmp(info->snapshot_semantics, "point_in_time_snapshot") ==
                  0,
          "unexpected snapshot_semantics");
  require(info->captured_at_unix_ms > 0, "captured_at_unix_ms must be > 0");
  require(info->health == LUPINE_HEALTH_HEALTHY, "session must be healthy");
  require(info->server_count >= 2,
          "expected at least 2 servers (run via test/run_custom_tests.sh)");
  require(info->device_count >= 2, "expected at least 2 virtual devices");
  require(info->devices_span_routes == 1,
          "multi-server topology must set devices_span_routes=1");

  uint32_t remote_devices_by_server_sum = 0;
  for (uint32_t i = 0; i < info->server_count; ++i) {
    const lupine_server_info_v1 &srv = info->servers[i];
    require(srv.struct_size >= sizeof(lupine_server_info_v1),
            "unexpected server struct_size");
    require(srv.index == i, "server index mismatch");
    require(srv.connected == 1, "server must be connected");
    require(srv.health == LUPINE_HEALTH_HEALTHY, "server must be healthy");
    require(srv.drain_state == LUPINE_DRAIN_NONE, "server must not be draining");
    require(srv.http_status == 200, "server handshake HTTP status must be 200");
    require(srv.driver_version > 0, "server driver_version must be > 0");
    require(srv.host != nullptr && srv.host[0] != '\0',
            "server host must be non-empty");
    require(srv.label != nullptr && srv.label[0] != '\0',
            "server label must be non-empty");
    require(std::strchr(srv.label, '@') == nullptr,
            "server label must never contain userinfo credentials");
    require(srv.port > 0, "server port must be > 0");
    require(srv.protocol != nullptr && srv.protocol[0] != '\0',
            "server protocol must be non-empty");
    require(srv.content_encoding != nullptr && srv.content_encoding[0] != '\0',
            "server content_encoding must be non-empty");
    require((srv.capabilities &
             (LUPINE_CAP_ZSTD | LUPINE_CAP_IDENTITY_ENCODING)) != 0,
            "server must report negotiated content encoding capability");
    require(srv.locality == LUPINE_LOCALITY_SAME_HOST ||
                srv.locality == LUPINE_LOCALITY_REMOTE,
            "server locality must be SAME_HOST or REMOTE");
    remote_devices_by_server_sum += srv.device_count;
  }

  // Cross-check against CUDA Driver API enumeration.
  require(cuInit(0) == CUDA_SUCCESS, "cuInit failed");
  int cuda_count = -1;
  require(cuDeviceGetCount(&cuda_count) == CUDA_SUCCESS,
          "cuDeviceGetCount failed");
  require(static_cast<uint32_t>(cuda_count) == info->device_count,
          "device_count must match cuDeviceGetCount exactly");

  uint32_t counted_remote = 0;
  for (uint32_t i = 0; i < info->device_count; ++i) {
    const lupine_device_info_v1 &dev = info->devices[i];
    require(dev.virtual_index == i, "virtual_index mismatch");

    CUdevice cu_dev = -1;
    require(cuDeviceGet(&cu_dev, static_cast<int>(i)) == CUDA_SUCCESS,
            "cuDeviceGet failed");

    char cu_name[256] = {};
    require(cuDeviceGetName(cu_name, sizeof(cu_name), cu_dev) == CUDA_SUCCESS,
            "cuDeviceGetName failed");
    require(dev.name != nullptr && std::strcmp(dev.name, cu_name) == 0,
            "device name must match cuDeviceGetName");

    CUuuid cu_uuid = {};
    require(cuDeviceGetUuid_v2(&cu_uuid, cu_dev) == CUDA_SUCCESS,
            "cuDeviceGetUuid_v2 failed");
    std::string expected_uuid = format_cuda_uuid(cu_uuid);
    require(dev.uuid != nullptr && expected_uuid == dev.uuid,
            "device UUID must match cuDeviceGetUuid_v2");

    size_t cu_mem = 0;
    require(cuDeviceTotalMem_v2(&cu_mem, cu_dev) == CUDA_SUCCESS,
            "cuDeviceTotalMem_v2 failed");
    require(dev.total_memory_bytes == static_cast<uint64_t>(cu_mem),
            "device total_memory_bytes must match cuDeviceTotalMem_v2");

    char cu_pci[64] = {};
    require(cuDeviceGetPCIBusId(cu_pci, sizeof(cu_pci), cu_dev) == CUDA_SUCCESS,
            "cuDeviceGetPCIBusId failed");
    require(dev.pci_bus_id != nullptr &&
                normalize_pci_bus_id(dev.pci_bus_id) ==
                    normalize_pci_bus_id(cu_pci),
            "device pci_bus_id must match cuDeviceGetPCIBusId");

    int major = 0;
    int minor = 0;
    require(cuDeviceGetAttribute(&major,
                                 CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                 cu_dev) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(
                    &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    cu_dev) == CUDA_SUCCESS,
            "cuDeviceGetAttribute(compute capability) failed");
    require(dev.compute_capability_major == major &&
                dev.compute_capability_minor == minor,
            "device compute capability must match CUDA");

    if (dev.server_index >= 0) {
      ++counted_remote;
      require(static_cast<uint32_t>(dev.server_index) < info->server_count,
              "server_index out of bounds");
      require(dev.locality == info->servers[dev.server_index].locality,
              "device locality must match owning server locality");
      require(std::strcmp(dev.server_label,
                          info->servers[dev.server_index].label) == 0,
              "device server_label must match owning server label");
    } else {
      require(dev.locality == LUPINE_LOCALITY_LOCAL,
              "local device must report LOCAL locality");
    }
  }
  require(counted_remote == remote_devices_by_server_sum,
          "sum of per-server device_count must equal remote device count");

  // Cross-check against NVML shim when libnvidia-ml.so.1 is available.
  void *nvml_lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (nvml_lib != nullptr) {
    using nvml_init_fn = nvmlReturn_t (*)();
    using nvml_shutdown_fn = nvmlReturn_t (*)();
    using nvml_count_fn = nvmlReturn_t (*)(unsigned int *);
    using nvml_by_uuid_fn = nvmlReturn_t (*)(const char *, nvmlDevice_t *);
    using nvml_by_idx_fn = nvmlReturn_t (*)(unsigned int, nvmlDevice_t *);
    using nvml_uuid_fn = nvmlReturn_t (*)(nvmlDevice_t, char *, unsigned int);
    using nvml_name_fn = nvmlReturn_t (*)(nvmlDevice_t, char *, unsigned int);
    using nvml_mem_fn = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t *);
    using nvml_pci_fn = nvmlReturn_t (*)(nvmlDevice_t, nvmlPciInfo_t *);

    auto nvml_init =
        reinterpret_cast<nvml_init_fn>(dlsym(nvml_lib, "nvmlInit_v2"));
    auto nvml_shutdown =
        reinterpret_cast<nvml_shutdown_fn>(dlsym(nvml_lib, "nvmlShutdown"));
    auto nvml_count = reinterpret_cast<nvml_count_fn>(
        dlsym(nvml_lib, "nvmlDeviceGetCount_v2"));
    auto nvml_by_uuid = reinterpret_cast<nvml_by_uuid_fn>(
        dlsym(nvml_lib, "nvmlDeviceGetHandleByUUID"));
    auto nvml_by_idx = reinterpret_cast<nvml_by_idx_fn>(
        dlsym(nvml_lib, "nvmlDeviceGetHandleByIndex_v2"));
    auto nvml_uuid =
        reinterpret_cast<nvml_uuid_fn>(dlsym(nvml_lib, "nvmlDeviceGetUUID"));
    auto nvml_name =
        reinterpret_cast<nvml_name_fn>(dlsym(nvml_lib, "nvmlDeviceGetName"));
    auto nvml_mem = reinterpret_cast<nvml_mem_fn>(
        dlsym(nvml_lib, "nvmlDeviceGetMemoryInfo"));
    auto nvml_pci = reinterpret_cast<nvml_pci_fn>(
        dlsym(nvml_lib, "nvmlDeviceGetPciInfo_v3"));

    if (nvml_init != nullptr && nvml_init() == NVML_SUCCESS) {
      unsigned int n_count = 0;
      require(nvml_count(&n_count) == NVML_SUCCESS && n_count > 0,
              "nvmlDeviceGetCount_v2 failed");
      for (uint32_t i = 0; i < info->device_count; ++i) {
        const lupine_device_info_v1 &dev = info->devices[i];
        if (dev.server_index < 0) {
          continue;
        }
        nvmlDevice_t handle = nullptr;
        require(nvml_by_uuid(dev.uuid, &handle) == NVML_SUCCESS,
                "nvmlDeviceGetHandleByUUID failed for session device UUID");
        char got_uuid[96] = {};
        require(nvml_uuid(handle, got_uuid, sizeof(got_uuid)) == NVML_SUCCESS,
                "nvmlDeviceGetUUID failed");
        require(std::strcmp(got_uuid, dev.uuid) == 0,
                "NVML UUID must match session info UUID");
        char got_name[256] = {};
        require(nvml_name(handle, got_name, sizeof(got_name)) == NVML_SUCCESS,
                "nvmlDeviceGetName failed");
        require(std::strncmp(got_name, dev.name, std::strlen(dev.name)) == 0,
                "NVML device name must start with session info GPU model name");
        nvmlMemory_t mem = {};
        require(nvml_mem(handle, &mem) == NVML_SUCCESS,
                "nvmlDeviceGetMemoryInfo failed");
        // CUDA reports usable addressable VRAM (cuDeviceTotalMem_v2), which is
        // <= NVML's total physical framebuffer memory due to driver/firmware
        // reservations.
        require(dev.total_memory_bytes > 0 &&
                    dev.total_memory_bytes <= mem.total &&
                    dev.total_memory_bytes * 10 >= mem.total * 8,
                "session info total_memory_bytes inconsistent with NVML total memory");
        nvmlPciInfo_t pci = {};
        require(nvml_pci(handle, &pci) == NVML_SUCCESS,
                "nvmlDeviceGetPciInfo_v3 failed");
        require(normalize_pci_bus_id(pci.busId) ==
                    normalize_pci_bus_id(dev.pci_bus_id),
                "NVML PCI bus ID must match session info pci_bus_id");
      }
      // When CUDA_VISIBLE_DEVICES is unset and NVML exposes the same remote
      // device count, verify exact ordinal alignment as well. When
      // CUDA_VISIBLE_DEVICES filters or reorders CUDA ordinals, NVML still
      // enumerates physical order, so UUID lookup above is the authoritative
      // cross-check.
      if (std::getenv("CUDA_VISIBLE_DEVICES") == nullptr &&
          n_count == info->device_count &&
          counted_remote == info->device_count) {
        for (uint32_t i = 0; i < info->device_count; ++i) {
          nvmlDevice_t handle = nullptr;
          char got_uuid[96] = {};
          require(nvml_by_idx(i, &handle) == NVML_SUCCESS &&
                      nvml_uuid(handle, got_uuid, sizeof(got_uuid)) ==
                          NVML_SUCCESS,
                  "nvmlDeviceGetHandleByIndex_v2 failed");
          require(std::strcmp(got_uuid, info->devices[i].uuid) == 0,
                  "NVML index order must match session info virtual_index");
        }
      }
      (void)nvml_shutdown();
    }
    dlclose(nvml_lib);
  }

  // Verify snapshot independence across consecutive captures.
  lupine_session_info_v1 *second = nullptr;
  require(capture_fn(LUPINE_SESSION_INFO_NO_CONNECT, &second) == 0 &&
              second != nullptr && second != info,
          "second snapshot capture failed");
  require(second->generation >= info->generation &&
              second->server_count == info->server_count &&
              second->device_count == info->device_count,
          "consecutive snapshot metadata mismatch");

  free_fn(info);
  require(second->health == LUPINE_HEALTH_HEALTHY,
          "freeing first snapshot must not affect second snapshot");
  free_fn(second);

  std::printf("session info multi-server integration test passed\n");
  return 0;
}

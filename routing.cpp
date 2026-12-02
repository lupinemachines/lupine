#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda.h>

#include "cache.h"
#include "client_routing.h"
#include "codegen/gen_rpc_ids.h"
#include "events.h"
#include "visible_devices.h"

extern int rpc_open();
extern int rpc_size();
extern conn_t *rpc_client_get_connection(unsigned int index);
std::string lupine_uuid_hex(const CUuuid *uuid);

struct lupine_device_entry {
  bool local = false;
  CUdevice local_device = -1;
  unsigned int conn_index = 0;
  CUdevice remote_device = 0;
};

struct lupine_owner_record {
  int route_id = -2;
  bool is_green_context = false;
  CUcontext pointer_context = nullptr;
};

static std::mutex &lupine_routing_mutex() {
  static auto *mutex = new std::mutex();
  return *mutex;
}

static std::vector<lupine_device_entry> &lupine_device_table() {
  static auto *devices = new std::vector<lupine_device_entry>();
  return *devices;
}

static std::atomic<bool> lupine_device_table_ready{false};

template <typename Handle>
static std::unordered_map<Handle, lupine_owner_record> &lupine_owners() {
  static auto *owners = new std::unordered_map<Handle, lupine_owner_record>();
  return *owners;
}

static int lupine_conn_index(conn_t *conn) {
  if (conn == nullptr) {
    return -1;
  }
  int index = conn->logical_index;
  return index >= 0 && index < rpc_size() ? index : -1;
}

extern "C" bool lupine_route_is_local(lupine_route route) {
  return route.kind == LUPINE_ROUTE_LOCAL;
}

extern "C" conn_t *lupine_route_remote_conn(lupine_route route) {
  return route.kind == LUPINE_ROUTE_REMOTE ? route.conn : nullptr;
}

lupine_route lupine_remote_route_for_conn(conn_t *conn) {
  if (conn == nullptr) {
    return lupine_route{LUPINE_ROUTE_INVALID, nullptr};
  }
  return lupine_route{LUPINE_ROUTE_REMOTE, conn};
}

int lupine_route_identity(lupine_route route) {
  if (route.kind == LUPINE_ROUTE_LOCAL) {
    return -1;
  }
  if (route.kind == LUPINE_ROUTE_REMOTE) {
    int index = lupine_conn_index(route.conn);
    return index >= 0 ? index : -2;
  }
  return -2;
}

extern "C" bool lupine_routes_share_server(lupine_route first,
                                           lupine_route second) {
  return lupine_route_identity(first) == lupine_route_identity(second);
}

extern "C" bool lupine_deviceptrs_share_route(CUdeviceptr first,
                                              CUdeviceptr second) {
  return lupine_routes_share_server(lupine_route_for_deviceptr(first),
                                    lupine_route_for_deviceptr(second));
}

lupine_route lupine_route_from_identity(int route_id) {
  if (route_id == -1) {
    return lupine_route{LUPINE_ROUTE_LOCAL, nullptr};
  }
  if (route_id >= 0) {
    return lupine_remote_route_for_conn(
        rpc_client_get_connection(static_cast<unsigned int>(route_id)));
  }
  return lupine_route{LUPINE_ROUTE_INVALID, nullptr};
}

static CUresult lupine_remote_device_query(conn_t *conn, int op,
                                           const void *arg, size_t arg_size,
                                           void *out, size_t out_size) {
  CUresult result = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (out == nullptr || lupine_prepare_rpc(conn) < 0 ||
      rpc_write_start_request_on(conn, op, RPC_SCOPE_NONE) < 0 ||
      (arg_size != 0 && rpc_write(conn, arg, arg_size) < 0) ||
      rpc_wait_for_response(conn) < 0 || rpc_read(conn, out, out_size) < 0 ||
      rpc_read(conn, &result, sizeof(result)) < 0 || rpc_read_end(conn) < 0) {
    return CUDA_ERROR_DEVICE_UNAVAILABLE;
  }
  return result;
}

// Narrows the table to what CUDA_VISIBLE_DEVICES leaves visible, in the order
// it lists. The table is the ordinal space, so dropping an entry here is what
// renumbers the rest and puts a device beyond a client's reach.
static void
lupine_apply_visible_devices(std::vector<lupine_device_entry> &devices) {
  const char *spec = getenv("CUDA_VISIBLE_DEVICES");
  if (spec == nullptr) {
    return;
  }
  const std::vector<int> visible = lupine_select_visible_devices(
      spec, static_cast<int>(devices.size()), [&devices](int index) {
        const lupine_device_entry &entry = devices[static_cast<size_t>(index)];
        CUuuid uuid = {};
        // The generated handler reads a null-output flag ahead of the device.
        unsigned char request[1 + sizeof(CUdevice)] = {};
        memcpy(request + 1, &entry.remote_device, sizeof(CUdevice));
        const CUresult result =
            entry.local ? lupine_call_real_cuda_fn("cuDeviceGetUuid_v2", &uuid,
                                                   entry.local_device)
                        : lupine_remote_device_query(
                              rpc_client_get_connection(entry.conn_index),
                              RPC_cuDeviceGetUuid_v2, request, sizeof(request),
                              &uuid, 16);
        // A device that will not say what it is simply matches no UUID.
        return result == CUDA_SUCCESS ? lupine_uuid_hex(&uuid) : std::string();
      });

  std::vector<lupine_device_entry> selected;
  selected.reserve(visible.size());
  for (const int index : visible) {
    selected.push_back(devices[static_cast<size_t>(index)]);
  }
  devices.swap(selected);
}

static CUresult lupine_ensure_device_table() {
  if (lupine_device_table_ready.load(std::memory_order_acquire)) {
    return CUDA_SUCCESS;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  if (lupine_device_table_ready.load(std::memory_order_relaxed)) {
    return CUDA_SUCCESS;
  }

  auto &devices = lupine_device_table();
  devices.clear();

  if (lupine_local_cuda_available()) {
    int local_count = 0;
    if (lupine_call_real_cuda_fn("cuDeviceGetCount", &local_count) ==
        CUDA_SUCCESS) {
      for (int ordinal = 0; ordinal < local_count; ++ordinal) {
        CUdevice local_device = 0;
        if (lupine_call_real_cuda_fn("cuDeviceGet", &local_device, ordinal) ==
            CUDA_SUCCESS) {
          devices.push_back({true, local_device, 0, 0});
        }
      }
    }
  }

  if (rpc_open() == 0) {
    int connection_count = rpc_size();
    for (int i = 0; i < connection_count; ++i) {
      conn_t *conn = rpc_client_get_connection(static_cast<unsigned int>(i));
      int remote_count = 0;
      CUresult result =
          lupine_remote_device_query(conn, RPC_cuDeviceGetCount, nullptr, 0,
                                     &remote_count, sizeof(remote_count));
      if (result != CUDA_SUCCESS) {
        devices.clear();
        return result;
      }
      for (int ordinal = 0; ordinal < remote_count; ++ordinal) {
        CUdevice remote_device = 0;
        result = lupine_remote_device_query(conn, RPC_cuDeviceGet, &ordinal,
                                            sizeof(ordinal), &remote_device,
                                            sizeof(remote_device));
        if (result != CUDA_SUCCESS) {
          devices.clear();
          return result;
        }
        devices.push_back(
            {false, -1, static_cast<unsigned int>(i), remote_device});
      }
    }
  }

  if (devices.empty()) {
    return CUDA_ERROR_DEVICE_UNAVAILABLE;
  }
  // Selecting nothing out of a fleet that is there is an answer, not a
  // failure: the driver reports no devices rather than refusing the call.
  lupine_apply_visible_devices(devices);
  lupine_device_table_ready.store(true, std::memory_order_release);
  return CUDA_SUCCESS;
}

extern "C" bool
lupine_connection_supports_concurrent_managed_access(conn_t *conn) {
  // Identity mappings belong to one server connection. Managed pointers can
  // be shared only when every visible device routes through their owner.
  if (conn == nullptr || conn->va_size == 0 ||
      lupine_ensure_device_table() != CUDA_SUCCESS) {
    return false;
  }

  int index = lupine_conn_index(conn);
  if (index < 0) {
    return false;
  }

  const auto &devices = lupine_device_table();
  return !devices.empty() &&
         std::all_of(
             devices.begin(), devices.end(), [index](const auto &device) {
               return !device.local &&
                      device.conn_index == static_cast<unsigned int>(index);
             });
}

extern "C" CUresult cuDeviceGetCount(int *count) {
  if (count == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUresult result = lupine_ensure_device_table();
  if (result != CUDA_SUCCESS) {
    return result;
  }
  *count = static_cast<int>(lupine_device_table().size());
  return CUDA_SUCCESS;
}

bool lupine_devices_span_routes() {
  if (lupine_ensure_device_table() != CUDA_SUCCESS) {
    return false;
  }
  const auto &devices = lupine_device_table();
  return std::any_of(devices.begin(), devices.end(), [&](const auto &entry) {
    return entry.local != devices.front().local ||
           (!entry.local && entry.conn_index != devices.front().conn_index);
  });
}

static const lupine_device_entry *lupine_lookup_device_entry(int ordinal) {
  const auto &devices = lupine_device_table();
  return ordinal >= 0 && ordinal < static_cast<int>(devices.size())
             ? &devices[static_cast<size_t>(ordinal)]
             : nullptr;
}

extern "C" CUresult cuDeviceGet(CUdevice *device, int ordinal) {
  if (device == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUresult result = lupine_ensure_device_table();
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (lupine_lookup_device_entry(ordinal) == nullptr) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  *device = static_cast<CUdevice>(ordinal);
  return CUDA_SUCCESS;
}

CUdevice lupine_virtual_device_for_route(lupine_route route,
                                         CUdevice route_device) {
  int conn_index =
      route.kind == LUPINE_ROUTE_REMOTE ? lupine_conn_index(route.conn) : -1;
  if (lupine_ensure_device_table() != CUDA_SUCCESS ||
      (route.kind != LUPINE_ROUTE_LOCAL && conn_index < 0)) {
    return -1;
  }
  const auto &devices = lupine_device_table();
  for (size_t i = 0; i < devices.size(); ++i) {
    const auto &c = devices[i];
    if (route.kind == LUPINE_ROUTE_LOCAL
            ? (c.local && c.local_device == route_device)
            : (!c.local &&
               c.conn_index == static_cast<unsigned int>(conn_index) &&
               c.remote_device == route_device)) {
      return static_cast<CUdevice>(i);
    }
  }
  return -1;
}

extern "C" CUresult
lupine_lookup_device_on_all_routes_impl(CUdevice *device, void *context,
                                        lupine_device_lookup_callback lookup) {
  if (device == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUresult result = lupine_ensure_device_table();
  if (result != CUDA_SUCCESS) {
    return result;
  }

  const bool has_local_device =
      std::any_of(lupine_device_table().begin(), lupine_device_table().end(),
                  [](const auto &candidate) { return candidate.local; });
  CUresult first_error = CUDA_ERROR_INVALID_DEVICE;
  int connection_count = rpc_size();
  for (int i = has_local_device ? -1 : 0; i < connection_count; ++i) {
    lupine_route route =
        i < 0 ? lupine_route{LUPINE_ROUTE_LOCAL, nullptr}
              : lupine_remote_route_for_conn(
                    rpc_client_get_connection(static_cast<unsigned int>(i)));
    CUdevice route_device = 0;
    result = lookup(context, route, &route_device);
    if (result != CUDA_SUCCESS) {
      if (first_error == CUDA_ERROR_INVALID_DEVICE &&
          result != CUDA_ERROR_INVALID_DEVICE) {
        first_error = result;
      }
      continue;
    }
    CUdevice virtual_device =
        lupine_virtual_device_for_route(route, route_device);
    if (virtual_device >= 0) {
      *device = virtual_device;
      return CUDA_SUCCESS;
    }
  }
  return first_error;
}

extern "C" conn_t *lupine_rpc_conn_for_device(CUdevice *device) {
  return lupine_route_remote_conn(lupine_route_for_device(device));
}

extern "C" lupine_route lupine_route_for_device(CUdevice *device) {
  if (device == nullptr || lupine_ensure_device_table() != CUDA_SUCCESS) {
    return lupine_route{LUPINE_ROUTE_INVALID, nullptr};
  }
  const lupine_device_entry *mapped =
      lupine_lookup_device_entry(static_cast<int>(*device));
  if (mapped == nullptr) {
    return lupine_route{LUPINE_ROUTE_UNKNOWN_DEVICE, nullptr};
  }
  *device = mapped->local ? mapped->local_device : mapped->remote_device;
  return mapped->local ? lupine_route{LUPINE_ROUTE_LOCAL, nullptr}
                       : lupine_remote_route_for_conn(
                             rpc_client_get_connection(mapped->conn_index));
}

extern "C" bool lupine_translate_device_for_conn(conn_t *conn,
                                                 CUdevice *device) {
  int conn_index = lupine_conn_index(conn);
  if (conn_index < 0 || device == nullptr ||
      lupine_ensure_device_table() != CUDA_SUCCESS) {
    return false;
  }
  const lupine_device_entry *mapped =
      lupine_lookup_device_entry(static_cast<int>(*device));
  if (mapped == nullptr || mapped->local ||
      mapped->conn_index != static_cast<unsigned int>(conn_index)) {
    return false;
  }
  *device = mapped->remote_device;
  return true;
}

extern "C" CUdevice lupine_local_device_for_remote(conn_t *conn,
                                                   CUdevice remote_device) {
  return conn == nullptr
             ? -1
             : lupine_virtual_device_for_route(
                   lupine_remote_route_for_conn(conn), remote_device);
}

static void lupine_note_deviceptr_allocation_owner_locked(CUdeviceptr ptr,
                                                          size_t size,
                                                          int route_id,
                                                          CUcontext context) {
  if (size == 0) {
    auto &owner = lupine_owners<CUdeviceptr>()[ptr];
    owner.route_id = route_id;
    owner.pointer_context = context;
  } else {
    lupine_owners<CUdeviceptr>().erase(ptr);
  }
  lupine_deviceptr_allocation_cache_insert(ptr, size, route_id, context);
}

template <typename Handle>
static void lupine_note_owner_route(Handle handle, lupine_route route) {
  int route_id = lupine_route_identity(route);
  if (handle == Handle{} || route_id < -1) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto &owner = lupine_owners<Handle>()[handle];
  owner.route_id = route_id;
  if constexpr (std::is_same_v<Handle, CUdeviceptr>) {
    owner.pointer_context = lupine_current_context_hint();
  }
}

extern "C" void lupine_note_deviceptr_owner_route(CUdeviceptr ptr,
                                                  lupine_route route) {
  lupine_note_owner_route(ptr, route);
}

extern "C" void lupine_note_deviceptr_allocation_route(CUdeviceptr ptr,
                                                       size_t size,
                                                       lupine_route route) {
  int route_id = lupine_route_identity(route);
  if (ptr == 0 || route_id < -1) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  lupine_note_deviceptr_allocation_owner_locked(ptr, size, route_id,
                                                lupine_current_context_hint());
}

extern "C" void lupine_note_deviceptr_allocation(CUdeviceptr ptr, size_t size,
                                                 conn_t *conn) {
  lupine_note_deviceptr_allocation_route(ptr, size,
                                         lupine_remote_route_for_conn(conn));
}

struct lupine_vmm_mapping {
  size_t size = 0;
  uint64_t generation = 0;
  bool non_uniform_access = false;
};

struct lupine_vmm_table {
  std::atomic<size_t> count{0};
  uint64_t next_generation = 0;
  std::unordered_map<int, std::map<CUdeviceptr, lupine_vmm_mapping>> by_route;
};

static lupine_vmm_table &lupine_vmm_table_state() {
  static auto *table = new lupine_vmm_table();
  return *table;
}

static const lupine_vmm_mapping *
lupine_vmm_lookup_locked(const std::map<CUdeviceptr, lupine_vmm_mapping> &map,
                         CUdeviceptr ptr) {
  auto it = map.upper_bound(ptr);
  if (it != map.begin()) {
    --it;
    if (ptr - it->first < it->second.size) {
      return &it->second;
    }
  }
  return nullptr;
}

static std::map<CUdeviceptr, lupine_vmm_mapping>::iterator
lupine_vmm_first_overlap_locked(std::map<CUdeviceptr, lupine_vmm_mapping> &map,
                                CUdeviceptr base) {
  auto it = map.lower_bound(base);
  if (it != map.begin()) {
    auto prev = std::prev(it);
    if (base - prev->first < prev->second.size) {
      return prev;
    }
  }
  return it;
}

static bool lupine_vmm_overlaps_other_route_locked(CUdeviceptr base,
                                                   size_t size, int route_id) {
  auto &table = lupine_vmm_table_state();
  if (size == 0 || table.count.load(std::memory_order_relaxed) == 0) {
    return false;
  }
  for (auto &entry : table.by_route) {
    if (entry.first == route_id) {
      continue;
    }
    auto it = lupine_vmm_first_overlap_locked(entry.second, base);
    if (it != entry.second.end() &&
        (it->first < base || it->first - base < size)) {
      return true;
    }
  }
  return false;
}

static bool
lupine_vmm_lookup_for_route_locked(int route_id, CUdeviceptr ptr,
                                   lupine_vmm_mapping *mapping_out) {
  const auto &table = lupine_vmm_table_state();
  auto route_it = table.by_route.find(route_id);
  if (route_it == table.by_route.end()) {
    return false;
  }
  const auto *vmm = lupine_vmm_lookup_locked(route_it->second, ptr);
  if (vmm == nullptr) {
    return false;
  }
  if (mapping_out != nullptr) {
    *mapping_out = *vmm;
  }
  return true;
}

static bool
lupine_vmm_lookup_context_hint_locked(CUcontext ctx, CUdeviceptr ptr,
                                      int *route_id_out,
                                      lupine_vmm_mapping *mapping_out) {
  if (ctx == nullptr) {
    return false;
  }
  const auto &owners = lupine_owners<CUcontext>();
  auto ctx_it = owners.find(ctx);
  if (ctx_it == owners.end() ||
      !lupine_vmm_lookup_for_route_locked(ctx_it->second.route_id, ptr,
                                          mapping_out)) {
    return false;
  }
  if (route_id_out != nullptr) {
    *route_id_out = ctx_it->second.route_id;
  }
  return true;
}

static bool
lupine_vmm_lookup_any_route_locked(CUdeviceptr ptr, int *route_id_out,
                                   lupine_vmm_mapping *mapping_out) {
  const auto &table = lupine_vmm_table_state();
  if (ptr == 0 || table.count.load(std::memory_order_relaxed) == 0) {
    return false;
  }
  for (CUcontext hint : {lupine_default_context_hint_value(),
                         lupine_global_default_context_hint_value()}) {
    if (lupine_vmm_lookup_context_hint_locked(hint, ptr, route_id_out,
                                              mapping_out)) {
      return true;
    }
  }
  for (const auto &entry : table.by_route) {
    const auto *vmm = lupine_vmm_lookup_locked(entry.second, ptr);
    if (vmm != nullptr) {
      if (route_id_out != nullptr) {
        *route_id_out = entry.first;
      }
      if (mapping_out != nullptr) {
        *mapping_out = *vmm;
      }
      return true;
    }
  }
  return false;
}

static bool lupine_note_disjoint_deviceptr_allocation(CUdeviceptr ptr,
                                                      size_t size,
                                                      lupine_route route) {
  int route_id = lupine_route_identity(route);
  if (ptr == 0 || route_id < -1) {
    return true;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  if (lupine_deviceptr_allocation_cache_overlaps_other_route(ptr, size,
                                                             route_id) ||
      lupine_vmm_overlaps_other_route_locked(ptr, size, route_id)) {
    return false;
  }
  lupine_note_deviceptr_allocation_owner_locked(ptr, size, route_id,
                                                lupine_current_context_hint());
  return true;
}

static thread_local bool lupine_allocating_again = false;

extern "C" CUresult lupine_record_disjoint_allocation_impl(
    CUdeviceptr *ptr, size_t size, lupine_route route, void *context,
    lupine_disjoint_allocation_callback again) {
  // The repeated allocation re-enters here; this loop records its result.
  if (lupine_allocating_again) {
    return CUDA_SUCCESS;
  }
  CUresult result = CUDA_SUCCESS;
  while (result == CUDA_SUCCESS &&
         !lupine_note_disjoint_deviceptr_allocation(*ptr, size, route)) {
    lupine_allocating_again = true;
    result = again(context);
    lupine_allocating_again = false;
  }
  return result;
}

extern "C" void lupine_forget_deviceptr_owner(CUdeviceptr ptr) {
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  lupine_owners<CUdeviceptr>().erase(ptr);
  lupine_deviceptr_allocation_cache_erase(ptr);
}

std::mutex &lupine_vmm_lifecycle_mutex() {
  static auto *mutex = new std::mutex();
  return *mutex;
}

extern "C" void lupine_note_vmm_allocation_route(CUdeviceptr ptr, size_t size,
                                                 lupine_route route) {
  int route_id = lupine_route_identity(route);
  if (ptr == 0 || size == 0 || route_id < -1) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto &table = lupine_vmm_table_state();
  auto &map = table.by_route[route_id];
  size_t erased = 0;
  for (auto it = lupine_vmm_first_overlap_locked(map, ptr);
       it != map.end() && (it->first < ptr || it->first - ptr < size);) {
    it = map.erase(it);
    ++erased;
  }
  map.emplace(ptr, lupine_vmm_mapping{size, ++table.next_generation, false});
  table.count.store(table.count.load(std::memory_order_relaxed) + 1 - erased,
                    std::memory_order_release);
}

extern "C" void lupine_forget_deviceptr_allocation_range(CUdeviceptr ptr,
                                                         size_t size,
                                                         lupine_route route) {
  int route_id = lupine_route_identity(route);
  if (ptr == 0 || size == 0 || route_id < -1) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto &table = lupine_vmm_table_state();
  auto route_it = table.by_route.find(route_id);
  if (route_it == table.by_route.end()) {
    return;
  }
  auto &map = route_it->second;
  size_t erased = 0;
  for (auto it = lupine_vmm_first_overlap_locked(map, ptr);
       it != map.end() && (it->first < ptr || it->first - ptr < size);) {
    it = map.erase(it);
    ++erased;
  }
  if (erased != 0) {
    table.count.fetch_sub(erased, std::memory_order_release);
  }
}

extern "C" void lupine_note_deviceptr_access_range(CUdeviceptr ptr, size_t size,
                                                   lupine_route route) {
  int route_id = lupine_route_identity(route);
  if (ptr == 0 || size == 0 || route_id < -1) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto &table = lupine_vmm_table_state();
  auto route_it = table.by_route.find(route_id);
  if (route_it == table.by_route.end()) {
    return;
  }
  auto &map = route_it->second;
  for (auto it = lupine_vmm_first_overlap_locked(map, ptr);
       it != map.end() && (it->first < ptr || it->first - ptr < size); ++it) {
    bool covered =
        it->first >= ptr && it->second.size <= size - (it->first - ptr);
    if (!covered) {
      it->second.non_uniform_access = true;
    }
  }
}

extern "C" void lupine_forget_context_owner(CUcontext ctx) {
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  lupine_owners<CUcontext>().erase(ctx);
}

extern "C" void lupine_mark_context_green(CUcontext ctx) {
  if (ctx == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  lupine_owners<CUcontext>()[ctx].is_green_context = true;
}

extern "C" bool lupine_context_is_green(CUcontext ctx) {
  if (ctx == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto &owners = lupine_owners<CUcontext>();
  auto owner = owners.find(ctx);
  return owner != owners.end() && owner->second.is_green_context;
}

namespace {

// Streams the legacy stream waits for: blocking streams this client created,
// and each live thread's per-thread default stream.
std::mutex &lupine_blocking_streams_mutex() {
  static auto *mutex = new std::mutex();
  return *mutex;
}

std::vector<uintptr_t> &lupine_blocking_streams() {
  static auto *streams = new std::vector<uintptr_t>();
  return *streams;
}

std::atomic<size_t> lupine_blocking_stream_count{0};

void lupine_set_stream_blocking(uintptr_t key, bool blocking) {
  if (!blocking &&
      lupine_blocking_stream_count.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_blocking_streams_mutex());
  auto &streams = lupine_blocking_streams();
  auto it = std::find(streams.begin(), streams.end(), key);
  if (blocking && it == streams.end()) {
    streams.push_back(key);
    lupine_blocking_stream_count.store(streams.size(),
                                       std::memory_order_release);
  } else if (!blocking && it != streams.end()) {
    streams.erase(it);
    lupine_blocking_stream_count.store(streams.size(),
                                       std::memory_order_release);
  }
}

// Stops treating `key` as blocking, keeping the legacy stream behind what it
// already sent on `conns`. Retires `key`'s ticket on each connection before
// removing `key` from `lupine_blocking_streams` so no legacy request can miss
// it, and `key` is erased from `scope_last` immediately so a recycled handle
// starts clean. Returns whether it was blocking.
bool lupine_retire_blocking_stream(uintptr_t key, conn_t *const *conns,
                                   size_t count) {
  if (lupine_blocking_stream_count.load(std::memory_order_acquire) == 0) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(lupine_blocking_streams_mutex());
    auto &streams = lupine_blocking_streams();
    if (std::find(streams.begin(), streams.end(), key) == streams.end()) {
      return false;
    }
  }
  for (size_t i = 0; i < count; ++i) {
    rpc_scope_retire(conns[i], key);
  }
  std::lock_guard<std::mutex> lock(lupine_blocking_streams_mutex());
  auto &streams = lupine_blocking_streams();
  auto it = std::find(streams.begin(), streams.end(), key);
  if (it != streams.end()) {
    streams.erase(it);
    lupine_blocking_stream_count.store(streams.size(),
                                       std::memory_order_release);
  }
  return true;
}

// The per-thread default stream's scope: one per thread, blocking while the
// thread lives.
struct lupine_thread_stream {
  std::vector<conn_t *> conns; // connections this thread's stream was used on
  lupine_thread_stream() { lupine_set_stream_blocking(key(), true); }
  ~lupine_thread_stream() {
    lupine_retire_blocking_stream(key(), conns.data(), conns.size());
  }
  // Unique per thread: a later thread can reuse this one's TLS address while
  // its key is still retired. The top bit keeps it apart from any handle.
  const uintptr_t id = (uintptr_t{1} << (sizeof(uintptr_t) * 8 - 1)) |
                       next_id.fetch_add(1, std::memory_order_relaxed);
  uintptr_t key() const { return id; }
  static std::atomic<uintptr_t> next_id;
};
std::atomic<uintptr_t> lupine_thread_stream::next_id{1};

const uintptr_t kLegacyStreamScope =
    reinterpret_cast<uintptr_t>(CU_STREAM_LEGACY);

lupine_thread_stream &lupine_this_thread_stream() {
  static thread_local lupine_thread_stream thread_stream;
  return thread_stream;
}

} // namespace

extern "C" uintptr_t lupine_stream_scope(CUstream stream) {
  uintptr_t bits = reinterpret_cast<uintptr_t>(stream);
  if (bits == LUPINE_STREAM_FETCH_READY_BITS) {
    return RPC_SCOPE_LANE;
  }
  if (bits == LUPINE_STREAM_FETCH_SYNC_ALL_BITS) {
    return RPC_SCOPE_ALL;
  }
  if (stream == nullptr || stream == CU_STREAM_LEGACY) {
    return kLegacyStreamScope;
  }
  return stream == CU_STREAM_PER_THREAD ? lupine_this_thread_stream().key()
                                        : bits;
}

extern "C" void lupine_note_stream_blocking(CUstream stream, bool blocking) {
  lupine_set_stream_blocking(reinterpret_cast<uintptr_t>(stream), blocking);
}

extern "C" int lupine_rpc_start_on_stream(conn_t *conn, int op, CUstream stream,
                                          unsigned flags) {
  uintptr_t key = lupine_stream_scope(stream);
  if (key == RPC_SCOPE_LANE) {
    return rpc_write_start_request_on(conn, op, RPC_SCOPE_LANE, flags);
  }
  if (key == RPC_SCOPE_ALL) {
    return rpc_write_start_request(conn, op);
  }
  if (key == kLegacyStreamScope) {
    if (rpc_write_start_request_on(conn, op, kLegacyStreamScope, flags) < 0) {
      return -1;
    }
    if (lupine_blocking_stream_count.load(std::memory_order_acquire) != 0) {
      std::lock_guard<std::mutex> lock(lupine_blocking_streams_mutex());
      for (uintptr_t blocking_key : lupine_blocking_streams()) {
        if (rpc_request_after(conn, blocking_key) < 0) {
          return -1;
        }
      }
    }
    // The connection keeps the retired stream tickets until a legacy request
    // that publishes a ticket has waited for them.
    return rpc_request_after_retired(conn);
  }
  bool blocking = stream == CU_STREAM_PER_THREAD;
  if (blocking) {
    auto &thread_stream = lupine_this_thread_stream();
    if (std::find(thread_stream.conns.begin(), thread_stream.conns.end(),
                  conn) == thread_stream.conns.end()) {
      thread_stream.conns.push_back(conn);
    }
  } else if (lupine_blocking_stream_count.load(std::memory_order_acquire) !=
             0) {
    std::lock_guard<std::mutex> lock(lupine_blocking_streams_mutex());
    auto &streams = lupine_blocking_streams();
    blocking = std::find(streams.begin(), streams.end(), key) != streams.end();
  }
  if (rpc_write_start_request_on(conn, op, key, flags) < 0) {
    return -1;
  }
  return blocking ? rpc_request_after(conn, kLegacyStreamScope) : 0;
}

extern "C" int lupine_rpc_request_on_each(conn_t *conn,
                                          const void *const *handles,
                                          unsigned int count) {
  for (unsigned int i = 0; handles != nullptr && i < count; ++i) {
    if (rpc_request_on(conn, reinterpret_cast<uintptr_t>(handles[i])) < 0) {
      return -1;
    }
  }
  return 0;
}

extern "C" void lupine_forget_stream_owner(CUstream stream) {
  lupine_retire_stale_fetch_stream(stream);
  conn_t *conn = lupine_route_remote_conn(lupine_route_for_stream(stream));
  uintptr_t key = reinterpret_cast<uintptr_t>(stream);
  // A destroyed stream's scope only matters while the legacy stream still
  // waits for it.
  if (!lupine_retire_blocking_stream(key, &conn, conn != nullptr) &&
      conn != nullptr) {
    rpc_scope_forget(conn, key);
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  lupine_owners<CUstream>().erase(stream);
}

template <typename Handle>
static lupine_route lupine_route_for_known_owner(Handle handle) {
  if (handle == Handle{}) {
    return lupine_route{LUPINE_ROUTE_INVALID, nullptr};
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto &owners = lupine_owners<Handle>();
  auto owner = owners.find(handle);
  return owner == owners.end()
             ? lupine_route{LUPINE_ROUTE_INVALID, nullptr}
             : lupine_route_from_identity(owner->second.route_id);
}

template <typename Handle>
static lupine_route lupine_route_for_owner_or_default(Handle handle) {
  lupine_route route = lupine_route_for_known_owner(handle);
  return route.kind == LUPINE_ROUTE_INVALID ? lupine_route_for_default()
                                            : route;
}

template <typename Handle>
static void lupine_forget_scoped_owner(Handle handle) {
  if (conn_t *conn =
          lupine_route_remote_conn(lupine_route_for_owner_or_default(handle))) {
    rpc_scope_forget(conn, reinterpret_cast<uintptr_t>(handle));
  }
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  lupine_owners<Handle>().erase(handle);
}

extern "C" void lupine_forget_event_owner(CUevent event) {
  lupine_forget_scoped_owner(event);
  lupine_event_forget(&lupine_events, event);
}

extern "C" void lupine_forget_graph_exec_owner(CUgraphExec exec) {
  lupine_forget_scoped_owner(exec);
}

#define LUPINE_DEFINE_OWNER_ROUTE(name, type)                                  \
  extern "C" void lupine_note_##name##_owner_route(type h, lupine_route r) {   \
    lupine_note_owner_route(h, r);                                             \
  }                                                                            \
  extern "C" lupine_route lupine_route_for_##name(type h) {                    \
    return lupine_route_for_owner_or_default(h);                               \
  }

LUPINE_DEFINE_OWNER_ROUTE(context, CUcontext)
LUPINE_DEFINE_OWNER_ROUTE(module, CUmodule)
LUPINE_DEFINE_OWNER_ROUTE(library, CUlibrary)
LUPINE_DEFINE_OWNER_ROUTE(function, CUfunction)
LUPINE_DEFINE_OWNER_ROUTE(stream, CUstream)
LUPINE_DEFINE_OWNER_ROUTE(event, CUevent)
LUPINE_DEFINE_OWNER_ROUTE(memory_pool, CUmemoryPool)
LUPINE_DEFINE_OWNER_ROUTE(graph, CUgraph)
LUPINE_DEFINE_OWNER_ROUTE(graph_node, CUgraphNode)
LUPINE_DEFINE_OWNER_ROUTE(graph_exec, CUgraphExec)
#undef LUPINE_DEFINE_OWNER_ROUTE

// Unlike lupine_route_for_stream, does not fall back to the default route.
extern "C" lupine_route lupine_route_for_known_stream(CUstream stream) {
  return lupine_route_for_known_owner(stream);
}

static bool lupine_lookup_deviceptr_route_locked(
    CUdeviceptr ptr, int *route_id,
    const lupine_deviceptr_allocation_record **alloc_out = nullptr) {
  auto &owners = lupine_owners<CUdeviceptr>();
  auto it = owners.find(ptr);
  if (it != owners.end() && alloc_out == nullptr) {
    if (route_id != nullptr) {
      *route_id = it->second.route_id;
    }
    return true;
  }
  const auto *alloc = lupine_deviceptr_allocation_cache_lookup(ptr);
  if (alloc_out != nullptr) {
    *alloc_out = alloc;
  }
  if (it != owners.end() || alloc != nullptr) {
    if (route_id != nullptr) {
      *route_id = it != owners.end() ? it->second.route_id : alloc->route_id;
    }
    return true;
  }
  return false;
}

static bool
lupine_vmm_lookup_current_route_locked(CUdeviceptr ptr, int *route_id_out,
                                       lupine_vmm_mapping *mapping_out) {
  const auto &table = lupine_vmm_table_state();
  if (ptr == 0 || table.count.load(std::memory_order_acquire) == 0) {
    return false;
  }
  return lupine_vmm_lookup_context_hint_locked(lupine_current_context_hint(),
                                               ptr, route_id_out, mapping_out);
}

extern "C" bool lupine_deviceptr_is_tracked(CUdeviceptr ptr) {
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  return lupine_lookup_deviceptr_route_locked(ptr, nullptr) ||
         lupine_vmm_lookup_any_route_locked(ptr, nullptr, nullptr);
}

extern "C" lupine_route lupine_route_for_deviceptr(CUdeviceptr ptr) {
  int route_id = -2;
  {
    std::lock_guard<std::mutex> lock(lupine_routing_mutex());
    if (lupine_vmm_lookup_current_route_locked(ptr, &route_id, nullptr) ||
        lupine_lookup_deviceptr_route_locked(ptr, &route_id) ||
        lupine_vmm_lookup_any_route_locked(ptr, &route_id, nullptr)) {
      return lupine_route_from_identity(route_id);
    }
  }
  return lupine_route_for_default();
}

lupine_deviceptr_lookup_info lupine_lookup_deviceptr_info(CUdeviceptr ptr) {
  lupine_deviceptr_lookup_info info;
  int route_id = -2;
  lupine_vmm_mapping vmm{};
  const lupine_deviceptr_allocation_record *alloc = nullptr;
  {
    std::lock_guard<std::mutex> lock(lupine_routing_mutex());
    if (lupine_vmm_lookup_current_route_locked(ptr, &route_id, &vmm)) {
      info.tracked = true;
      info.vmm = true;
      info.generation = vmm.generation;
      info.non_uniform_access = vmm.non_uniform_access;
    } else if (lupine_lookup_deviceptr_route_locked(ptr, &route_id, &alloc)) {
      info.tracked = true;
      if (alloc != nullptr && alloc->route_id == route_id) {
        info.generation = alloc->generation;
      }
    } else if (lupine_vmm_lookup_any_route_locked(ptr, &route_id, &vmm)) {
      info.tracked = true;
      info.vmm = true;
      info.generation = vmm.generation;
      info.non_uniform_access = vmm.non_uniform_access;
    }
  }
  info.route = route_id >= -1 ? lupine_route_from_identity(route_id)
                              : lupine_route_for_default();
  return info;
}

lupine_htod_routing_info
lupine_query_htod_routing(CUdeviceptr dst, const void *src, size_t bytes) {
  lupine_htod_routing_info info;
  int dst_route_id = -2;
  const lupine_deviceptr_allocation_record *dst_alloc = nullptr;
  bool dst_known = false;
  {
    std::lock_guard<std::mutex> lock(lupine_routing_mutex());
    if (lupine_vmm_lookup_current_route_locked(dst, &dst_route_id, nullptr)) {
      dst_known = true;
    } else if (lupine_lookup_deviceptr_route_locked(dst, &dst_route_id,
                                                    &dst_alloc)) {
      dst_known = true;
      if (bytes != 0 && dst_alloc != nullptr &&
          dst_alloc->route_id == dst_route_id &&
          dst <= UINT64_MAX - (bytes - 1) &&
          dst_alloc ==
              lupine_deviceptr_allocation_cache_lookup(dst + bytes - 1)) {
        info.dst_allocation_covers = true;
      }
    } else if (lupine_vmm_lookup_any_route_locked(dst, &dst_route_id,
                                                  nullptr)) {
      dst_known = true;
    }
    if (bytes != 0 && src != nullptr) {
      CUdeviceptr src_ptr = reinterpret_cast<CUdeviceptr>(src);
      info.src_deviceptr_tracked =
          lupine_lookup_deviceptr_route_locked(src_ptr, nullptr) ||
          lupine_vmm_lookup_any_route_locked(src_ptr, nullptr, nullptr);
    }
  }
  info.dst_route = dst_known ? lupine_route_from_identity(dst_route_id)
                             : lupine_route_for_default();
  return info;
}

extern "C" CUcontext lupine_context_for_deviceptr(CUdeviceptr ptr) {
  std::lock_guard<std::mutex> lock(lupine_routing_mutex());
  auto owner = lupine_owners<CUdeviceptr>().find(ptr);
  if (owner != lupine_owners<CUdeviceptr>().end() &&
      owner->second.pointer_context != nullptr) {
    return owner->second.pointer_context;
  }
  const auto *allocation = lupine_deviceptr_allocation_cache_lookup(ptr);
  return allocation != nullptr ? allocation->context : nullptr;
}

CUresult lupine_set_current_context_on_route(lupine_route route,
                                             CUcontext ctx) {
  if (route.kind == LUPINE_ROUTE_INVALID) {
    return CUDA_ERROR_DEVICE_UNAVAILABLE;
  }
  // The server lane bound to this thread already has ctx current; setting it
  // again is idempotent, so skip the round trip.
  if (!lupine_route_is_local(route) &&
      lupine_lane_context_cache_matches(lupine_route_identity(route), ctx)) {
    return CUDA_SUCCESS;
  }
  uint64_t epoch = lupine_lane_context_cache_epoch();
  CUresult result = CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (lupine_route_is_local(route)) {
    result = lupine_call_real_cuda_fn("cuCtxSetCurrent", ctx);
  } else if (ctx != nullptr && lupine_routes_share_server(
                                   lupine_route_for_known_owner(ctx), route)) {
    // A live context this client created on this route cannot be refused, so
    // the lane needs no answer: its later requests run after the switch. An
    // unknown or destroyed one still waits, so its error is returned here.
    conn_t *conn = lupine_route_remote_conn(route);
    result = lupine_prepare_rpc(conn) < 0 ||
                     rpc_write_start_request_on(conn, RPC_cuCtxSetCurrent,
                                                RPC_SCOPE_LANE) < 0 ||
                     rpc_write(conn, &ctx, sizeof(ctx)) < 0 ||
                     rpc_write_end(conn) < 0
                 ? CUDA_ERROR_DEVICE_UNAVAILABLE
                 : CUDA_SUCCESS;
  } else {
    conn_t *conn = lupine_route_remote_conn(route);
    if (lupine_prepare_rpc(conn) < 0 ||
        rpc_write_start_request_on(conn, RPC_cuCtxSetCurrent, RPC_SCOPE_LANE) <
            0 ||
        rpc_write(conn, &ctx, sizeof(ctx)) < 0 ||
        rpc_wait_for_response(conn) < 0 ||
        rpc_read(conn, &result, sizeof(result)) < 0 || rpc_read_end(conn) < 0) {
      result = CUDA_ERROR_DEVICE_UNAVAILABLE;
    }
  }
  // The lane just moved to another context, and with it to that context's
  // device and to that context's server. Device answers cached against the old
  // binding are stale even when the set failed and left the lane somewhere
  // unknown.
  lupine_note_device_binding_changed();
  lupine_lane_context_cache_update(lupine_route_identity(route), ctx, epoch,
                                   result == CUDA_SUCCESS);
  return result;
}

extern "C" lupine_route lupine_route_for_current_context() {
  return lupine_route_for_context(lupine_current_context_hint());
}

static lupine_route lupine_route_for_default_context_hint(CUcontext ctx) {
  if (ctx == nullptr) {
    return lupine_route{LUPINE_ROUTE_INVALID, nullptr};
  }

  lupine_route route = lupine_route_for_known_owner(ctx);
  if (route.kind == LUPINE_ROUTE_INVALID) {
    return route;
  }

  if (!lupine_lane_context_cache_matches(lupine_route_identity(route), ctx)) {
    CUresult result = lupine_set_current_context_on_route(route, ctx);
    if (result != CUDA_SUCCESS) {
      return lupine_route{LUPINE_ROUTE_INVALID, nullptr};
    }
  }
  lupine_accept_current_context_hint(ctx);
  return route;
}

extern "C" lupine_route lupine_route_for_default() {
  for (CUcontext hint :
       {lupine_current_context_hint(), lupine_default_context_hint_value(),
        lupine_global_default_context_hint_value()}) {
    lupine_route route = lupine_route_for_default_context_hint(hint);
    if (route.kind != LUPINE_ROUTE_INVALID) {
      return route;
    }
  }
  conn_t *conn = rpc_client_get_connection(0);
  if (conn != nullptr) {
    return lupine_remote_route_for_conn(conn);
  }
  return lupine_local_cuda_available()
             ? lupine_route{LUPINE_ROUTE_LOCAL, nullptr}
             : lupine_route{LUPINE_ROUTE_INVALID, nullptr};
}

extern "C" conn_t *lupine_rpc_conn_for_current_context() {
  return lupine_route_remote_conn(lupine_route_for_current_context());
}

extern "C" conn_t *lupine_rpc_conn_for_event(CUevent event) {
  return lupine_route_remote_conn(lupine_route_for_event(event));
}

extern "C" conn_t *lupine_rpc_conn_for_deviceptr(CUdeviceptr ptr) {
  return lupine_route_remote_conn(lupine_route_for_deviceptr(ptr));
}

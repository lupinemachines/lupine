#include "cuda_compat.h"
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "codegen/gen_rpc_ids.h"
#include "cuda_server.h"
#include "cuda_server_memcpy.h"
#include "quota.h"
#include "rpc.h"

namespace {

uint64_t current_context_key() {
  CUcontext ctx = nullptr;
  return (cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx != nullptr)
             ? reinterpret_cast<uint64_t>(ctx)
             : 0;
}

template <typename T> uint64_t handle_to_u64(T h) {
  if constexpr (std::is_pointer_v<T>) {
    return reinterpret_cast<uint64_t>(h);
  } else {
    return static_cast<uint64_t>(h);
  }
}

template <typename T> bool read_val(conn_t *conn, T *out) {
  return rpc_read(conn, out, sizeof(T)) >= 0;
}

template <typename T> bool read_opt(conn_t *conn, uint8_t *present, T *out) {
  return read_val(conn, present) && (*present == 0 || read_val(conn, out));
}

template <typename T>
int write_result(conn_t *conn, int req, const T &val, CUresult rv) {
  return rpc_write_start_response(conn, req) < 0 ||
                 rpc_write(conn, &val, sizeof(T)) < 0 ||
                 rpc_write(conn, &rv, sizeof(CUresult)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

template <typename T>
int write_opt_result(conn_t *conn, int req, uint8_t present, const T &val,
                     CUresult rv) {
  return rpc_write_start_response(conn, req) < 0 ||
                 (present && rpc_write(conn, &val, sizeof(T)) < 0) ||
                 rpc_write(conn, &rv, sizeof(CUresult)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int write_void_result(conn_t *conn, int req, CUresult rv) {
  if (lupine_unanswered(conn, rv)) {
    return 0;
  }
  return rpc_write_start_response(conn, req) < 0 ||
                 rpc_write(conn, &rv, sizeof(CUresult)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Race-safe destroy: untrack BEFORE calling driver destroy so a concurrent
// lane reusing the same handle value cannot lose its live record; restore on
// failure.
template <typename HandleT, typename CallFn>
int quota_destroy_handle(conn_t *conn, lupine_handle_kind kind, CallFn &&fn) {
  HandleT h{};
  int req;
  if (!read_val(conn, &h) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  uint64_t key = handle_to_u64(h);
  auto taken = key != 0 ? lupine_quota_take_handle(conn, kind, key)
                        : lupine_quota_handle_record{};
  CUresult rv = fn(h);
  if (rv != CUDA_SUCCESS && taken.found) {
    lupine_quota_restore_handle(conn, kind, key, taken);
  }
  return write_void_result(conn, req, rv);
}

template <typename CallFn>
int quota_alloc_device(conn_t *conn, int req, uint8_t dptr_present,
                       CUdeviceptr dptr, size_t bytesize, CallFn &&fn) {
  CUresult rv;
  auto mem_guard =
      lupine_quota_acquire_guard(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, bytesize);
  if (!mem_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    rv = fn(dptr_present ? &dptr : nullptr);
    if (rv == CUDA_SUCCESS && dptr_present && dptr != 0) {
      mem_guard.commit();
      lupine_quota_track_device_alloc(conn, static_cast<uint64_t>(dptr),
                                      bytesize, current_context_key());
    }
  }
  return write_opt_result(conn, req, dptr_present, dptr, rv);
}

template <typename HandleT, typename CallFn>
int quota_create_opt_handle(conn_t *conn, int req, lupine_handle_kind kind,
                            bool bind_ctx, uint8_t present, HandleT h,
                            uint64_t gpu_bytes, CallFn &&fn) {
  CUresult rv;
  auto handle_guard = lupine_quota_acquire_guard(conn, LUPINE_QUOTA_HANDLES, 1);
  auto mem_guard =
      (handle_guard && gpu_bytes != 0)
          ? lupine_quota_acquire_guard(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                                       gpu_bytes)
          : lupine_quota_guard(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, 0, true);
  if (!handle_guard || !mem_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    rv = fn(present ? &h : nullptr);
    uint64_t key = handle_to_u64(h);
    if (rv == CUDA_SUCCESS && present && key != 0) {
      handle_guard.commit();
      mem_guard.commit();
      lupine_quota_track_handle(
          conn, kind, key, bind_ctx ? current_context_key() : 0, gpu_bytes);
    }
  }
  return write_opt_result(conn, req, present, h, rv);
}

template <typename HandleT, typename CallFn>
int quota_create_handle(conn_t *conn, int req, lupine_handle_kind kind,
                        bool bind_ctx, HandleT h, CallFn &&fn) {
  CUresult rv;
  auto handle_guard = lupine_quota_acquire_guard(conn, LUPINE_QUOTA_HANDLES, 1);
  if (!handle_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    rv = fn(&h);
    uint64_t key = handle_to_u64(h);
    if (rv == CUDA_SUCCESS && key != 0) {
      handle_guard.commit();
      lupine_quota_track_handle(conn, kind, key,
                                bind_ctx ? current_context_key() : 0);
    }
  }
  return write_result(conn, req, h, rv);
}

uint64_t safe_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) {
    return 0;
  }
  return a > std::numeric_limits<uint64_t>::max() / b
             ? std::numeric_limits<uint64_t>::max()
             : a * b;
}

uint64_t array_format_bytes(CUarray_format format) {
  switch (format) {
  case CU_AD_FORMAT_UNSIGNED_INT8:
  case CU_AD_FORMAT_SIGNED_INT8:
    return 1;
  case CU_AD_FORMAT_UNSIGNED_INT16:
  case CU_AD_FORMAT_SIGNED_INT16:
  case CU_AD_FORMAT_HALF:
    return 2;
  default:
    return 4;
  }
}

uint64_t estimate_array_bytes(const CUDA_ARRAY_DESCRIPTOR *desc) {
  if (desc == nullptr) {
    return 0;
  }
  return safe_mul(safe_mul(desc->Width, desc->Height ? desc->Height : 1),
                  safe_mul(desc->NumChannels ? desc->NumChannels : 1,
                           array_format_bytes(desc->Format)));
}

uint64_t estimate_array3d_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc) {
  if (desc == nullptr) {
    return 0;
  }
  return safe_mul(
      safe_mul(safe_mul(desc->Width, desc->Height ? desc->Height : 1),
               desc->Depth ? desc->Depth : 1),
      safe_mul(desc->NumChannels ? desc->NumChannels : 1,
               array_format_bytes(desc->Format)));
}

uint64_t estimate_mipmapped_array_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc,
                                        unsigned int levels) {
  uint64_t base = estimate_array3d_bytes(desc);
  if (levels <= 1 || base == 0) {
    return base;
  }
  uint64_t extra = base / 3;
  return base > std::numeric_limits<uint64_t>::max() - extra
             ? std::numeric_limits<uint64_t>::max()
             : base + extra;
}

struct graph_mem_alloc_quota_token {
  conn_t *conn = nullptr;
  uint64_t bytes = 0;
};

void CUDA_CB release_graph_mem_alloc_quota(void *opaque) {
  auto *tok = static_cast<graph_mem_alloc_quota_token *>(opaque);
  if (tok->bytes != 0) {
    lupine_quota_release(tok->conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, tok->bytes);
  }
  delete tok;
}

int quota_handle_cuMemGetInfo_v2(conn_t *conn) {
  uint8_t free_present = 0, total_present = 0;
  size_t free_bytes{}, total_bytes{};
  int req;
  if (!read_opt(conn, &free_present, &free_bytes) ||
      !read_opt(conn, &total_present, &total_bytes) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult rv = cuMemGetInfo_v2(free_present ? &free_bytes : nullptr,
                                total_present ? &total_bytes : nullptr);
  if (rv == CUDA_SUCCESS) {
    uint64_t limit =
        lupine_quota_effective_limit(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES);
    if (limit != 0) {
      uint64_t used =
          lupine_quota_current_usage(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES);
      uint64_t remaining = limit > used ? limit - used : 0;
      if (total_present && static_cast<uint64_t>(total_bytes) > limit) {
        total_bytes = static_cast<size_t>(limit);
      }
      if (free_present && static_cast<uint64_t>(free_bytes) > remaining) {
        free_bytes = static_cast<size_t>(remaining);
      }
      if (free_present && total_present && free_bytes > total_bytes) {
        free_bytes = total_bytes;
      }
    }
  }
  return rpc_write_start_response(conn, req) < 0 ||
                 (free_present &&
                  rpc_write(conn, &free_bytes, sizeof(size_t)) < 0) ||
                 (total_present &&
                  rpc_write(conn, &total_bytes, sizeof(size_t)) < 0) ||
                 rpc_write(conn, &rv, sizeof(CUresult)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int quota_handle_cuMemAlloc_v2(conn_t *conn) {
  uint8_t dptr_present = 0;
  CUdeviceptr dptr{};
  size_t bytesize{};
  int req;
  if (!read_opt(conn, &dptr_present, &dptr) || !read_val(conn, &bytesize) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_alloc_device(
      conn, req, dptr_present, dptr, bytesize,
      [&](CUdeviceptr *p) { return cuMemAlloc_v2(p, bytesize); });
}

int quota_handle_cuMemAllocPitch_v2(conn_t *conn) {
  uint8_t dptr_present = 0, pPitch_present = 0;
  CUdeviceptr dptr{};
  size_t pPitch{}, WidthInBytes{}, Height{};
  unsigned int ElementSizeBytes{};
  int req;
  if (!read_opt(conn, &dptr_present, &dptr) ||
      !read_opt(conn, &pPitch_present, &pPitch) ||
      !read_val(conn, &WidthInBytes) || !read_val(conn, &Height) ||
      !read_val(conn, &ElementSizeBytes) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  uint64_t min_bytes = safe_mul(WidthInBytes, Height);
  CUresult rv;
  auto mem_guard = lupine_quota_acquire_guard(
      conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, min_bytes);
  if (!mem_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    // Preserve exact null-pitch semantics when pPitch_present == 0.
    rv = cuMemAllocPitch_v2(dptr_present ? &dptr : nullptr,
                            pPitch_present ? &pPitch : nullptr, WidthInBytes,
                            Height, ElementSizeBytes);
    if (rv == CUDA_SUCCESS && dptr_present && dptr != 0) {
      uint64_t actual_bytes =
          pPitch_present ? safe_mul(pPitch, Height) : min_bytes;
      bool ok = true;
      if (actual_bytes > min_bytes) {
        ok = lupine_quota_try_acquire(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                                      actual_bytes - min_bytes);
      } else if (actual_bytes < min_bytes) {
        lupine_quota_release(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                             min_bytes - actual_bytes);
      }
      if (!ok) {
        (void)cuMemFree_v2(dptr);
        dptr = 0;
        rv = CUDA_ERROR_OUT_OF_MEMORY;
      } else {
        mem_guard.commit();
        lupine_quota_track_device_alloc(conn, static_cast<uint64_t>(dptr),
                                        actual_bytes, current_context_key());
      }
    }
  }
  return rpc_write_start_response(conn, req) < 0 ||
                 (dptr_present &&
                  rpc_write(conn, &dptr, sizeof(CUdeviceptr)) < 0) ||
                 (pPitch_present &&
                  rpc_write(conn, &pPitch, sizeof(size_t)) < 0) ||
                 rpc_write(conn, &rv, sizeof(CUresult)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int quota_handle_cuMemAllocHost_v2(conn_t *conn) {
  void *pp{};
  size_t bytesize{};
  int req;
  if (!read_val(conn, &pp) || !read_val(conn, &bytesize) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult rv;
  auto host_guard = lupine_acquire_host_staging_guard(conn, bytesize);
  if (!host_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    rv = cuMemAllocHost_v2(&pp, bytesize);
    if (rv == CUDA_SUCCESS && pp != nullptr) {
      host_guard.commit();
      lupine_quota_track_host_alloc(conn, reinterpret_cast<uintptr_t>(pp),
                                    bytesize, current_context_key());
    }
  }
  return write_result(conn, req, pp, rv);
}

int quota_handle_cuMemAllocAsync(conn_t *conn) {
  uint8_t dptr_present = 0;
  CUdeviceptr dptr{};
  size_t bytesize{};
  CUstream hStream{};
  int req;
  if (!read_opt(conn, &dptr_present, &dptr) || !read_val(conn, &bytesize) ||
      !read_val(conn, &hStream) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_alloc_device(
      conn, req, dptr_present, dptr, bytesize,
      [&](CUdeviceptr *p) { return cuMemAllocAsync(p, bytesize, hStream); });
}

int quota_handle_cuMemAllocFromPoolAsync(conn_t *conn) {
  uint8_t dptr_present = 0;
  CUdeviceptr dptr{};
  size_t bytesize{};
  CUmemoryPool pool{};
  CUstream hStream{};
  int req;
  if (!read_opt(conn, &dptr_present, &dptr) || !read_val(conn, &bytesize) ||
      !read_val(conn, &pool) || !read_val(conn, &hStream) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_alloc_device(
      conn, req, dptr_present, dptr, bytesize, [&](CUdeviceptr *p) {
        return cuMemAllocFromPoolAsync(p, bytesize, pool, hStream);
      });
}

int quota_handle_cuMemFreeAsync(conn_t *conn) {
  CUdeviceptr dptr{};
  CUstream hStream{};
  int req;
  if (!read_val(conn, &dptr) || !read_val(conn, &hStream) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  auto taken =
      dptr != 0
          ? lupine_quota_take_device_alloc(conn, static_cast<uint64_t>(dptr))
          : lupine_quota_alloc_record{};
  CUresult rv = cuMemFreeAsync(dptr, hStream);
  if (rv != CUDA_SUCCESS && taken.bytes != 0) {
    lupine_quota_restore_device_alloc(conn, static_cast<uint64_t>(dptr), taken);
  }
  return write_void_result(conn, req, rv);
}

int quota_handle_cuMemCreate(conn_t *conn) {
  uint8_t handle_present = 0, prop_present = 0;
  CUmemGenericAllocationHandle handle{};
  size_t size{};
  CUmemAllocationProp prop{};
  unsigned long long flags{};
  int req;
  if (!read_opt(conn, &handle_present, &handle) || !read_val(conn, &size) ||
      !read_opt(conn, &prop_present, &prop) || !read_val(conn, &flags) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult rv;
  auto handle_guard = lupine_quota_acquire_guard(conn, LUPINE_QUOTA_HANDLES, 1);
  auto mem_guard = handle_guard ? lupine_quota_acquire_guard(
                                      conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, size)
                                : lupine_quota_guard();
  if (!handle_guard || !mem_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    rv = cuMemCreate(handle_present ? &handle : nullptr, size,
                     prop_present ? &prop : nullptr, flags);
    if (rv == CUDA_SUCCESS && handle_present && handle != 0) {
      handle_guard.commit();
      mem_guard.commit();
      lupine_quota_track_vmm_alloc(conn, static_cast<uint64_t>(handle), size);
    }
  }
  return write_opt_result(conn, req, handle_present, handle, rv);
}

int quota_handle_cuMemRelease(conn_t *conn) {
  CUmemGenericAllocationHandle handle{};
  int req;
  if (!read_val(conn, &handle) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  auto tok =
      handle != 0
          ? lupine_quota_take_vmm_handle(conn, static_cast<uint64_t>(handle))
          : lupine_quota_vmm_release_token{};
  CUresult rv = cuMemRelease(handle);
  if (rv != CUDA_SUCCESS && (tok.released_handle || tok.released_bytes)) {
    lupine_quota_restore_vmm_handle(conn, tok);
  }
  return write_void_result(conn, req, rv);
}

int quota_handle_cuMemMap(conn_t *conn) {
  CUdeviceptr ptr{};
  size_t size{}, offset{};
  CUmemGenericAllocationHandle handle{};
  unsigned long long flags{};
  int req;
  if (!read_val(conn, &ptr) || !read_val(conn, &size) ||
      !read_val(conn, &offset) || !read_val(conn, &handle) ||
      !read_val(conn, &flags) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult rv = cuMemMap(ptr, size, offset, handle, flags);
  if (rv == CUDA_SUCCESS && ptr != 0 && handle != 0) {
    lupine_quota_track_vmm_map(conn, static_cast<uint64_t>(ptr), size,
                               static_cast<uint64_t>(handle));
  }
  return write_void_result(conn, req, rv);
}

int quota_handle_cuMemUnmap(conn_t *conn) {
  CUdeviceptr ptr{};
  size_t size{};
  int req;
  if (!read_val(conn, &ptr) || !read_val(conn, &size) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  auto tok = ptr != 0
                 ? lupine_quota_take_vmm_unmap(conn, static_cast<uint64_t>(ptr))
                 : lupine_quota_vmm_unmap_token{};
  CUresult rv = cuMemUnmap(ptr, size);
  if (rv != CUDA_SUCCESS && tok.found) {
    lupine_quota_restore_vmm_unmap(conn, tok);
  }
  return write_void_result(conn, req, rv);
}

int quota_handle_cuGraphAddMemAllocNode(conn_t *conn) {
  uint8_t phGraphNode_present = 0;
  CUgraphNode phGraphNode{};
  CUgraph hGraph{};
  size_t numDependencies{};
  lupine_scratch_buffer<256> deps_buf;
  CUgraphNode *dependencies = nullptr;
  uint8_t dependencies_null = 0;
  CUDA_MEM_ALLOC_NODE_PARAMS nodeParams{};
  lupine_scratch_buffer<256> access_buf;
  int req;
  if (!read_opt(conn, &phGraphNode_present, &phGraphNode) ||
      !read_val(conn, &hGraph) || !read_val(conn, &numDependencies) ||
      !read_val(conn, &dependencies_null) ||
      (!dependencies_null &&
       deps_buf.read_array(conn, dependencies, numDependencies,
                           sizeof(const CUgraphNode), false) < 0) ||
      !read_val(conn, &nodeParams) ||
      access_buf.read_into(conn, nodeParams.accessDescs,
                           static_cast<size_t>(nodeParams.accessDescCount),
                           sizeof(*nodeParams.accessDescs)) < 0 ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  lupine_graph_push_dependencies(dependencies, numDependencies);
  CUresult rv;
  auto mem_guard = lupine_quota_acquire_guard(
      conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, nodeParams.bytesize);
  if (!mem_guard) {
    rv = CUDA_ERROR_OUT_OF_MEMORY;
  } else {
    rv = cuGraphAddMemAllocNode(phGraphNode_present ? &phGraphNode : nullptr,
                                hGraph, dependencies, numDependencies,
                                &nodeParams);
    if (rv == CUDA_SUCCESS && mem_guard.amount() != 0 && hGraph != nullptr) {
      auto *tok = new graph_mem_alloc_quota_token{conn, mem_guard.amount()};
      CUuserObject obj = nullptr;
      if (cuUserObjectCreate(&obj, tok, release_graph_mem_alloc_quota, 1,
                             CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) ==
              CUDA_SUCCESS &&
          cuGraphRetainUserObject(hGraph, obj, 1, CU_GRAPH_USER_OBJECT_MOVE) ==
              CUDA_SUCCESS) {
        mem_guard.commit();
      } else {
        if (obj != nullptr) {
          (void)cuUserObjectRelease(obj, 1);
        } else {
          delete tok;
        }
        mem_guard.commit();
      }
    }
  }
  return rpc_write_start_response(conn, req) < 0 ||
                 (phGraphNode_present &&
                  rpc_write(conn, &phGraphNode, sizeof(CUgraphNode)) < 0) ||
                 rpc_write(conn, &nodeParams, sizeof(nodeParams)) < 0 ||
                 rpc_write(conn, &rv, sizeof(CUresult)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int quota_handle_cuArrayCreate_v2(conn_t *conn) {
  uint8_t handle_present = 0, desc_present = 0;
  CUarray h{};
  CUDA_ARRAY_DESCRIPTOR desc{};
  int req;
  if (!read_opt(conn, &handle_present, &h) ||
      !read_opt(conn, &desc_present, &desc) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::array, true, handle_present, h,
      desc_present ? estimate_array_bytes(&desc) : 0, [&](CUarray *out) {
        return cuArrayCreate_v2(out, desc_present ? &desc : nullptr);
      });
}

int quota_handle_cuArray3DCreate_v2(conn_t *conn) {
  uint8_t handle_present = 0, desc_present = 0;
  CUarray h{};
  CUDA_ARRAY3D_DESCRIPTOR desc{};
  int req;
  if (!read_opt(conn, &handle_present, &h) ||
      !read_opt(conn, &desc_present, &desc) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::array, true, handle_present, h,
      desc_present ? estimate_array3d_bytes(&desc) : 0, [&](CUarray *out) {
        return cuArray3DCreate_v2(out, desc_present ? &desc : nullptr);
      });
}

int quota_handle_cuMipmappedArrayCreate(conn_t *conn) {
  uint8_t handle_present = 0, desc_present = 0;
  CUmipmappedArray h{};
  CUDA_ARRAY3D_DESCRIPTOR desc{};
  unsigned int levels{};
  int req;
  if (!read_opt(conn, &handle_present, &h) ||
      !read_opt(conn, &desc_present, &desc) || !read_val(conn, &levels) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::mipmapped_array, true, handle_present, h,
      desc_present ? estimate_mipmapped_array_bytes(&desc, levels) : 0,
      [&](CUmipmappedArray *out) {
        return cuMipmappedArrayCreate(out, desc_present ? &desc : nullptr,
                                      levels);
      });
}

int quota_handle_cuStreamCreate(conn_t *conn) {
  CUstream h{};
  unsigned int flags{};
  int req;
  if (!read_val(conn, &h) || !read_val(conn, &flags) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_handle(
      conn, req, lupine_handle_kind::stream, true, h,
      [&](CUstream *out) { return cuStreamCreate(out, flags); });
}

int quota_handle_cuStreamCreateWithPriority(conn_t *conn) {
  CUstream h{};
  unsigned int flags{};
  int priority{};
  int req;
  if (!read_val(conn, &h) || !read_val(conn, &flags) ||
      !read_val(conn, &priority) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_handle(
      conn, req, lupine_handle_kind::stream, true, h, [&](CUstream *out) {
        return cuStreamCreateWithPriority(out, flags, priority);
      });
}

int quota_handle_cuEventCreate(conn_t *conn) {
  CUevent h{};
  unsigned int flags{};
  int req;
  if (!read_val(conn, &h) || !read_val(conn, &flags) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_handle(
      conn, req, lupine_handle_kind::event, true, h,
      [&](CUevent *out) { return cuEventCreate(out, flags); });
}

int quota_handle_cuGraphCreate(conn_t *conn) {
  uint8_t present = 0;
  CUgraph h{};
  unsigned int flags{};
  int req;
  if (!read_opt(conn, &present, &h) || !read_val(conn, &flags) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::graph, false, present, h, 0,
      [&](CUgraph *out) { return cuGraphCreate(out, flags); });
}

int quota_handle_cuMemPoolCreate(conn_t *conn) {
  uint8_t handle_present = 0, props_present = 0;
  CUmemoryPool h{};
  CUmemPoolProps props{};
  int req;
  if (!read_opt(conn, &handle_present, &h) ||
      !read_opt(conn, &props_present, &props) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(conn, req, lupine_handle_kind::mem_pool, false,
                                 handle_present, h, 0, [&](CUmemoryPool *out) {
                                   return cuMemPoolCreate(
                                       out, props_present ? &props : nullptr);
                                 });
}

int quota_handle_cuTexObjectCreate(conn_t *conn) {
  uint8_t obj_p = 0, res_p = 0, tex_p = 0, view_p = 0;
  CUtexObject obj{};
  CUDA_RESOURCE_DESC res{};
  CUDA_TEXTURE_DESC tex{};
  CUDA_RESOURCE_VIEW_DESC view{};
  int req;
  if (!read_opt(conn, &obj_p, &obj) || !read_opt(conn, &res_p, &res) ||
      !read_opt(conn, &tex_p, &tex) || !read_opt(conn, &view_p, &view) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(conn, req, lupine_handle_kind::tex_object,
                                 true, obj_p, obj, 0, [&](CUtexObject *out) {
                                   return cuTexObjectCreate(
                                       out, res_p ? &res : nullptr,
                                       tex_p ? &tex : nullptr,
                                       view_p ? &view : nullptr);
                                 });
}

int quota_handle_cuSurfObjectCreate(conn_t *conn) {
  uint8_t obj_p = 0, res_p = 0;
  CUsurfObject obj{};
  CUDA_RESOURCE_DESC res{};
  int req;
  if (!read_opt(conn, &obj_p, &obj) || !read_opt(conn, &res_p, &res) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(conn, req, lupine_handle_kind::surf_object,
                                 true, obj_p, obj, 0, [&](CUsurfObject *out) {
                                   return cuSurfObjectCreate(
                                       out, res_p ? &res : nullptr);
                                 });
}

int quota_handle_cuTexRefCreate(conn_t *conn) {
  uint8_t present = 0;
  CUtexref h{};
  int req;
  if (!read_opt(conn, &present, &h) || (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(conn, req, lupine_handle_kind::tex_ref, true,
                                 present, h, 0, cuTexRefCreate);
}

int quota_handle_cuImportExternalMemory(conn_t *conn) {
  uint8_t handle_p = 0, desc_p = 0;
  CUexternalMemory h{};
  CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
  int req;
  if (!read_opt(conn, &handle_p, &h) || !read_opt(conn, &desc_p, &desc) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::external_memory, false, handle_p, h, 0,
      [&](CUexternalMemory *out) {
        return cuImportExternalMemory(out, desc_p ? &desc : nullptr);
      });
}

int quota_handle_cuImportExternalSemaphore(conn_t *conn) {
  uint8_t handle_p = 0, desc_p = 0;
  CUexternalSemaphore h{};
  CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc{};
  int req;
  if (!read_opt(conn, &handle_p, &h) || !read_opt(conn, &desc_p, &desc) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::external_semaphore, false, handle_p, h, 0,
      [&](CUexternalSemaphore *out) {
        return cuImportExternalSemaphore(out, desc_p ? &desc : nullptr);
      });
}

#if CUDA_VERSION >= 12040
int quota_handle_cuGreenCtxCreate(conn_t *conn) {
  uint8_t present = 0;
  CUgreenCtx h{};
  CUdevResourceDesc desc{};
  CUdevice dev{};
  unsigned int flags{};
  int req;
  if (!read_opt(conn, &present, &h) || !read_val(conn, &desc) ||
      !read_val(conn, &dev) || !read_val(conn, &flags) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(
      conn, req, lupine_handle_kind::green_ctx, false, present, h, 0,
      [&](CUgreenCtx *out) { return cuGreenCtxCreate(out, desc, dev, flags); });
}
#endif

#if CUDA_VERSION >= 12050
int quota_handle_cuGreenCtxStreamCreate(conn_t *conn) {
  uint8_t present = 0;
  CUstream h{};
  CUgreenCtx greenCtx{};
  unsigned int flags{};
  int priority{};
  int req;
  if (!read_opt(conn, &present, &h) || !read_val(conn, &greenCtx) ||
      !read_val(conn, &flags) || !read_val(conn, &priority) ||
      (req = rpc_read_end(conn)) < 0) {
    return -1;
  }
  return quota_create_opt_handle(conn, req, lupine_handle_kind::stream, false,
                                 present, h, 0, [&](CUstream *out) {
                                   return cuGreenCtxStreamCreate(
                                       out, greenCtx, flags, priority);
                                 });
}
#endif

#define DEFINE_DESTROY_HANDLER(Name, HandleT, Kind)                            \
  int quota_handle_##Name(conn_t *conn) {                                      \
    return quota_destroy_handle<HandleT>(conn, lupine_handle_kind::Kind,       \
                                         Name);                                \
  }

DEFINE_DESTROY_HANDLER(cuArrayDestroy, CUarray, array)
DEFINE_DESTROY_HANDLER(cuMipmappedArrayDestroy, CUmipmappedArray,
                       mipmapped_array)
DEFINE_DESTROY_HANDLER(cuModuleUnload, CUmodule, module)
DEFINE_DESTROY_HANDLER(cuStreamDestroy_v2, CUstream, stream)
DEFINE_DESTROY_HANDLER(cuMemPoolDestroy, CUmemoryPool, mem_pool)
DEFINE_DESTROY_HANDLER(cuTexObjectDestroy, CUtexObject, tex_object)
DEFINE_DESTROY_HANDLER(cuSurfObjectDestroy, CUsurfObject, surf_object)
DEFINE_DESTROY_HANDLER(cuTexRefDestroy, CUtexref, tex_ref)
DEFINE_DESTROY_HANDLER(cuDestroyExternalMemory, CUexternalMemory,
                       external_memory)
DEFINE_DESTROY_HANDLER(cuDestroyExternalSemaphore, CUexternalSemaphore,
                       external_semaphore)
#if CUDA_VERSION >= 12040
DEFINE_DESTROY_HANDLER(cuGreenCtxDestroy, CUgreenCtx, green_ctx)
#endif
#undef DEFINE_DESTROY_HANDLER

} // namespace

RequestHandler lupine_cuda_quota_handler_lookup(int op) {
  switch (op) {
  case RPC_cuMemGetInfo_v2:
    return quota_handle_cuMemGetInfo_v2;
  case RPC_cuMemAlloc_v2:
    return quota_handle_cuMemAlloc_v2;
  case RPC_cuMemAllocPitch_v2:
    return quota_handle_cuMemAllocPitch_v2;
  case RPC_cuMemAllocHost_v2:
    return quota_handle_cuMemAllocHost_v2;
  case RPC_cuMemAllocAsync:
    return quota_handle_cuMemAllocAsync;
  case RPC_cuMemAllocFromPoolAsync:
    return quota_handle_cuMemAllocFromPoolAsync;
  case RPC_cuMemFreeAsync:
    return quota_handle_cuMemFreeAsync;
  case RPC_cuMemCreate:
    return quota_handle_cuMemCreate;
  case RPC_cuMemRelease:
    return quota_handle_cuMemRelease;
  case RPC_cuMemMap:
    return quota_handle_cuMemMap;
  case RPC_cuMemUnmap:
    return quota_handle_cuMemUnmap;
  case RPC_cuGraphAddMemAllocNode:
    return quota_handle_cuGraphAddMemAllocNode;
  case RPC_cuArrayCreate_v2:
    return quota_handle_cuArrayCreate_v2;
  case RPC_cuArray3DCreate_v2:
    return quota_handle_cuArray3DCreate_v2;
  case RPC_cuArrayDestroy:
    return quota_handle_cuArrayDestroy;
  case RPC_cuMipmappedArrayCreate:
    return quota_handle_cuMipmappedArrayCreate;
  case RPC_cuMipmappedArrayDestroy:
    return quota_handle_cuMipmappedArrayDestroy;
  case RPC_cuModuleUnload:
    return quota_handle_cuModuleUnload;
  case RPC_cuStreamCreate:
    return quota_handle_cuStreamCreate;
  case RPC_cuStreamCreateWithPriority:
    return quota_handle_cuStreamCreateWithPriority;
  case RPC_cuStreamDestroy_v2:
    return quota_handle_cuStreamDestroy_v2;
  case RPC_cuEventCreate:
    return quota_handle_cuEventCreate;
  case RPC_cuGraphCreate:
    return quota_handle_cuGraphCreate;
  case RPC_cuMemPoolCreate:
    return quota_handle_cuMemPoolCreate;
  case RPC_cuMemPoolDestroy:
    return quota_handle_cuMemPoolDestroy;
  case RPC_cuTexObjectCreate:
    return quota_handle_cuTexObjectCreate;
  case RPC_cuTexObjectDestroy:
    return quota_handle_cuTexObjectDestroy;
  case RPC_cuSurfObjectCreate:
    return quota_handle_cuSurfObjectCreate;
  case RPC_cuSurfObjectDestroy:
    return quota_handle_cuSurfObjectDestroy;
  case RPC_cuTexRefCreate:
    return quota_handle_cuTexRefCreate;
  case RPC_cuTexRefDestroy:
    return quota_handle_cuTexRefDestroy;
  case RPC_cuImportExternalMemory:
    return quota_handle_cuImportExternalMemory;
  case RPC_cuDestroyExternalMemory:
    return quota_handle_cuDestroyExternalMemory;
  case RPC_cuImportExternalSemaphore:
    return quota_handle_cuImportExternalSemaphore;
  case RPC_cuDestroyExternalSemaphore:
    return quota_handle_cuDestroyExternalSemaphore;
#if CUDA_VERSION >= 12040
  case RPC_cuGreenCtxCreate:
    return quota_handle_cuGreenCtxCreate;
  case RPC_cuGreenCtxDestroy:
    return quota_handle_cuGreenCtxDestroy;
#endif
#if CUDA_VERSION >= 12050
  case RPC_cuGreenCtxStreamCreate:
    return quota_handle_cuGreenCtxStreamCreate;
#endif
  default:
    return nullptr;
  }
}

bool lupine_cuda_op_exempt_from_request_quota(int op) {
  switch (op) {
  case RPC_cuMemFree_v2:
  case RPC_cuMemFreeHost:
  case RPC_cuMemFreeAsync:
  case RPC_cuMemRelease:
  case RPC_cuMemUnmap:
  case RPC_cuArrayDestroy:
  case RPC_cuMipmappedArrayDestroy:
  case RPC_cuModuleUnload:
  case RPC_cuLibraryUnload:
  case RPC_cuLinkDestroy:
  case RPC_cuStreamDestroy_v2:
  case RPC_cuEventDestroy_v2:
  case RPC_cuGraphDestroy:
  case RPC_cuGraphExecDestroy:
  case RPC_cuMemPoolDestroy:
  case RPC_cuTexObjectDestroy:
  case RPC_cuSurfObjectDestroy:
  case RPC_cuTexRefDestroy:
  case RPC_cuDestroyExternalMemory:
  case RPC_cuDestroyExternalSemaphore:
  case RPC_cuCtxDestroy_v2:
  case RPC_cuCtxDetach:
  case RPC_cuDevicePrimaryCtxRelease_v2:
  case RPC_cuDevicePrimaryCtxReset_v2:
#if CUDA_VERSION >= 12040
  case RPC_cuGreenCtxDestroy:
#endif
#if CUDA_VERSION >= 12090
  case RPC_cuLogsUnregisterCallback:
#endif
#ifdef __linux__
  case LUPINE_RPC_lupineDeviceClose:
#endif
    return true;
  default:
    return false;
  }
}

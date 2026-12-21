#pragma once

#include <cuda.h>
#include <mutex>
#include <optional>
#include <vector>

namespace graphics {
struct mapping {
  unsigned int map_flags = 0;
  bool mapped = false;
  bool layered = false;
  CUdeviceptr device = 0;
  size_t size = 0;
  std::vector<CUmipmappedArray> layers;
  unsigned int mip_levels = 0;
};

// Keep the resource alive and its mapping stable while the caller uses it.
class locked_mapping {
  std::lock_guard<std::mutex> lock;
  mapping *const value;

public:
  explicit locked_mapping(CUgraphicsResource resource);
  mapping *operator->() const { return value; }
  explicit operator bool() const { return value != nullptr; }
  CUresult status() const {
    if (!value)
      return CUDA_ERROR_INVALID_HANDLE;
    return value->mapped ? CUDA_SUCCESS : CUDA_ERROR_NOT_MAPPED;
  }
};

bool has_context();
CUresult UnregisterResource(CUgraphicsResource resource);
CUresult Register(CUgraphicsResource *out, unsigned int name,
                  std::optional<unsigned int> target, unsigned int flags);
CUresult TransferResources(unsigned int count, CUgraphicsResource *resources,
                           CUstream stream, bool map);
} // namespace graphics

#pragma once

#include <cuda.h>
#include <optional>

namespace graphics {
CUresult MappedArray(CUgraphicsResource resource, CUarray *array,
                     unsigned int layer, unsigned int level);
CUresult MappedMipmappedArray(CUgraphicsResource resource,
                              CUmipmappedArray *array);
CUresult MappedPointer(CUgraphicsResource resource, CUdeviceptr *ptr,
                       size_t *size);
CUresult SetMapFlags(CUgraphicsResource resource, unsigned int flags);
CUresult GetDevices(unsigned int *pCudaDeviceCount, CUdevice *pCudaDevices,
                    unsigned int cudaDeviceCount, unsigned int deviceList);
CUresult UnregisterResource(CUgraphicsResource resource);
CUresult Register(CUgraphicsResource *out, unsigned int name,
                  std::optional<unsigned int> target, unsigned int flags);
CUresult TransferResources(unsigned int count, CUgraphicsResource *resources,
                           CUstream stream, bool map);
} // namespace graphics

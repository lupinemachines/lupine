#ifndef LUPINE_CUDA_CLIENT_GRAPHICS_H
#define LUPINE_CUDA_CLIENT_GRAPHICS_H

#define LUPINE_CUDA_COMPAT_TYPES_ONLY
#include "cuda_compat.h"
#undef LUPINE_CUDA_COMPAT_TYPES_ONLY

namespace graphics {
// Graphics interop on a remote route. A registered OpenGL object lives in the
// client's GL context, which the server cannot reach, so the client keeps a
// CUDA copy on the server: mapping uploads the GL contents into it and
// unmapping writes them back.
CUresult GLRegisterBuffer(CUgraphicsResource *pCudaResource, GLuint buffer,
                          unsigned int Flags);
CUresult GLRegisterImage(CUgraphicsResource *pCudaResource, GLuint image,
                         GLenum target, unsigned int Flags);
CUresult GLGetDevices(unsigned int *pCudaDeviceCount, CUdevice *pCudaDevices,
                      unsigned int cudaDeviceCount, CUGLDeviceList deviceList);
CUresult UnregisterResource(CUgraphicsResource resource);
CUresult SubResourceGetMappedArray(CUarray *pArray, CUgraphicsResource resource,
                                   unsigned int arrayIndex,
                                   unsigned int mipLevel);
CUresult ResourceGetMappedMipmappedArray(CUmipmappedArray *pMipmappedArray,
                                         CUgraphicsResource resource);
CUresult ResourceGetMappedPointer(CUdeviceptr *pDevPtr, size_t *pSize,
                                  CUgraphicsResource resource);
CUresult ResourceSetMapFlags(CUgraphicsResource resource, unsigned int flags);
CUresult TransferResources(unsigned int count, CUgraphicsResource *resources,
                           CUstream stream, bool map);
} // namespace graphics

#endif

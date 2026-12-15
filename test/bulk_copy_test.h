#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <vector>

inline void check_cuda(CUresult result, const char *operation) {
  if (result != CUDA_SUCCESS) {
    const char *name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 name ? name : "unknown", static_cast<int>(result));
    std::exit(EXIT_FAILURE);
  }
}

#define CHECK(call) check_cuda((call), #call)

inline CUstream open_stream(CUdevice &device) {
  CHECK(cuInit(0));
  CHECK(cuDeviceGet(&device, 0));
  CUcontext context = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&context, device));
  CHECK(cuCtxSetCurrent(context));
  CUstream stream = nullptr;
  CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  return stream;
}

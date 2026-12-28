// Exercises the client-side cuStreamGetGreenCtx cache across normal streams,
// green-context streams, cuStreamCreate under cuCtxFromGreenCtx, default
// stream context switches, and teardown invalidation. Auto-discovered by
// run_custom_tests.sh.
#include <cuda.h>

#include <cstdio>

#if !defined(CUDA_VERSION) || CUDA_VERSION < 12050
int main() {
  std::printf("SKIP: green-context streams require CUDA 12.5 or newer\n");
  return 0;
}
#else

static const char *error_name(CUresult result) {
  const char *name = nullptr;
  cuGetErrorName(result, &name);
  return name == nullptr ? "unknown" : name;
}

static bool check(CUresult result, const char *operation) {
  if (result == CUDA_SUCCESS) {
    return true;
  }
  std::fprintf(stderr, "%s failed: %s (%d)\n", operation, error_name(result),
               static_cast<int>(result));
  return false;
}

static bool expect(CUresult result, CUresult expected, const char *operation) {
  if (result == expected) {
    return true;
  }
  std::fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n", operation,
               error_name(result), static_cast<int>(result),
               error_name(expected), static_cast<int>(expected));
  return false;
}

int main() {
  CUdevice device = 0;
  CUcontext primary = nullptr;
  if (!check(cuInit(0), "cuInit") ||
      !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
      !check(cuDevicePrimaryCtxRetain(&primary, device),
             "cuDevicePrimaryCtxRetain") ||
      !check(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary)")) {
    return 1;
  }

  // Ordinary streams on a regular context report a null green context, both
  // with and without a current context on the calling thread.
  CUstream normal_stream = nullptr;
  CUstream priority_stream = nullptr;
  if (!check(cuStreamCreate(&normal_stream, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate(normal)") ||
      !check(cuStreamCreateWithPriority(&priority_stream,
                                        CU_STREAM_NON_BLOCKING, 0),
             "cuStreamCreateWithPriority(normal)")) {
    return 1;
  }

  if (!expect(cuStreamGetGreenCtx(normal_stream, nullptr),
              CUDA_ERROR_INVALID_VALUE, "cuStreamGetGreenCtx(nullptr out)")) {
    return 1;
  }

  for (int i = 0; i < 4; ++i) {
    CUgreenCtx gc = reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(1));
    if (!check(cuStreamGetGreenCtx(normal_stream, &gc),
               "cuStreamGetGreenCtx(normal)") ||
        gc != nullptr) {
      std::fprintf(stderr, "expected null green ctx for normal stream, got %p\n",
                   static_cast<void *>(gc));
      return 1;
    }
    gc = reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(1));
    if (!check(cuStreamGetGreenCtx(priority_stream, &gc),
               "cuStreamGetGreenCtx(priority)") ||
        gc != nullptr) {
      std::fprintf(stderr,
                   "expected null green ctx for priority stream, got %p\n",
                   static_cast<void *>(gc));
      return 1;
    }
  }

  if (!check(cuCtxSetCurrent(nullptr), "cuCtxSetCurrent(nullptr)")) {
    return 1;
  }
  {
    CUgreenCtx gc = reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(1));
    if (!check(cuStreamGetGreenCtx(normal_stream, &gc),
               "cuStreamGetGreenCtx(normal, no current ctx)") ||
        gc != nullptr) {
      std::fprintf(stderr,
                   "expected null green ctx with no current ctx, got %p\n",
                   static_cast<void *>(gc));
      return 1;
    }
  }
  if (!check(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary restore)")) {
    return 1;
  }

  // Green context streams (created both via cuGreenCtxStreamCreate and via
  // cuStreamCreate under cuCtxFromGreenCtx) must return their green context,
  // and the default stream must follow the current context without stale cache.
  CUdevResource sm_resource = {};
  CUresult res =
      cuDeviceGetDevResource(device, &sm_resource, CU_DEV_RESOURCE_TYPE_SM);
  if (res == CUDA_ERROR_NOT_SUPPORTED) {
    std::printf("SKIP: device does not support green contexts\n");
    cuStreamDestroy(priority_stream);
    cuStreamDestroy(normal_stream);
    cuDevicePrimaryCtxRelease(device);
    return 0;
  }
  if (!check(res, "cuDeviceGetDevResource")) {
    return 1;
  }

  CUdevResource split_resource = {};
  unsigned int nb_groups = 1;
  if (!check(cuDevSmResourceSplitByCount(&split_resource, &nb_groups,
                                         &sm_resource, nullptr, 0, 2),
             "cuDevSmResourceSplitByCount") ||
      nb_groups < 1) {
    std::fprintf(stderr, "cuDevSmResourceSplitByCount produced %u groups\n",
                 nb_groups);
    return 1;
  }

  CUdevResourceDesc desc = nullptr;
  CUgreenCtx green_ctx = nullptr;
  if (!check(cuDevResourceGenerateDesc(&desc, &split_resource, 1),
             "cuDevResourceGenerateDesc") ||
      !check(cuGreenCtxCreate(&green_ctx, desc, device,
                              CU_GREEN_CTX_DEFAULT_STREAM),
             "cuGreenCtxCreate")) {
    return 1;
  }

  CUstream green_stream = nullptr;
  if (!check(cuGreenCtxStreamCreate(&green_stream, green_ctx,
                                    CU_STREAM_NON_BLOCKING, 0),
             "cuGreenCtxStreamCreate")) {
    return 1;
  }
  for (int i = 0; i < 4; ++i) {
    CUgreenCtx queried = nullptr;
    if (!check(cuStreamGetGreenCtx(green_stream, &queried),
               "cuStreamGetGreenCtx(green_stream)") ||
        queried != green_ctx) {
      std::fprintf(stderr,
                   "green_stream green ctx mismatch: got %p, expected %p\n",
                   static_cast<void *>(queried),
                   static_cast<void *>(green_ctx));
      return 1;
    }
  }

  CUcontext green_as_ctx = nullptr;
  CUstream created_under_green = nullptr;
  if (!check(cuCtxFromGreenCtx(&green_as_ctx, green_ctx),
             "cuCtxFromGreenCtx") ||
      !check(cuCtxSetCurrent(green_as_ctx), "cuCtxSetCurrent(green_as_ctx)") ||
      !check(cuStreamCreate(&created_under_green, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate(under green ctx)")) {
    return 1;
  }
  for (int i = 0; i < 4; ++i) {
    CUgreenCtx queried = nullptr;
    if (!check(cuStreamGetGreenCtx(created_under_green, &queried),
               "cuStreamGetGreenCtx(created_under_green)") ||
        queried != green_ctx) {
      std::fprintf(stderr,
                   "stream created under green ctx mismatch: got %p, expected "
                   "%p\n",
                   static_cast<void *>(queried),
                   static_cast<void *>(green_ctx));
      return 1;
    }
  }

  // Null stream follows the current context and must not be cached across
  // context switches.
  {
    CUgreenCtx queried = nullptr;
    if (!check(cuStreamGetGreenCtx(nullptr, &queried),
               "cuStreamGetGreenCtx(nullptr under green ctx)") ||
        queried != green_ctx) {
      std::fprintf(stderr,
                   "null stream under green ctx mismatch: got %p, expected %p\n",
                   static_cast<void *>(queried),
                   static_cast<void *>(green_ctx));
      return 1;
    }
  }
  if (!check(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary after green)")) {
    return 1;
  }
  {
    CUgreenCtx queried =
        reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(1));
    if (!check(cuStreamGetGreenCtx(nullptr, &queried),
               "cuStreamGetGreenCtx(nullptr under primary)") ||
        queried != nullptr) {
      std::fprintf(stderr,
                   "null stream under primary ctx mismatch: got %p, expected "
                   "null\n",
                   static_cast<void *>(queried));
      return 1;
    }
  }

  // Teardown and primary context reset must clear cached entries cleanly.
  if (!check(cuStreamDestroy(created_under_green),
             "cuStreamDestroy(created_under_green)") ||
      !check(cuStreamDestroy(green_stream), "cuStreamDestroy(green_stream)") ||
      !check(cuGreenCtxDestroy(green_ctx), "cuGreenCtxDestroy") ||
      !check(cuStreamDestroy(priority_stream),
             "cuStreamDestroy(priority_stream)") ||
      !check(cuStreamDestroy(normal_stream), "cuStreamDestroy(normal_stream)") ||
      !check(cuDevicePrimaryCtxReset(device), "cuDevicePrimaryCtxReset")) {
    return 1;
  }

  CUcontext primary2 = nullptr;
  CUstream after_reset = nullptr;
  if (!check(cuDevicePrimaryCtxRetain(&primary2, device),
             "cuDevicePrimaryCtxRetain(after reset)") ||
      !check(cuCtxSetCurrent(primary2), "cuCtxSetCurrent(primary2)") ||
      !check(cuStreamCreate(&after_reset, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate(after reset)")) {
    return 1;
  }
  CUgreenCtx queried = reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(1));
  if (!check(cuStreamGetGreenCtx(after_reset, &queried),
             "cuStreamGetGreenCtx(after reset)") ||
      queried != nullptr) {
    std::fprintf(stderr,
                 "stream after reset mismatch: got %p, expected null\n",
                 static_cast<void *>(queried));
    return 1;
  }

  if (!check(cuStreamDestroy(after_reset), "cuStreamDestroy(after_reset)") ||
      !check(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease")) {
    return 1;
  }

  std::printf("PASS: cuStreamGetGreenCtx cache preserves values and "
              "invalidation\n");
  return 0;
}
#endif

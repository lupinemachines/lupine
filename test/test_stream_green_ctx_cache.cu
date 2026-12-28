// Exercises the client-side cuStreamGetGreenCtx cache across normal streams,
// green-context streams, default-stream context switches, and teardown
// invalidation (including CUDA_ERROR_STREAM_DETACHED). Auto-discovered by
// run_custom_tests.sh.
#include <cuda.h>

#include <cstdio>

#if !defined(CUDA_VERSION) || CUDA_VERSION < 12040
int main() {
  std::printf("SKIP: green contexts require CUDA 12.4 or newer\n");
  return 0;
}
#else

static const char *error_name(CUresult result) {
  const char *name = nullptr;
  cuGetErrorName(result, &name);
  return name == nullptr ? "unknown" : name;
}

static bool check(CUresult result, const char *op) {
  if (result == CUDA_SUCCESS) {
    return true;
  }
  std::fprintf(stderr, "%s failed: %s (%d)\n", op, error_name(result),
               static_cast<int>(result));
  return false;
}

static bool expect(CUresult result, CUresult expected, const char *op) {
  if (result == expected) {
    return true;
  }
  std::fprintf(stderr, "%s returned %s (%d), expected %s (%d)\n", op,
               error_name(result), static_cast<int>(result),
               error_name(expected), static_cast<int>(expected));
  return false;
}

// CUDA_ERROR_STREAM_DETACHED (917) was added in CUDA 13.0 headers, though
// newer host drivers return it even to clients built against CUDA 12.4.
#if CUDA_VERSION >= 13000
constexpr CUresult kStreamDetached = CUDA_ERROR_STREAM_DETACHED;
#else
constexpr CUresult kStreamDetached = static_cast<CUresult>(917);
#endif

static bool expect_detached(CUresult result, const char *op) {
  if (result == kStreamDetached || result == CUDA_ERROR_CONTEXT_IS_DESTROYED ||
      result == CUDA_ERROR_INVALID_HANDLE) {
    return true;
  }
  std::fprintf(stderr, "%s returned %s (%d), expected stream-detached error\n",
               op, error_name(result), static_cast<int>(result));
  return false;
}

static bool expect_green(CUstream stream, CUgreenCtx expected,
                         const char *label, int repeats = 3) {
  for (int i = 0; i < repeats; ++i) {
    CUgreenCtx queried =
        reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(1));
    if (!check(cuStreamGetGreenCtx(stream, &queried), label)) {
      return false;
    }
    if (queried != expected) {
      std::fprintf(stderr, "%s mismatch: got %p, expected %p\n", label,
                   static_cast<void *>(queried), static_cast<void *>(expected));
      return false;
    }
  }
  return true;
}

int main() {
  CUdevice device = 0;
  CUcontext primary = nullptr;
  CUstream normal_stream = nullptr;
  CUstream priority_stream = nullptr;
  if (!check(cuInit(0), "cuInit") ||
      !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
      !check(cuDevicePrimaryCtxRetain(&primary, device),
             "cuDevicePrimaryCtxRetain") ||
      !check(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary)") ||
      !check(cuStreamCreate(&normal_stream, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate(normal)") ||
      !check(cuStreamCreateWithPriority(&priority_stream,
                                        CU_STREAM_NON_BLOCKING, 0),
             "cuStreamCreateWithPriority(normal)") ||
      !expect(cuStreamGetGreenCtx(normal_stream, nullptr),
              CUDA_ERROR_INVALID_VALUE, "cuStreamGetGreenCtx(nullptr out)") ||
      !expect_green(normal_stream, nullptr, "normal stream") ||
      !expect_green(priority_stream, nullptr, "priority stream") ||
      !check(cuCtxSetCurrent(nullptr), "cuCtxSetCurrent(nullptr)") ||
      !expect_green(normal_stream, nullptr, "normal stream (no ctx)", 1) ||
      !check(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary restore)")) {
    return 1;
  }

  CUdevResource sm = {};
  CUresult res = cuDeviceGetDevResource(device, &sm, CU_DEV_RESOURCE_TYPE_SM);
  if (res == CUDA_ERROR_NOT_SUPPORTED) {
    std::printf("SKIP: device does not support green contexts\n");
    cuStreamDestroy(priority_stream);
    cuStreamDestroy(normal_stream);
    cuDevicePrimaryCtxRelease(device);
    return 0;
  }
  CUdevResource split = {};
  unsigned int nb_groups = 1;
  CUdevResourceDesc desc = nullptr;
  CUgreenCtx green_ctx = nullptr;
  CUcontext green_as_ctx = nullptr;
  CUstream created_under_green = nullptr;
  if (!check(res, "cuDeviceGetDevResource") ||
      !check(
          cuDevSmResourceSplitByCount(&split, &nb_groups, &sm, nullptr, 0, 2),
          "cuDevSmResourceSplitByCount") ||
      nb_groups < 1 ||
      !check(cuDevResourceGenerateDesc(&desc, &split, 1),
             "cuDevResourceGenerateDesc") ||
      !check(cuGreenCtxCreate(&green_ctx, desc, device,
                              CU_GREEN_CTX_DEFAULT_STREAM),
             "cuGreenCtxCreate") ||
      !check(cuCtxFromGreenCtx(&green_as_ctx, green_ctx),
             "cuCtxFromGreenCtx") ||
      !check(cuCtxSetCurrent(green_as_ctx), "cuCtxSetCurrent(green)") ||
      !check(cuStreamCreate(&created_under_green, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate(under green)") ||
      !expect_green(created_under_green, green_ctx, "stream under green") ||
      !expect_green(nullptr, green_ctx, "null stream (green)", 1) ||
      !check(cuCtxSetCurrent(primary),
             "cuCtxSetCurrent(primary after green)") ||
      !expect_green(nullptr, nullptr, "null stream (primary)", 1)) {
    return 1;
  }

#if CUDA_VERSION >= 12050
  CUstream green_stream = nullptr;
  if (!check(cuGreenCtxStreamCreate(&green_stream, green_ctx,
                                    CU_STREAM_NON_BLOCKING, 0),
             "cuGreenCtxStreamCreate") ||
      !expect_green(green_stream, green_ctx, "cuGreenCtxStreamCreate")) {
    return 1;
  }
#endif

  // Keep created_under_green alive across cuGreenCtxDestroy: cache invalidation
  // must expose stream detachment instead of returning stale green_ctx.
  CUgreenCtx detached_out = nullptr;
  if (!check(cuGreenCtxDestroy(green_ctx), "cuGreenCtxDestroy") ||
      !expect_detached(cuStreamGetGreenCtx(created_under_green, &detached_out),
                       "cuStreamGetGreenCtx(after cuGreenCtxDestroy)") ||
      !check(cuStreamDestroy(created_under_green),
             "cuStreamDestroy(created_under_green)")) {
    return 1;
  }
#if CUDA_VERSION >= 12050
  if (!expect_detached(cuStreamGetGreenCtx(green_stream, &detached_out),
                       "cuStreamGetGreenCtx(green_stream after destroy)") ||
      !check(cuStreamDestroy(green_stream), "cuStreamDestroy(green_stream)")) {
    return 1;
  }
#endif

  // Primary context release/reset must clear cached entries and balance
  // retains.
  CUcontext primary2 = nullptr;
  CUstream after_reset = nullptr;
  if (!check(cuStreamDestroy(priority_stream), "cuStreamDestroy(priority)") ||
      !check(cuStreamDestroy(normal_stream), "cuStreamDestroy(normal)") ||
      !check(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease") ||
      !check(cuDevicePrimaryCtxReset(device), "cuDevicePrimaryCtxReset") ||
      !check(cuDevicePrimaryCtxRetain(&primary2, device),
             "cuDevicePrimaryCtxRetain(after reset)") ||
      !check(cuCtxSetCurrent(primary2), "cuCtxSetCurrent(primary2)") ||
      !check(cuStreamCreate(&after_reset, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate(after reset)") ||
      !expect_green(after_reset, nullptr, "stream after reset") ||
      !check(cuStreamDestroy(after_reset), "cuStreamDestroy(after_reset)") ||
      !check(cuDevicePrimaryCtxRelease(device),
             "cuDevicePrimaryCtxRelease(after reset)")) {
    return 1;
  }

  std::printf("PASS: cuStreamGetGreenCtx cache preserves values and "
              "invalidation\n");
  return 0;
}
#endif

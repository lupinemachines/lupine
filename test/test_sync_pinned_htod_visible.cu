#include <cuda.h>

// A synchronous copy from page-locked memory returns once the bytes are on the
// device, so work on a stream that does not wait for the legacy stream sees
// them straight away.
// This file is auto-discovered by test/run_custom_tests.sh.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr size_t kBytes = 64 * 1024 * 1024;
constexpr size_t kTail = 1024 * 1024;
constexpr int kRounds = 16;

const char *error_name(CUresult result) {
  const char *name = nullptr;
  (void)cuGetErrorName(result, &name);
  return name == nullptr ? "unknown" : name;
}

#define CHECK(call)                                                            \
  do {                                                                         \
    CUresult check_result_ = (call);                                           \
    if (check_result_ != CUDA_SUCCESS) {                                       \
      std::fprintf(stderr, "%s failed: %s (%d)\n", #call,                      \
                   error_name(check_result_), (int)check_result_);             \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int check_visible(const char *label, void *pinned, CUdeviceptr target,
                  CUdeviceptr tail, CUstream independent) {
  std::vector<unsigned char> back(kTail);
  for (int round = 0; round < kRounds; ++round) {
    unsigned char seed = static_cast<unsigned char>(round + 1);
    std::memset(pinned, seed, kBytes);
    CHECK(cuMemcpyHtoD(target, pinned, kBytes));
    // Not ordered after the copy: only the copy having finished makes it see
    // the new bytes.
    CHECK(cuMemcpyDtoDAsync(tail, target + kBytes - kTail, kTail, independent));
    CHECK(cuStreamSynchronize(independent));
    CHECK(cuMemcpyDtoH(back.data(), tail, kTail));
    for (size_t i = 0; i < kTail; ++i) {
      if (back[i] != seed) {
        std::fprintf(stderr,
                     "%s round %d: byte %zu is 0x%02x, expected 0x%02x\n",
                     label, round, kBytes - kTail + i, back[i], seed);
        return 1;
      }
    }
  }
  std::printf("%s: ok\n", label);
  return 0;
}

} // namespace

int main() {
  CHECK(cuInit(0));
  CUdevice device = 0;
  CHECK(cuDeviceGet(&device, 0));
  CUcontext context = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&context, device));
  CHECK(cuCtxSetCurrent(context));
  CUstream independent = nullptr;
  CHECK(cuStreamCreate(&independent, CU_STREAM_NON_BLOCKING));

  CUdeviceptr target = 0;
  CUdeviceptr tail = 0;
  CHECK(cuMemAlloc(&target, kBytes));
  CHECK(cuMemAlloc(&tail, kTail));

  void *allocated = nullptr;
  CHECK(cuMemAllocHost(&allocated, kBytes));
  if (check_visible("cuMemAllocHost", allocated, target, tail, independent)) {
    return 1;
  }
  CHECK(cuMemFreeHost(allocated));

  void *registered = std::aligned_alloc(4096, kBytes);
  if (registered == nullptr) {
    return 1;
  }
  CHECK(cuMemHostRegister(registered, kBytes, 0));
  if (check_visible("cuMemHostRegister", registered, target, tail,
                    independent)) {
    return 1;
  }
  CHECK(cuMemHostUnregister(registered));
  std::free(registered);

  CHECK(cuMemFree(tail));
  CHECK(cuMemFree(target));
  CHECK(cuStreamDestroy(independent));
  CHECK(cuDevicePrimaryCtxRelease(device));
  return 0;
}

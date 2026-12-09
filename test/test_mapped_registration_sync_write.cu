// A host write to mapped registered memory survives a synchronize that follows
// it with no launch in between, and device code then sees it.
// This file is auto-discovered by test/run_custom_tests.sh.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

__global__ void add(unsigned int *value, unsigned int addend) {
  *value += addend;
}

void check(cudaError_t result, const char *operation) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s: %s\n", operation, cudaGetErrorString(result));
  std::exit(EXIT_FAILURE);
}

bool round_trip(unsigned int *host, size_t bytes, cudaStream_t stream) {
  unsigned int *device = nullptr;
  check(cudaHostRegister(host, bytes, cudaHostRegisterMapped),
        "cudaHostRegister");
  check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device), host, 0),
        "cudaHostGetDevicePointer");
  bool ok = true;
  for (unsigned int round = 1; round <= 3 && ok; ++round) {
    add<<<1, 1, 0, stream>>>(device, 0);
    check(cudaGetLastError(), "add launch");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    host[0] = 30 * round;
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    unsigned int after_sync = host[0];
    add<<<1, 1, 0, stream>>>(device, 40);
    check(cudaGetLastError(), "add launch");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    if (after_sync != 30 * round || host[0] != 30 * round + 40) {
      std::fprintf(stderr,
                   "FAIL: %zu-byte registration round %u: after sync %u "
                   "(%u), after kernel %u (%u)\n",
                   bytes, round, after_sync, 30 * round, host[0],
                   30 * round + 40);
      ok = false;
    }
  }
  check(cudaHostUnregister(host), "cudaHostUnregister");
  return ok;
}

} // namespace

int main() {
  check(cudaSetDeviceFlags(cudaDeviceMapHost), "cudaSetDeviceFlags");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  auto *unaligned = static_cast<unsigned int *>(std::malloc(256));
  auto *aligned = static_cast<unsigned int *>(std::aligned_alloc(4096, 4096));
  bool ok =
      round_trip(unaligned, 256, stream) && round_trip(aligned, 4096, stream);
  std::free(unaligned);
  std::free(aligned);
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  if (!ok) {
    return EXIT_FAILURE;
  }
  std::printf("PASS: host writes to registered memory survive a synchronize\n");
  return EXIT_SUCCESS;
}

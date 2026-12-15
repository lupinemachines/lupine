// A host write to mapped registered memory survives a synchronize that follows
// it with no launch in between, and device code then sees it.
// This file is auto-discovered by test/run_custom_tests.sh.
#include "shared_copy_test.h"

namespace {

__global__ void add(unsigned int *value, unsigned int addend) {
  *value += addend;
}

bool round_trip(unsigned int *host, size_t bytes, cudaStream_t stream) {
  unsigned int *device = nullptr;
  CHECK(cudaHostRegister(host, bytes, cudaHostRegisterMapped));
  CHECK(cudaHostGetDevicePointer(&device, host, 0));
  bool ok = true;
  for (unsigned int round = 1; round <= 3 && ok; ++round) {
    add<<<1, 1, 0, stream>>>(device, 0);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    host[0] = 30 * round;
    CHECK(cudaDeviceSynchronize());
    unsigned int after_sync = host[0];
    add<<<1, 1, 0, stream>>>(device, 40);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    if (after_sync != 30 * round || host[0] != 30 * round + 40) {
      std::fprintf(stderr,
                   "FAIL: %zu-byte registration round %u: after sync %u "
                   "(%u), after kernel %u (%u)\n",
                   bytes, round, after_sync, 30 * round, host[0],
                   30 * round + 40);
      ok = false;
    }
  }
  CHECK(cudaHostUnregister(host));
  return ok;
}

// The host puts back a value the kernel replaced, and the next kernel must see
// the host's value, not the one the device last wrote.
bool write_back(unsigned int *host, size_t bytes, cudaStream_t stream) {
  unsigned int *device = nullptr;
  CHECK(cudaHostRegister(host, bytes, cudaHostRegisterMapped));
  CHECK(cudaHostGetDevicePointer(&device, host, 0));
  host[0] = 0;
  add<<<1, 1, 0, stream>>>(device, 0);
  CHECK(cudaStreamSynchronize(stream));
  add<<<1, 1, 0, stream>>>(device, 7);
  CHECK(cudaStreamSynchronize(stream));
  unsigned int written = host[0];
  host[0] = 0;
  add<<<1, 1, 0, stream>>>(device, 5);
  CHECK(cudaStreamSynchronize(stream));
  bool ok = written == 7 && host[0] == 5;
  if (!ok) {
    std::fprintf(stderr,
                 "FAIL: %zu-byte registration write-back: device wrote %u "
                 "(7), after the host reset it %u (5)\n",
                 bytes, written, host[0]);
  }
  CHECK(cudaHostUnregister(host));
  return ok;
}

} // namespace

int main() {
  CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreate(&stream));
  auto *unaligned = static_cast<unsigned int *>(std::malloc(256));
  auto *aligned = static_cast<unsigned int *>(std::aligned_alloc(4096, 4096));
  bool ok =
      round_trip(unaligned, 256, stream) && round_trip(aligned, 4096, stream) &&
      write_back(unaligned, 256, stream) && write_back(aligned, 4096, stream);
  std::free(unaligned);
  std::free(aligned);
  CHECK(cudaStreamDestroy(stream));
  if (!ok) {
    return EXIT_FAILURE;
  }
  std::printf("PASS: host writes to registered memory survive a synchronize\n");
  return EXIT_SUCCESS;
}

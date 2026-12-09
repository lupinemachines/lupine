// Page-locked buffers used as CUDA allows, which a client on the server's host
// shares with the server: a synchronous copy's source reused at once, results
// read once a copy, stream or event is done, device code through the mapping.
// This file is auto-discovered by test/run_custom_tests.sh.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

__global__ void add_one(unsigned char *bytes, size_t count) {
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    bytes[i] = static_cast<unsigned char>(bytes[i] + 1);
  }
}

void check(cudaError_t result, const char *operation) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s: %s\n", operation, cudaGetErrorString(result));
  std::exit(EXIT_FAILURE);
}

void fill(unsigned char *buffer, size_t bytes, unsigned int seed) {
  unsigned int x = seed | 1u;
  for (size_t i = 0; i < bytes; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buffer[i] = static_cast<unsigned char>(x);
  }
}

void expect(const unsigned char *actual, const unsigned char *expected,
            size_t bytes, const char *what) {
  if (std::memcmp(actual, expected, bytes) == 0) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s: mismatch over %zu bytes\n", what, bytes);
  std::exit(EXIT_FAILURE);
}

void reuse_after_sync_htod(size_t bytes, unsigned int seed) {
  constexpr int kRounds = 6;
  unsigned char *host = nullptr;
  check(cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                      cudaHostAllocDefault),
        "cudaHostAlloc");
  std::vector<unsigned char *> device(kRounds, nullptr);
  std::vector<std::vector<unsigned char>> expected(
      kRounds, std::vector<unsigned char>(bytes));
  for (int r = 0; r < kRounds; ++r) {
    check(cudaMalloc(reinterpret_cast<void **>(&device[r]), bytes),
          "cudaMalloc");
    fill(expected[r].data(), bytes, seed + r);
    std::memcpy(host, expected[r].data(), bytes);
    check(cudaMemcpy(device[r], host, bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy host to device");
    std::memset(host, 0xa5, bytes);
  }
  std::vector<unsigned char> back(bytes);
  for (int r = 0; r < kRounds; ++r) {
    check(cudaMemcpy(back.data(), device[r], bytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy device to host");
    expect(back.data(), expected[r].data(), bytes,
           "source overwritten after a synchronous copy");
    check(cudaFree(device[r]), "cudaFree");
  }
  check(cudaFreeHost(host), "cudaFreeHost");
}

void read_after_dtoh(size_t bytes, unsigned int seed, cudaStream_t stream) {
  unsigned char *host = nullptr;
  unsigned char *device = nullptr;
  cudaEvent_t done = nullptr;
  check(cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                      cudaHostAllocDefault),
        "cudaHostAlloc");
  check(cudaMalloc(reinterpret_cast<void **>(&device), bytes), "cudaMalloc");
  check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming),
        "cudaEventCreate");
  std::vector<unsigned char> pattern(bytes);
  for (int way = 0; way < 3; ++way) {
    fill(pattern.data(), bytes, seed + way);
    check(cudaMemcpy(device, pattern.data(), bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy host to device");
    // A copy from pageable memory may return before it lands, and a
    // non-blocking stream does not wait for it.
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::memset(host, 0, bytes);
    if (way == 0) {
      check(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost),
            "cudaMemcpy device to host");
    } else {
      check(
          cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream),
          "cudaMemcpyAsync device to host");
      if (way == 1) {
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
      } else {
        check(cudaEventRecord(done, stream), "cudaEventRecord");
        check(cudaEventSynchronize(done), "cudaEventSynchronize");
      }
    }
    expect(host, pattern.data(), bytes,
           way == 0   ? "read after a synchronous copy"
           : way == 1 ? "read after a stream synchronize"
                      : "read after an event synchronize");
  }
  check(cudaEventDestroy(done), "cudaEventDestroy");
  check(cudaFree(device), "cudaFree");
  check(cudaFreeHost(host), "cudaFreeHost");
}

void device_access(size_t bytes, unsigned int seed, cudaStream_t stream) {
  unsigned char *host = nullptr;
  unsigned char *mapped = nullptr;
  unsigned char *device = nullptr;
  check(cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                      cudaHostAllocMapped),
        "cudaHostAlloc");
  check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&mapped), host, 0),
        "cudaHostGetDevicePointer");
  check(cudaMalloc(reinterpret_cast<void **>(&device), bytes), "cudaMalloc");
  std::vector<unsigned char> pattern(bytes);
  std::vector<unsigned char> back(bytes);
  for (int round = 0; round < 3; ++round) {
    fill(pattern.data(), bytes, seed + round);
    std::memcpy(host, pattern.data(), bytes);
    add_one<<<256, 256, 0, stream>>>(mapped, bytes);
    check(cudaGetLastError(), "add_one launch");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    for (size_t i = 0; i < bytes; ++i) {
      pattern[i] = static_cast<unsigned char>(pattern[i] + 1);
    }
    expect(host, pattern.data(), bytes, "device writes through the mapping");
    // A CPU write right after the kernel's, then a copy out of the buffer.
    host[bytes / 2] = static_cast<unsigned char>(round + 7);
    pattern[bytes / 2] = static_cast<unsigned char>(round + 7);
    check(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice),
          "cudaMemcpy host to device");
    check(cudaMemcpy(back.data(), device, bytes, cudaMemcpyDeviceToHost),
          "cudaMemcpy device to host");
    expect(back.data(), pattern.data(), bytes, "copy after a host write");
  }
  check(cudaFree(device), "cudaFree");
  check(cudaFreeHost(host), "cudaFreeHost");
}

} // namespace

int main() {
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "cudaStreamCreate");
  const size_t sizes[] = {4096 + 3, (1u << 20) - 5, (64u << 20) + 4097};
  unsigned int seed = 1;
  for (size_t bytes : sizes) {
    reuse_after_sync_htod(bytes, seed);
    seed += 8;
    read_after_dtoh(bytes, seed, stream);
    seed += 8;
    device_access(bytes, seed, stream);
    seed += 8;
  }
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  std::printf(
      "PASS: page-locked buffers are read and written when CUDA says\n");
  return 0;
}

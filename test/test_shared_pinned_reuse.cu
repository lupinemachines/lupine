// Page-locked buffers used as CUDA allows, which a client on the server's host
// shares with the server: a synchronous copy's source reused at once, results
// read once a copy, stream or event is done, device code through the mapping.
// This file is auto-discovered by test/run_custom_tests.sh.
#include "shared_copy_test.h"

namespace {

__global__ void add_one(unsigned char *bytes, size_t count) {
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    bytes[i] = static_cast<unsigned char>(bytes[i] + 1);
  }
}

void reuse_after_sync_htod(size_t bytes, unsigned int seed) {
  constexpr int kRounds = 6;
  unsigned char *host = nullptr;
  CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocDefault));
  std::vector<unsigned char *> device(kRounds, nullptr);
  std::vector<std::vector<unsigned char>> expected(
      kRounds, std::vector<unsigned char>(bytes));
  for (int r = 0; r < kRounds; ++r) {
    CHECK(cudaMalloc(&device[r], bytes));
    fill(expected[r].data(), bytes, seed + r);
    std::memcpy(host, expected[r].data(), bytes);
    CHECK(cudaMemcpy(device[r], host, bytes, cudaMemcpyHostToDevice));
    std::memset(host, 0xa5, bytes);
  }
  std::vector<unsigned char> back(bytes);
  for (int r = 0; r < kRounds; ++r) {
    CHECK(cudaMemcpy(back.data(), device[r], bytes, cudaMemcpyDeviceToHost));
    expect(back.data(), expected[r].data(), bytes,
           "source overwritten after a synchronous copy");
    CHECK(cudaFree(device[r]));
  }
  CHECK(cudaFreeHost(host));
}

void read_after_dtoh(size_t bytes, unsigned int seed, cudaStream_t stream) {
  unsigned char *host = nullptr;
  unsigned char *device = nullptr;
  cudaEvent_t done = nullptr;
  CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocDefault));
  CHECK(cudaMalloc(&device, bytes));
  CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  std::vector<unsigned char> pattern(bytes);
  for (int way = 0; way < 3; ++way) {
    fill(pattern.data(), bytes, seed + way);
    CHECK(cudaMemcpy(device, pattern.data(), bytes, cudaMemcpyHostToDevice));
    // A copy from pageable memory may return before it lands, and a
    // non-blocking stream does not wait for it.
    CHECK(cudaDeviceSynchronize());
    std::memset(host, 0, bytes);
    if (way == 0) {
      CHECK(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
    } else {
      CHECK(
          cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
      if (way == 1) {
        CHECK(cudaStreamSynchronize(stream));
      } else {
        CHECK(cudaEventRecord(done, stream));
        CHECK(cudaEventSynchronize(done));
      }
    }
    expect(host, pattern.data(), bytes,
           way == 0   ? "read after a synchronous copy"
           : way == 1 ? "read after a stream synchronize"
                      : "read after an event synchronize");
  }
  CHECK(cudaEventDestroy(done));
  CHECK(cudaFree(device));
  CHECK(cudaFreeHost(host));
}

void device_access(size_t bytes, unsigned int seed, cudaStream_t stream) {
  unsigned char *host = nullptr;
  unsigned char *mapped = nullptr;
  unsigned char *device = nullptr;
  CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
  CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
  CHECK(cudaMalloc(&device, bytes));
  std::vector<unsigned char> pattern(bytes);
  std::vector<unsigned char> back(bytes);
  for (int round = 0; round < 3; ++round) {
    fill(pattern.data(), bytes, seed + round);
    std::memcpy(host, pattern.data(), bytes);
    add_one<<<256, 256, 0, stream>>>(mapped, bytes);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < bytes; ++i) {
      pattern[i] = static_cast<unsigned char>(pattern[i] + 1);
    }
    expect(host, pattern.data(), bytes, "device writes through the mapping");
    // A CPU write right after the kernel's, then a copy out of the buffer.
    host[bytes / 2] = static_cast<unsigned char>(round + 7);
    pattern[bytes / 2] = static_cast<unsigned char>(round + 7);
    CHECK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(back.data(), device, bytes, cudaMemcpyDeviceToHost));
    expect(back.data(), pattern.data(), bytes, "copy after a host write");
  }
  CHECK(cudaFree(device));
  CHECK(cudaFreeHost(host));
}

} // namespace

int main() {
  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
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
  CHECK(cudaStreamDestroy(stream));
  std::printf(
      "PASS: page-locked buffers are read and written when CUDA says\n");
  return 0;
}

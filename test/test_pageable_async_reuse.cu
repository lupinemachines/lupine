// Pageable copies reused as CUDA allows: an async copy's source overwritten as
// soon as the call returns, on several streams, one destroyed before its copy
// is known done, and reads while other streams still have copies queued.
// This file is auto-discovered by test/run_custom_tests.sh.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

__global__ void spin(long long cycles) {
  long long start = clock64();
  while (clock64() - start < cycles) {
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
            size_t bytes, const char *what, int index) {
  if (std::memcmp(actual, expected, bytes) == 0) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s (copy %d): mismatch over %zu bytes\n", what,
               index, bytes);
  std::exit(EXIT_FAILURE);
}

} // namespace

int main() {
  constexpr int kCopies = 192;
  constexpr size_t kSlot = (1u << 20) + 4096;
  const size_t sizes[] = {1, 4095, (64u << 10) + 7, 1u << 20, 300000};
  cudaStream_t streams[3] = {};
  check(cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking),
        "cudaStreamCreate");
  check(cudaStreamCreate(&streams[1]), "cudaStreamCreate");
  unsigned char *device = nullptr;
  check(cudaMalloc(reinterpret_cast<void **>(&device), kSlot * kCopies),
        "cudaMalloc");

  // The copies add up to more than any staging, so staging is reused while a
  // slow kernel holds back one stream and some destroyed ones.
  std::vector<std::vector<unsigned char>> expected(kCopies);
  for (int i = 0; i < kCopies; ++i) {
    expected[i].resize(sizes[i % 5]);
    fill(expected[i].data(), expected[i].size(), 7u * i + 3);
  }
  std::vector<unsigned char> source(kSlot);
  cudaEvent_t spun = nullptr;
  check(cudaEventCreateWithFlags(&spun, cudaEventDisableTiming),
        "cudaEventCreate");
  spin<<<1, 1, 0, streams[0]>>>(200000000);
  check(cudaGetLastError(), "spin launch");
  check(cudaEventRecord(spun, streams[0]), "cudaEventRecord");
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    std::memcpy(source.data(), expected[i].data(), bytes);
    cudaStream_t stream = streams[i % 3];
    if (i % 3 == 2) {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreate");
      // A new stream may reuse a destroyed one's handle without its wait.
      if (i % 6 == 2) {
        check(cudaStreamWaitEvent(stream, spun, 0), "cudaStreamWaitEvent");
      }
    }
    check(cudaMemcpyAsync(device + kSlot * i, source.data(), bytes,
                          cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync host to device");
    if (i % 3 == 2) {
      check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    }
    std::memset(source.data(), 0x5a, bytes);
  }

  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  std::vector<unsigned char> back(kSlot);
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    std::memset(back.data(), 0, bytes);
    cudaStream_t stream = streams[i % 2];
    if (i % 2 == 0) {
      check(cudaMemcpyAsync(back.data(), device + kSlot * i, bytes,
                            cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync device to host");
      check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    } else {
      check(cudaMemcpy(back.data(), device + kSlot * i, bytes,
                       cudaMemcpyDeviceToHost),
            "cudaMemcpy device to host");
    }
    expect(back.data(), expected[i].data(), bytes,
           "async copy whose source was reused at once", i);
  }

  // Copies out while host-to-device copies on another stream are still queued.
  for (int i = 0; i < kCopies; ++i) {
    fill(expected[i].data(), expected[i].size(), 11u * i + 5);
  }
  spin<<<1, 1, 0, streams[1]>>>(200000000);
  check(cudaGetLastError(), "spin launch");
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    std::memcpy(source.data(), expected[i].data(), bytes);
    check(cudaMemcpyAsync(device + kSlot * i, source.data(), bytes,
                          cudaMemcpyHostToDevice, streams[1]),
          "cudaMemcpyAsync host to device");
    std::memset(source.data(), 0xc3, bytes);
    if (i % 8 == 7) {
      std::vector<unsigned char> early(4096);
      check(cudaMemcpyAsync(early.data(), device, early.size(),
                            cudaMemcpyDeviceToHost, streams[0]),
            "cudaMemcpyAsync device to host");
      check(cudaStreamSynchronize(streams[0]), "cudaStreamSynchronize");
    }
  }
  check(cudaStreamSynchronize(streams[1]), "cudaStreamSynchronize");
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    check(cudaMemcpy(back.data(), device + kSlot * i, bytes,
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy device to host");
    expect(back.data(), expected[i].data(), bytes,
           "async copy queued behind other reads", i);
  }

  check(cudaEventDestroy(spun), "cudaEventDestroy");
  check(cudaFree(device), "cudaFree");
  check(cudaStreamDestroy(streams[0]), "cudaStreamDestroy");
  check(cudaStreamDestroy(streams[1]), "cudaStreamDestroy");
  std::printf("PASS: pageable async copies keep their sources' bytes\n");
  return 0;
}

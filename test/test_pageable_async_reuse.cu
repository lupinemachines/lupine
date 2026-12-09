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

  // Copies of several staging pieces, some read back behind a slow kernel.
  constexpr int kLarge = 9;
  constexpr size_t kLargeSlot = 8u << 20;
  const size_t large_sizes[] = {(3u << 20) + 5, 8u << 20, (2u << 20) - 3};
  unsigned char *large = nullptr;
  check(cudaMalloc(reinterpret_cast<void **>(&large), kLargeSlot * kLarge),
        "cudaMalloc");
  std::vector<std::vector<unsigned char>> large_expected(kLarge);
  std::vector<unsigned char> large_source(kLargeSlot), large_back(kLargeSlot);
  for (int i = 0; i < kLarge; ++i) {
    large_expected[i].resize(large_sizes[i % 3]);
    fill(large_expected[i].data(), large_expected[i].size(), 13u * i + 1);
  }
  spin<<<1, 1, 0, streams[1]>>>(50000000);
  check(cudaGetLastError(), "spin launch");
  for (int i = 0; i < kLarge; ++i) {
    size_t bytes = large_expected[i].size();
    std::memcpy(large_source.data(), large_expected[i].data(), bytes);
    check(cudaMemcpyAsync(large + kLargeSlot * i, large_source.data(), bytes,
                          cudaMemcpyHostToDevice, streams[1]),
          "cudaMemcpyAsync host to device");
    std::memset(large_source.data(), 0x77, bytes);
  }
  for (int i = 0; i < kLarge; ++i) {
    size_t bytes = large_expected[i].size();
    std::memset(large_back.data(), 0, bytes);
    if (i % 3 == 0) {
      spin<<<1, 1, 0, streams[1]>>>(20000000);
      check(cudaGetLastError(), "spin launch");
    }
    if (i % 2 == 0) {
      check(cudaMemcpyAsync(large_back.data(), large + kLargeSlot * i, bytes,
                            cudaMemcpyDeviceToHost, streams[1]),
            "cudaMemcpyAsync device to host");
      check(cudaStreamSynchronize(streams[1]), "cudaStreamSynchronize");
    } else {
      check(cudaMemcpy(large_back.data(), large + kLargeSlot * i, bytes,
                       cudaMemcpyDeviceToHost),
            "cudaMemcpy device to host");
    }
    expect(large_back.data(), large_expected[i].data(), bytes,
           "copy of several staging pieces", i);
  }
  check(cudaFree(large), "cudaFree");

  check(cudaEventDestroy(spun), "cudaEventDestroy");
  check(cudaFree(device), "cudaFree");
  check(cudaStreamDestroy(streams[0]), "cudaStreamDestroy");
  check(cudaStreamDestroy(streams[1]), "cudaStreamDestroy");
  std::printf("PASS: pageable async copies keep their sources' bytes\n");
  return 0;
}

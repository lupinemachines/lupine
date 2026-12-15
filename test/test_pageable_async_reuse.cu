// Pageable copies reused as CUDA allows: an async copy's source overwritten as
// soon as the call returns, on several streams, one destroyed before its copy
// is known done, and reads while other streams still have copies queued.
// This file is auto-discovered by test/run_custom_tests.sh.
#include "shared_copy_test.h"

namespace {

__global__ void spin(long long cycles) {
  long long start = clock64();
  while (clock64() - start < cycles) {
  }
}

} // namespace

int main() {
  constexpr int kCopies = 192;
  constexpr size_t kSlot = (1u << 20) + 4096;
  const size_t sizes[] = {1, 4095, (64u << 10) + 7, 1u << 20, 300000};
  cudaStream_t streams[3] = {};
  CHECK(cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking));
  CHECK(cudaStreamCreate(&streams[1]));
  unsigned char *device = nullptr;
  CHECK(cudaMalloc(&device, kSlot * kCopies));

  // The copies add up to more than any staging, so staging is reused while a
  // slow kernel holds back one stream and some destroyed ones.
  std::vector<std::vector<unsigned char>> expected(kCopies);
  for (int i = 0; i < kCopies; ++i) {
    expected[i].resize(sizes[i % 5]);
    fill(expected[i].data(), expected[i].size(), 7u * i + 3);
  }
  std::vector<unsigned char> source(kSlot);
  cudaEvent_t spun = nullptr;
  CHECK(cudaEventCreateWithFlags(&spun, cudaEventDisableTiming));
  spin<<<1, 1, 0, streams[0]>>>(200000000);
  CHECK(cudaGetLastError());
  CHECK(cudaEventRecord(spun, streams[0]));
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    std::memcpy(source.data(), expected[i].data(), bytes);
    cudaStream_t stream = streams[i % 3];
    if (i % 3 == 2) {
      CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      // A new stream may reuse a destroyed one's handle without its wait.
      if (i % 6 == 2) {
        CHECK(cudaStreamWaitEvent(stream, spun, 0));
      }
    }
    CHECK(cudaMemcpyAsync(device + kSlot * i, source.data(), bytes,
                          cudaMemcpyHostToDevice, stream));
    if (i % 3 == 2) {
      CHECK(cudaStreamDestroy(stream));
    }
    std::memset(source.data(), 0x5a, bytes);
  }

  CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> back(kSlot);
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    std::memset(back.data(), 0, bytes);
    cudaStream_t stream = streams[i % 2];
    if (i % 2 == 0) {
      CHECK(cudaMemcpyAsync(back.data(), device + kSlot * i, bytes,
                            cudaMemcpyDeviceToHost, stream));
      CHECK(cudaStreamSynchronize(stream));
    } else {
      CHECK(cudaMemcpy(back.data(), device + kSlot * i, bytes,
                       cudaMemcpyDeviceToHost));
    }
    expect(back.data(), expected[i].data(), bytes,
           "async copy whose source was reused at once", i);
  }

  // Copies out while host-to-device copies on another stream are still queued.
  for (int i = 0; i < kCopies; ++i) {
    fill(expected[i].data(), expected[i].size(), 11u * i + 5);
  }
  spin<<<1, 1, 0, streams[1]>>>(200000000);
  CHECK(cudaGetLastError());
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    std::memcpy(source.data(), expected[i].data(), bytes);
    CHECK(cudaMemcpyAsync(device + kSlot * i, source.data(), bytes,
                          cudaMemcpyHostToDevice, streams[1]));
    std::memset(source.data(), 0xc3, bytes);
    if (i % 8 == 7) {
      std::vector<unsigned char> early(4096);
      CHECK(cudaMemcpyAsync(early.data(), device, early.size(),
                            cudaMemcpyDeviceToHost, streams[0]));
      CHECK(cudaStreamSynchronize(streams[0]));
    }
  }
  CHECK(cudaStreamSynchronize(streams[1]));
  for (int i = 0; i < kCopies; ++i) {
    size_t bytes = expected[i].size();
    CHECK(cudaMemcpy(back.data(), device + kSlot * i, bytes,
                     cudaMemcpyDeviceToHost));
    expect(back.data(), expected[i].data(), bytes,
           "async copy queued behind other reads", i);
  }

  // Copies of several staging pieces, some read back behind a slow kernel.
  constexpr int kLarge = 9;
  constexpr size_t kLargeSlot = 8u << 20;
  const size_t large_sizes[] = {(3u << 20) + 5, 8u << 20, (2u << 20) - 3};
  unsigned char *large = nullptr;
  CHECK(cudaMalloc(&large, kLargeSlot * kLarge));
  std::vector<std::vector<unsigned char>> large_expected(kLarge);
  std::vector<unsigned char> large_source(kLargeSlot), large_back(kLargeSlot);
  for (int i = 0; i < kLarge; ++i) {
    large_expected[i].resize(large_sizes[i % 3]);
    fill(large_expected[i].data(), large_expected[i].size(), 13u * i + 1);
  }
  spin<<<1, 1, 0, streams[1]>>>(50000000);
  CHECK(cudaGetLastError());
  for (int i = 0; i < kLarge; ++i) {
    size_t bytes = large_expected[i].size();
    std::memcpy(large_source.data(), large_expected[i].data(), bytes);
    CHECK(cudaMemcpyAsync(large + kLargeSlot * i, large_source.data(), bytes,
                          cudaMemcpyHostToDevice, streams[1]));
    std::memset(large_source.data(), 0x77, bytes);
  }
  for (int i = 0; i < kLarge; ++i) {
    size_t bytes = large_expected[i].size();
    std::memset(large_back.data(), 0, bytes);
    if (i % 3 == 0) {
      spin<<<1, 1, 0, streams[1]>>>(20000000);
      CHECK(cudaGetLastError());
    }
    if (i % 2 == 0) {
      CHECK(cudaMemcpyAsync(large_back.data(), large + kLargeSlot * i, bytes,
                            cudaMemcpyDeviceToHost, streams[1]));
      CHECK(cudaStreamSynchronize(streams[1]));
    } else {
      CHECK(cudaMemcpy(large_back.data(), large + kLargeSlot * i, bytes,
                       cudaMemcpyDeviceToHost));
    }
    expect(large_back.data(), large_expected[i].data(), bytes,
           "copy of several staging pieces", i);
  }
  CHECK(cudaFree(large));

  CHECK(cudaEventDestroy(spun));
  CHECK(cudaFree(device));
  CHECK(cudaStreamDestroy(streams[0]));
  CHECK(cudaStreamDestroy(streams[1]));
  std::printf("PASS: pageable async copies keep their sources' bytes\n");
  return 0;
}

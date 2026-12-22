// LUPINE_TEST_CONNECTIONS 2
// Copies between GPUs on two servers, which pass through memory both servers
// map when they share a host, and pinned buffers used from the other server.
#include <cuda.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(call)                                                            \
  do {                                                                         \
    CUresult status = (call);                                                  \
    if (status != CUDA_SUCCESS) {                                              \
      std::fprintf(stderr, "FAIL: line %d: %s: %d\n", __LINE__, #call,         \
                   static_cast<int>(status));                                  \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

static constexpr size_t kBytes = size_t{48} << 20;

struct gpu {
  CUcontext context = nullptr;
  CUdeviceptr data = 0;
  CUstream stream = nullptr;
};

static void fill(std::vector<unsigned char> &bytes, uint32_t seed) {
  uint32_t x = seed * 2654435761u + 1;
  for (auto &byte : bytes) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    byte = static_cast<unsigned char>(x);
  }
}

static void expect(const void *actual, const void *expected, size_t bytes,
                   const char *what) {
  if (std::memcmp(actual, expected, bytes) != 0) {
    std::fprintf(stderr, "FAIL: %s: mismatch over %zu bytes\n", what, bytes);
    std::exit(1);
  }
}

static void open_gpu(gpu &g, int ordinal) {
  CUdevice device = 0;
  CHECK(cuDeviceGet(&device, ordinal));
  CHECK(cuDevicePrimaryCtxRetain(&g.context, device));
  CHECK(cuCtxSetCurrent(g.context));
  CHECK(cuMemAlloc(&g.data, kBytes));
  CHECK(cuStreamCreate(&g.stream, CU_STREAM_NON_BLOCKING));
}

static void upload(const gpu &g, const std::vector<unsigned char> &bytes) {
  CHECK(cuCtxSetCurrent(g.context));
  CHECK(cuMemcpyHtoD(g.data, bytes.data(), bytes.size()));
  CHECK(cuCtxSynchronize());
}

static void expect_on(const gpu &g, size_t offset, const unsigned char *bytes,
                      size_t count, const char *what) {
  std::vector<unsigned char> actual(count);
  CHECK(cuCtxSetCurrent(g.context));
  CHECK(cuMemcpyDtoH(actual.data(), g.data + offset, count));
  expect(actual.data(), bytes, count, what);
}

static void test_sizes(gpu (&gpus)[2]) {
  std::vector<unsigned char> bytes(kBytes);
  uint32_t seed = 1;
  // Below one piece, across the slots' reuse, and off every boundary.
  for (size_t size : {size_t{1}, size_t{4096}, (size_t{256} << 10) + 1,
                      (size_t{3} << 20) + 5, size_t{16} << 20, kBytes - 7}) {
    for (int from = 0; from < 2; ++from) {
      const gpu &src = gpus[from], &dst = gpus[1 - from];
      for (int kind = 0; kind < 3; ++kind) {
        bytes.resize(size);
        fill(bytes, seed++);
        upload(src, bytes);
        CHECK(cuCtxSetCurrent((kind == 1 ? dst : src).context));
        if (kind == 2) {
          CHECK(cuMemcpyPeer(dst.data + 3, dst.context, src.data, src.context,
                             size));
        } else {
          CUstream stream = kind == 0 ? src.stream : dst.stream;
          CHECK(cuMemcpyDtoDAsync(dst.data + 3, src.data, size, stream));
          CHECK(cuStreamSynchronize(stream));
        }
        expect_on(dst, 3, bytes.data(), size, "cross-server copy");
      }
    }
  }
}

static void test_source_stream_order(gpu (&gpus)[2]) {
  // The source's own stream, then its legacy one with and without waiting.
  for (int kind = 0; kind < 3; ++kind) {
    CUstream stream = kind == 0 ? gpus[0].stream : nullptr;
    unsigned char value = static_cast<unsigned char>(7 + kind);
    std::vector<unsigned char> expected(kBytes, value);
    CHECK(cuCtxSetCurrent(gpus[0].context));
    CHECK(cuMemsetD8(gpus[0].data, 1, kBytes));
    CHECK(cuCtxSynchronize());
    CHECK(cuLaunchHostFunc(
        stream,
        [](void *) {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        },
        nullptr));
    CHECK(cuMemsetD8Async(gpus[0].data, value, kBytes, stream));
    if (kind == 2) {
      CHECK(cuMemcpyDtoD(gpus[1].data, gpus[0].data, kBytes));
    } else {
      CHECK(cuMemcpyDtoDAsync(gpus[1].data, gpus[0].data, kBytes, stream));
      CHECK(cuStreamSynchronize(stream));
    }
    expect_on(gpus[1], 0, expected.data(), kBytes, "copy behind source stream");
  }
}

// Copies on many destination streams, the first held up and destroyed with its
// copy still queued.
static void test_destination_streams(gpu (&gpus)[2]) {
  constexpr size_t kStreams = 10;
  constexpr size_t kPart = size_t{1} << 20;
  std::vector<unsigned char> bytes(kBytes);
  fill(bytes, 50);
  upload(gpus[0], bytes);
  CHECK(cuCtxSetCurrent(gpus[1].context));
  CUstream streams[kStreams];
  for (size_t i = 0; i < kStreams; ++i) {
    CHECK(cuStreamCreate(&streams[i], CU_STREAM_NON_BLOCKING));
    if (i == 0) {
      CHECK(cuLaunchHostFunc(
          streams[0],
          [](void *) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
          },
          nullptr));
    }
    CHECK(cuMemcpyDtoDAsync(gpus[1].data + i * kPart, gpus[0].data + i * kPart,
                            kPart, streams[i]));
    if (i == 0) {
      CHECK(cuStreamDestroy(streams[0]));
    }
  }
  CHECK(cuCtxSynchronize());
  for (size_t i = 1; i < kStreams; ++i) {
    CHECK(cuStreamDestroy(streams[i]));
  }
  expect_on(gpus[1], 0, bytes.data(), kStreams * kPart, "destination streams");
}

// Many threads, in both directions at once.
static void test_threads(gpu (&gpus)[2]) {
  constexpr size_t kThreads = 12;
  constexpr size_t kPart = size_t{2} << 20;
  std::vector<unsigned char> bytes[2];
  for (int i = 0; i < 2; ++i) {
    bytes[i].resize(kThreads * kPart);
    fill(bytes[i], 100 + i);
    upload(gpus[i], bytes[i]);
  }
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      int from = static_cast<int>(t & 1);
      const gpu &src = gpus[from], &dst = gpus[1 - from];
      CUstream stream = nullptr;
      CHECK(cuCtxSetCurrent(src.context));
      CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
      size_t offset = t * kPart;
      for (int round = 0; round < 10; ++round) {
        CHECK(cuMemcpyDtoDAsync(dst.data + kThreads * kPart + offset / 2,
                                src.data + offset / 2, kPart / 2, stream));
      }
      CHECK(cuStreamSynchronize(stream));
      expect_on(dst, kThreads * kPart + offset / 2,
                bytes[from].data() + offset / 2, kPart / 2, "threaded copy");
      CHECK(cuCtxSetCurrent(src.context));
      CHECK(cuStreamDestroy(stream));
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }
}

// Destroying another context must not take memory from a copy in progress.
static void test_context_teardown(gpu (&gpus)[2]) {
  std::vector<unsigned char> bytes(kBytes);
  fill(bytes, 300);
  upload(gpus[0], bytes);
  std::thread churn([&] {
    for (int i = 0; i < 40; ++i) {
      CUdevice device = 0;
      CUcontext context = nullptr;
      CHECK(cuDeviceGet(&device, i & 1));
#if CUDA_VERSION >= 13000
      CHECK(cuCtxCreate(&context, nullptr, 0, device));
#else
      CHECK(cuCtxCreate(&context, 0, device));
#endif
      CHECK(cuCtxDestroy(context));
    }
  });
  CHECK(cuCtxSetCurrent(gpus[0].context));
  for (int i = 0; i < 20; ++i) {
    CHECK(
        cuMemcpyDtoDAsync(gpus[1].data, gpus[0].data, kBytes, gpus[0].stream));
  }
  churn.join();
  CHECK(cuStreamSynchronize(gpus[0].stream));
  expect_on(gpus[1], 0, bytes.data(), kBytes, "copy during context teardown");
}

// A buffer pinned on one server serves copies on the other, both ways.
static void test_pinned(gpu (&gpus)[2]) {
  constexpr size_t kPinned = size_t{12} << 20;
  std::vector<unsigned char> bytes(kPinned);
  for (unsigned int flags : {0u, unsigned{CU_MEMHOSTALLOC_PORTABLE}}) {
    for (int owner = 0; owner < 2; ++owner) {
      unsigned char *pinned = nullptr;
      CHECK(cuCtxSetCurrent(gpus[owner].context));
      CHECK(cuMemHostAlloc(reinterpret_cast<void **>(&pinned), kPinned, flags));
      for (uint32_t round = 0; round < 3; ++round) {
        for (const gpu &g : gpus) {
          fill(bytes, 200 + round);
          std::memcpy(pinned, bytes.data(), kPinned);
          CHECK(cuCtxSetCurrent(g.context));
          CHECK(cuMemcpyHtoDAsync(g.data, pinned, kPinned, g.stream));
          CHECK(cuStreamSynchronize(g.stream));
          expect_on(g, 0, bytes.data(), kPinned, "pinned upload");
          CHECK(cuMemsetD8Async(g.data, 9, kPinned, g.stream));
          CHECK(cuMemcpyDtoHAsync(pinned, g.data, kPinned, g.stream));
          CHECK(cuStreamSynchronize(g.stream));
          std::memset(bytes.data(), 9, kPinned);
          expect(pinned, bytes.data(), kPinned, "pinned download");
        }
      }
      CHECK(cuMemFreeHost(pinned));
    }
  }
}

// A reset takes the servers' registrations with it.
static void test_reset(gpu (&gpus)[2]) {
  for (int i = 0; i < 2; ++i) {
    CUdevice device = 0;
    CHECK(cuDeviceGet(&device, i));
    CHECK(cuDevicePrimaryCtxReset(device));
    open_gpu(gpus[i], i);
    test_sizes(gpus);
  }
}

int main(int argc, char **argv) {
  int count = 0;
  CHECK(cuInit(0));
  CHECK(cuDeviceGetCount(&count));
  if (count < 2) {
    std::fprintf(stderr, "this test needs two devices\n");
    return 1;
  }
  gpu gpus[2];
  open_gpu(gpus[0], 0);
  open_gpu(gpus[1], 1);
  test_sizes(gpus);
  test_source_stream_order(gpus);
  test_destination_streams(gpus);
  test_threads(gpus);
  test_context_teardown(gpus);
  test_pinned(gpus);
  if (argc < 2) {
    test_reset(gpus);
  }
  std::puts("PASS");
  return 0;
}

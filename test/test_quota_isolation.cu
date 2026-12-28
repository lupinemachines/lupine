// Multi-session GPU quota isolation stress test.
// Exercises two concurrent client sessions (session-a with tight quotas and
// session-b with independent higher quotas) plus a SIGKILL crash-cleanup
// session against a live Lupine server.
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

__global__ void vector_add_kernel(const float *a, const float *b, float *c,
                                  int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

__global__ void delay_kernel(unsigned long long cycles,
                             unsigned long long *sink) {
  unsigned long long start = clock64();
  while (clock64() - start < cycles) {
  }
  if (threadIdx.x == 0 && blockIdx.x == 0 && sink != nullptr) {
    *sink = clock64() - start;
  }
}

void CUDA_CB noop_host_cb(void *user_data) {
  auto *counter = static_cast<std::atomic<int> *>(user_data);
  if (counter != nullptr) {
    counter->fetch_add(1, std::memory_order_relaxed);
  }
}

#define CHECK_CU(call)                                                         \
  do {                                                                         \
    CUresult _r = (call);                                                      \
    if (_r != CUDA_SUCCESS) {                                                  \
      const char *_name = "unknown";                                           \
      (void)cuGetErrorName(_r, &_name);                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s returned %d (%s)\n", __FILE__,      \
                   __LINE__, #call, static_cast<int>(_r), _name);              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

CUresult pick_remote_device(CUdevice *out_dev) {
  int count = 0;
  CUresult r = cuDeviceGetCount(&count);
  if (r != CUDA_SUCCESS) {
    return r;
  }
  if (count <= 0) {
    return CUDA_ERROR_NO_DEVICE;
  }
  // On a GPU host running client+server on localhost, local GPUs precede
  // remote Lupine devices, so the last ordinal is always the remote server.
  int ordinal = count - 1;
  if (const char *env = std::getenv("LUPINE_TEST_DEVICE_ORDINAL")) {
    ordinal = std::atoi(env);
  }
  return cuDeviceGet(out_dev, ordinal);
}

int run_session_a() {
  CHECK_CU(cuInit(0));
  CUdevice dev = 0;
  CHECK_CU(pick_remote_device(&dev));
  CUcontext ctx = nullptr;
  CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CHECK_CU(cuCtxSetCurrent(ctx));

  // 1. GPU memory quota (32 MiB limit for session-a).
  size_t free_mem = 0, total_mem = 0;
  CHECK_CU(cuMemGetInfo_v2(&free_mem, &total_mem));
  constexpr size_t kLimitA = 32ull << 20;
  if (total_mem > kLimitA || free_mem > kLimitA) {
    std::fprintf(stderr,
                 "session-a: expected cuMemGetInfo <= 32 MiB, got free=%zu "
                 "total=%zu\n",
                 free_mem, total_mem);
    return 1;
  }

  CUdeviceptr p1 = 0;
  CHECK_CU(cuMemAlloc_v2(&p1, 16ull << 20));

  // Hammer quota limit repeatedly; every rejection must be explicit OOM.
  for (int i = 0; i < 20; ++i) {
    CUdeviceptr over = 0;
    CUresult r = cuMemAlloc_v2(&over, 24ull << 20);
    if (r != CUDA_ERROR_OUT_OF_MEMORY) {
      std::fprintf(stderr,
                   "session-a: expected CUDA_ERROR_OUT_OF_MEMORY on over-quota "
                   "alloc (iter %d), got %d\n",
                   i, static_cast<int>(r));
      return 1;
    }
  }
  {
    CUdeviceptr managed_over = 0;
    CUresult r =
        cuMemAllocManaged(&managed_over, 24ull << 20, CU_MEM_ATTACH_GLOBAL);
    if (r != CUDA_ERROR_OUT_OF_MEMORY) {
      std::fprintf(stderr,
                   "session-a: expected CUDA_ERROR_OUT_OF_MEMORY on over-quota "
                   "managed alloc, got %d\n",
                   static_cast<int>(r));
      return 1;
    }
  }

  // Freeing releases GPU memory quota so a 24 MiB allocation now fits.
  CHECK_CU(cuMemFree_v2(p1));
  CUdeviceptr p2 = 0;
  CHECK_CU(cuMemAlloc_v2(&p2, 24ull << 20));
  CHECK_CU(cuMemFree_v2(p2));

  // 2. Host staging / pinned memory quota (16 MiB limit for session-a).
  void *h1 = nullptr;
  CHECK_CU(cuMemHostAlloc(&h1, 12ull << 20, 0));
  void *h_over = nullptr;
  CUresult hr = cuMemHostAlloc(&h_over, 8ull << 20, 0);
  if (hr != CUDA_ERROR_OUT_OF_MEMORY) {
    std::fprintf(stderr,
                 "session-a: expected CUDA_ERROR_OUT_OF_MEMORY on over-quota "
                 "host alloc, got %d\n",
                 static_cast<int>(hr));
    return 1;
  }
  CHECK_CU(cuMemFreeHost(h1));
  void *h2 = nullptr;
  CHECK_CU(cuMemHostAlloc(&h2, 12ull << 20, 0));
  CHECK_CU(cuMemFreeHost(h2));

  // 3. Tracked handles quota (max_handles = 12 for session-a).
  std::vector<CUstream> streams;
  std::vector<CUevent> events;
  bool hit_handle_limit = false;
  for (int i = 0; i < 20; ++i) {
    CUstream s = nullptr;
    CUresult sr = cuStreamCreate(&s, CU_STREAM_NON_BLOCKING);
    if (sr == CUDA_ERROR_OUT_OF_MEMORY) {
      hit_handle_limit = true;
      break;
    }
    CHECK_CU(sr);
    streams.push_back(s);

    CUevent e = nullptr;
    CUresult er = cuEventCreate(&e, CU_EVENT_DISABLE_TIMING);
    if (er == CUDA_ERROR_OUT_OF_MEMORY) {
      hit_handle_limit = true;
      break;
    }
    CHECK_CU(er);
    events.push_back(e);
  }
  if (!hit_handle_limit) {
    std::fprintf(stderr, "session-a: expected to hit handle quota\n");
    return 1;
  }
  for (CUevent e : events) {
    CHECK_CU(cuEventDestroy_v2(e));
  }
  for (CUstream s : streams) {
    CHECK_CU(cuStreamDestroy_v2(s));
  }
  // Ensure handle quota was released cleanly.
  CUstream s_after = nullptr;
  CHECK_CU(cuStreamCreate(&s_after, CU_STREAM_NON_BLOCKING));

  // 4. Callbacks quota (max_callbacks = 2 for session-a).
  if (cudaSetDevice(static_cast<int>(dev)) != cudaSuccess) {
    std::fprintf(stderr, "session-a: cudaSetDevice(%d) failed\n",
                 static_cast<int>(dev));
    return 1;
  }
  CHECK_CU(cuCtxSetCurrent(ctx));
  CUdeviceptr sink_ptr = 0;
  CHECK_CU(cuMemAlloc_v2(&sink_ptr, sizeof(unsigned long long)));
  delay_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(s_after)>>>(
      500000000ULL, reinterpret_cast<unsigned long long *>(sink_ptr));
  std::atomic<int> cb_count{0};
  // Enqueue 6 callbacks behind the delay kernel so >2 are simultaneously
  // pending.
  for (int i = 0; i < 6; ++i) {
    (void)cuLaunchHostFunc(s_after, noop_host_cb, &cb_count);
  }
  CUresult sync_r = cuStreamSynchronize(s_after);
  if (sync_r != CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES) {
    std::fprintf(stderr,
                 "session-a: expected CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES on "
                 "over-quota callbacks, got %d\n",
                 static_cast<int>(sync_r));
    return 1;
  }
  // After sync drains callbacks, 1 callback must succeed again.
  std::atomic<int> cb_ok{0};
  CHECK_CU(cuLaunchHostFunc(s_after, noop_host_cb, &cb_ok));
  CHECK_CU(cuStreamSynchronize(s_after));
  if (cb_ok.load() != 1) {
    std::fprintf(stderr, "session-a: post-drain callback did not run\n");
    return 1;
  }
  CHECK_CU(cuMemFree_v2(sink_ptr));
  CHECK_CU(cuStreamDestroy_v2(s_after));

  // 5. Lanes quota stress (max_lanes = 3 for session-a): spawn 6 concurrent
  // threads calling an uncached RPC (cuMemGetInfo_v2) so each opens a server
  // lane; excess lanes beyond max_lanes=3 must be rejected cleanly without
  // killing the main lane.
  std::atomic<int> lane_failures{0};
  std::atomic<int> lane_ready{0};
  std::atomic<bool> release_lanes{false};
  std::vector<std::thread> lane_threads;
  for (int t = 0; t < 6; ++t) {
    lane_threads.emplace_back([&]() {
      if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
        lane_failures.fetch_add(1, std::memory_order_relaxed);
        lane_ready.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      size_t f = 0, tot = 0;
      CUresult r = cuMemGetInfo_v2(&f, &tot);
      if (r != CUDA_SUCCESS) {
        lane_failures.fetch_add(1, std::memory_order_relaxed);
      }
      lane_ready.fetch_add(1, std::memory_order_relaxed);
      while (!release_lanes.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });
  }
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (lane_ready.load(std::memory_order_acquire) < 6 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  release_lanes.store(true, std::memory_order_release);
  for (auto &th : lane_threads) {
    th.join();
  }
  if (lane_failures.load() == 0) {
    std::fprintf(stderr,
                 "session-a: expected at least one excess lane rejection\n");
    return 1;
  }
  // Main lane must still be alive and functional after excess lane rejections!
  CUdeviceptr p3 = 0;
  CHECK_CU(cuMemAlloc_v2(&p3, 1ull << 20));
  CHECK_CU(cuMemFree_v2(p3));

  CHECK_CU(cuDevicePrimaryCtxRelease_v2(dev));
  std::printf("session-a: PASS (lane_failures=%d)\n", lane_failures.load());
  return 0;
}

int run_session_req() {
  CHECK_CU(cuInit(0));
  CUdevice dev = 0;
  CHECK_CU(pick_remote_device(&dev));
  if (cudaSetDevice(static_cast<int>(dev)) != cudaSuccess) {
    std::fprintf(stderr, "session-req: cudaSetDevice(%d) failed\n",
                 static_cast<int>(dev));
    return 1;
  }
  CUcontext ctx = nullptr;
  CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CHECK_CU(cuCtxSetCurrent(ctx));

  CUstream s = nullptr;
  CHECK_CU(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
  CUdeviceptr sink_ptr = 0;
  CHECK_CU(cuMemAlloc_v2(&sink_ptr, sizeof(unsigned long long)));

  std::atomic<bool> t2_ready{false};
  std::atomic<bool> t2_go{false};
  std::atomic<int> req_rejected{0};
  std::thread t2([&]() {
    if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
      t2_ready.store(true, std::memory_order_release);
      return;
    }
    // Warm t2's lane before t1 starts cuStreamSynchronize so t2's awaited
    // cuMemGetInfo_v2 is the request that hits max_outstanding_requests=1.
    size_t f = 0, tot = 0;
    (void)cuMemGetInfo_v2(&f, &tot);
    t2_ready.store(true, std::memory_order_release);
    while (!t2_go.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CUresult r = cuMemGetInfo_v2(&f, &tot);
    if (r != CUDA_SUCCESS) {
      req_rejected.fetch_add(1, std::memory_order_relaxed);
    }
  });
  while (!t2_ready.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // Launch a ~300ms delay kernel and hold 1 in-flight cuStreamSynchronize on
  // thread 1 while thread 2 concurrently sends cuMemGetInfo_v2 against
  // max_outstanding_requests = 1.
  delay_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(s)>>>(
      600000000ULL, reinterpret_cast<unsigned long long *>(sink_ptr));

  std::atomic<bool> sync_started{false};
  std::atomic<int> sync_result{static_cast<int>(CUDA_ERROR_UNKNOWN)};
  std::thread t1([&]() {
    if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
      return;
    }
    sync_started.store(true, std::memory_order_release);
    sync_result.store(static_cast<int>(cuStreamSynchronize(s)),
                      std::memory_order_release);
  });

  while (!sync_started.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  t2_go.store(true, std::memory_order_release);
  t2.join();
  t1.join();

  if (sync_result.load() != static_cast<int>(CUDA_SUCCESS)) {
    std::fprintf(stderr,
                 "session-req: in-flight cuStreamSynchronize failed (%d)\n",
                 sync_result.load());
    return 1;
  }
  if (req_rejected.load() == 0) {
    std::fprintf(stderr,
                 "session-req: expected concurrent request to be rejected by "
                 "max_outstanding_requests=1\n");
    return 1;
  }

  CHECK_CU(cuMemFree_v2(sink_ptr));
  CHECK_CU(cuStreamDestroy_v2(s));
  CHECK_CU(cuDevicePrimaryCtxRelease_v2(dev));
  std::printf("session-req: PASS (req_rejected=%d)\n", req_rejected.load());
  return 0;
}

int run_session_b(int iterations) {
  CHECK_CU(cuInit(0));
  CUdevice dev = 0;
  CHECK_CU(pick_remote_device(&dev));
  if (cudaSetDevice(static_cast<int>(dev)) != cudaSuccess) {
    std::fprintf(stderr, "session-b: cudaSetDevice(%d) failed\n",
                 static_cast<int>(dev));
    return 1;
  }
  CUcontext ctx = nullptr;
  CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CHECK_CU(cuCtxSetCurrent(ctx));

  // Allocate 64 MiB (exceeds session-a's 32 MiB limit) + 24 MiB pinned host
  // memory (exceeds session-a's 16 MiB limit) + 16 streams (exceeds
  // session-a's 12 handle limit).
  constexpr size_t kBulkBytes = 64ull << 20;
  CUdeviceptr bulk_dev = 0;
  CHECK_CU(cuMemAlloc_v2(&bulk_dev, kBulkBytes));

  void *pinned = nullptr;
  CHECK_CU(cuMemHostAlloc(&pinned, 24ull << 20, 0));

  std::vector<CUstream> streams(16, nullptr);
  for (auto &s : streams) {
    CHECK_CU(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
  }

  constexpr int kN = 1 << 18; // 256K floats = 1 MiB per vector
  constexpr size_t kVecBytes = kN * sizeof(float);
  CUdeviceptr da = 0, db = 0, dc = 0;
  CHECK_CU(cuMemAlloc_v2(&da, kVecBytes));
  CHECK_CU(cuMemAlloc_v2(&db, kVecBytes));
  CHECK_CU(cuMemAlloc_v2(&dc, kVecBytes));

  std::vector<float> ha(kN), hb(kN), hc(kN);
  for (int iter = 0; iter < iterations; ++iter) {
    float bias = static_cast<float>(iter);
    for (int i = 0; i < kN; ++i) {
      ha[i] = bias + static_cast<float>(i % 97);
      hb[i] = 2.0f * static_cast<float>(i % 53);
    }
    CUstream st = streams[iter % streams.size()];
    CHECK_CU(cuMemcpyHtoDAsync_v2(da, ha.data(), kVecBytes, st));
    CHECK_CU(cuMemcpyHtoDAsync_v2(db, hb.data(), kVecBytes, st));
    int threads = 256;
    int blocks = (kN + threads - 1) / threads;
    vector_add_kernel<<<blocks, threads, 0,
                        reinterpret_cast<cudaStream_t>(st)>>>(
        reinterpret_cast<const float *>(da),
        reinterpret_cast<const float *>(db), reinterpret_cast<float *>(dc), kN);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
      std::fprintf(stderr, "session-b: kernel launch failed at iter=%d: %s\n",
                   iter, cudaGetErrorString(launch_err));
      return 1;
    }
    CHECK_CU(cuMemcpyDtoHAsync_v2(hc.data(), dc, kVecBytes, st));
    CHECK_CU(cuStreamSynchronize(st));
    for (int i = 0; i < kN; i += 1021) {
      float expected = ha[i] + hb[i];
      if (hc[i] != expected) {
        std::fprintf(stderr,
                     "session-b: mismatch at iter=%d idx=%d got=%f exp=%f\n",
                     iter, i, hc[i], expected);
        return 1;
      }
    }
  }

  CHECK_CU(cuMemFree_v2(da));
  CHECK_CU(cuMemFree_v2(db));
  CHECK_CU(cuMemFree_v2(dc));
  for (auto s : streams) {
    CHECK_CU(cuStreamDestroy_v2(s));
  }
  CHECK_CU(cuMemFreeHost(pinned));
  CHECK_CU(cuMemFree_v2(bulk_dev));
  CHECK_CU(cuDevicePrimaryCtxRelease_v2(dev));
  std::printf("session-b: PASS (iterations=%d)\n", iterations);
  return 0;
}

int run_session_crash(const char *ready_file) {
  CHECK_CU(cuInit(0));
  CUdevice dev = 0;
  CHECK_CU(pick_remote_device(&dev));
  CUcontext ctx = nullptr;
  CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
  CHECK_CU(cuCtxSetCurrent(ctx));

  CUdeviceptr p = 0;
  CHECK_CU(cuMemAlloc_v2(&p, 24ull << 20));
  // Trigger one rejection too so we verify rejection counter persists after
  // crash.
  CUdeviceptr over = 0;
  CUresult r = cuMemAlloc_v2(&over, 16ull << 20);
  if (r != CUDA_ERROR_OUT_OF_MEMORY) {
    std::fprintf(stderr, "session-crash: expected OOM, got %d\n",
                 static_cast<int>(r));
    return 1;
  }
  if (ready_file != nullptr && ready_file[0] != '\0') {
    FILE *f = std::fopen(ready_file, "w");
    if (f != nullptr) {
      std::fputs("ready\n", f);
      std::fclose(f);
    }
  }
  // Hold allocation open until externally SIGKILL'd.
  for (;;) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(
        stderr,
        "usage: %s <session-a|session-b [iters]|session-crash <ready_file>>\n",
        argv[0]);
    return 2;
  }
  std::string mode = argv[1];
  if (mode == "session-a") {
    return run_session_a();
  }
  if (mode == "session-b") {
    int iters = argc >= 3 ? std::atoi(argv[2]) : 40;
    return run_session_b(iters);
  }
  if (mode == "session-crash") {
    const char *ready = argc >= 3 ? argv[2] : "";
    return run_session_crash(ready);
  }
  if (mode == "session-req") {
    return run_session_req();
  }
  std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
  return 2;
}

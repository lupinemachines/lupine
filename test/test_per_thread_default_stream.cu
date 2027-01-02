// Stream-zero variant of the capture/replay pattern in NVIDIA simpleCudaGraphs.
// Driver-only lookups also exercise both dlsym and cuGetProcAddress contracts.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <dlfcn.h>
#include <mutex>
#include <thread>
#include <vector>

#if CUDA_VERSION < 12000
int main() {
  std::puts("SKIP: PTDS lookup and launch descriptor checks require CUDA 12.0");
}
#else

#define CHECK(call)                                                            \
  do {                                                                         \
    CUresult result = (call);                                                  \
    if (result != CUDA_SUCCESS) {                                              \
      std::fprintf(stderr, "%s:%d: %s -> %d\n", __FILE__, __LINE__, #call,     \
                   result);                                                    \
      std::abort();                                                            \
    }                                                                          \
  } while (0)
#define REQUIRE(value)                                                         \
  do {                                                                         \
    if (!(value)) {                                                            \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #value);         \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

template <typename Fn>
Fn resolve(
    const char *name, int version,
    unsigned long long flags = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
  void *pointer = nullptr;
  CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  CHECK(cuGetProcAddress(name, &pointer, version, flags, &status));
  if (status != CU_GET_PROC_ADDRESS_SUCCESS || pointer == nullptr) {
    std::fprintf(stderr, "resolve %s version=%d flags=%llu status=%d\n", name,
                 version, flags, status);
    std::abort();
  }
  return reinterpret_cast<Fn>(pointer);
}
template <typename Fn> Fn symbol(const char *name) {
  void *pointer = dlsym(RTLD_DEFAULT, name);
  REQUIRE(pointer != nullptr);
  return reinterpret_cast<Fn>(pointer);
}
using Begin = CUresult (*)(CUstream, CUstreamCaptureMode);
using End = CUresult (*)(CUstream, CUgraph *);
using Sync = CUresult (*)(CUstream);
using Launch = CUresult (*)(CUgraphExec, CUstream);
using HtoD = CUresult (*)(CUdeviceptr, const void *, size_t, CUstream);
using DtoH = CUresult (*)(void *, CUdeviceptr, size_t, CUstream);
using MemcpySync = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
using Set = CUresult (*)(CUdeviceptr, unsigned int, size_t);
using Get = CUresult (*)(void *, CUdeviceptr, size_t);
using Id = CUresult (*)(CUstream, unsigned long long *);
using CaptureInfo = CUresult (*)(CUstream, CUstreamCaptureStatus *,
                                 cuuint64_t *);
using Host = CUresult (*)(CUstream, CUhostFn, void *);

struct Barrier {
  std::mutex mutex;
  std::condition_variable condition;
  unsigned generation = 0, count = 0;
  void wait() {
    std::unique_lock<std::mutex> lock(mutex);
    unsigned current = generation;
    if (++count == 2) {
      count = 0;
      ++generation;
      condition.notify_all();
    } else
      condition.wait(lock, [&] { return generation != current; });
  }
};

static void CUDA_CB increment(void *data) {
  static_cast<std::atomic<int> *>(data)->fetch_add(1);
}

static void CUDA_CB stream_callback(CUstream stream, CUresult status,
                                    void *data) {
  REQUIRE(stream == nullptr);
  REQUIRE(status == CUDA_SUCCESS);
  increment(data);
}

struct Gate {
  std::atomic<bool> entered{false}, release{false}, timed_out{false};
};
static void CUDA_CB block_stream(void *opaque) {
  auto *gate = static_cast<Gate *>(opaque);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  gate->entered = true;
  while (!gate->release) {
    if (std::chrono::steady_clock::now() >= deadline) {
      gate->timed_out = true;
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

int main() {
  CHECK(cuInit(0));
  CUcontext context = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&context, 0));
  CHECK(cuCtxSetCurrent(context));
  auto begin = resolve<Begin>("cuStreamBeginCapture", 10010);
  auto end = resolve<End>("cuStreamEndCapture", 10000);
  auto sync = resolve<Sync>("cuStreamSynchronize", 7000);
  auto legacy_begin = resolve<Begin>("cuStreamBeginCapture", 10010,
                                     CU_GET_PROC_ADDRESS_LEGACY_STREAM);
  REQUIRE(legacy_begin(nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) ==
          CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
  REQUIRE(begin(CU_STREAM_LEGACY, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) ==
          CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
  void *unused = nullptr;
  REQUIRE(cuGetProcAddress("cuStreamSynchronize", &unused, 7000, 8, nullptr) ==
          CUDA_ERROR_INVALID_VALUE);
  REQUIRE(resolve<Sync>("cuStreamSynchronize", 7000,
                        CU_GET_PROC_ADDRESS_LEGACY_STREAM |
                            CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) ==
          sync);

  CUdriverProcAddressQueryResult unavailable{};
  CHECK(cuGetProcAddress("cuMemsetD32", &unused, 3020,
                         CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM,
                         &unavailable));
  REQUIRE(unused == nullptr &&
          unavailable == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
  using ProcV1 = CUresult (*)(const char *, void **, int, unsigned long long);
  REQUIRE(symbol<ProcV1>("cuGetProcAddress")(
              "cuMemsetD32", &unused, 3020,
              CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) ==
          CUDA_ERROR_NOT_FOUND);

  // Synchronous PTDS APIs preserve ordering with stream-zero async operations.
  CUdeviceptr device = 0;
  CHECK(cuMemAlloc(&device, sizeof(unsigned int)));
  auto set = resolve<Set>("cuMemsetD32", 7000);
  auto get = symbol<Get>("cuMemcpyDtoH_v2_ptds");
  auto memcpy_ptds = symbol<MemcpySync>("cuMemcpy_ptds");
  CHECK(set(device, 37, 1));
  unsigned int value = 0;
  CHECK(get(&value, device, sizeof(value)));
  REQUIRE(value == 37);
  CHECK(symbol<Set>("cuMemsetD32_v2_ptds")(device, 91, 1));
  CHECK(resolve<Get>("cuMemcpyDtoH", 7000)(&value, device, sizeof(value)));
  REQUIRE(value == 91);

  // PTDS synchronous operations must complete while an unrelated blocking
  // stream is occupied. A legacy default-stream call waits for the gate.
  CUstream blocked = nullptr;
  CHECK(cuStreamCreate(&blocked, CU_STREAM_DEFAULT));
  Gate gate;
  CHECK(cuLaunchHostFunc(blocked, block_stream, &gate));
  while (!gate.entered)
    std::this_thread::yield();
  CHECK(set(device, 71, 1));
  CHECK(get(&value, device, sizeof(value)));
  REQUIRE(value == 71);
  unsigned int src_value = 83;
  value = 0;
  CHECK(memcpy_ptds(device, reinterpret_cast<CUdeviceptr>(&src_value),
                    sizeof(src_value)));
  CHECK(memcpy_ptds(reinterpret_cast<CUdeviceptr>(&value), device,
                    sizeof(value)));
  REQUIRE(value == 83);
  gate.release = true;
  CHECK(cuStreamSynchronize(blocked));
  REQUIRE(!gate.timed_out);
  CHECK(cuStreamDestroy(blocked));

  // Legacy literal begin-capture exports have the one-argument CUDA 10.0 ABI.
  auto old_begin =
      resolve<CUresult (*)(CUstream)>("cuStreamBeginCapture", 10000);
  CHECK(old_begin(nullptr));
  CUgraph empty = nullptr;
  CHECK(end(nullptr, &empty));
  CHECK(cuGraphDestroy(empty));
  CUstream explicit_stream = nullptr;
  CHECK(cuStreamCreate(&explicit_stream, CU_STREAM_NON_BLOCKING));
  CHECK(
      symbol<CUresult (*)(CUstream)>("cuStreamBeginCapture")(explicit_stream));
  CHECK(cuStreamEndCapture(explicit_stream, &empty));
  CHECK(cuGraphDestroy(empty));
  CHECK(cuStreamDestroy(explicit_stream));

  CHECK(symbol<Begin>("cuStreamBeginCapture_v2_ptsz")(
      nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  CUstreamCaptureStatus status{};
  cuuint64_t capture_id = 0;
  CHECK(resolve<CaptureInfo>("cuStreamGetCaptureInfo", 10010)(nullptr, &status,
                                                              &capture_id));
  REQUIRE(status == CU_STREAM_CAPTURE_STATUS_ACTIVE && capture_id != 0);
  CHECK(symbol<End>("cuStreamEndCapture_ptsz")(nullptr, &empty));
  CHECK(cuGraphDestroy(empty));

  // The upload stream lives inside an in/out descriptor. Preserve the caller's
  // stream field while copying the instantiation result back out, and verify
  // the upload runs on the per-thread stream (not blocked by a blocking
  // stream).
  CHECK(begin(nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  CHECK(end(nullptr, &empty));
  CHECK(cuStreamCreate(&blocked, CU_STREAM_DEFAULT));
  Gate upload_gate;
  CHECK(cuLaunchHostFunc(blocked, block_stream, &upload_gate));
  while (!upload_gate.entered)
    std::this_thread::yield();
  CUDA_GRAPH_INSTANTIATE_PARAMS params{};
  params.flags = CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD;
  params.result_out = CUDA_GRAPH_INSTANTIATE_ERROR;
  CUgraphExec uploaded = nullptr;
  using Instantiate =
      CUresult (*)(CUgraphExec *, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS *);
  CHECK(resolve<Instantiate>("cuGraphInstantiateWithParams",
                             12000)(&uploaded, empty, &params));
  REQUIRE(params.result_out == CUDA_GRAPH_INSTANTIATE_SUCCESS);
  REQUIRE(params.hUploadStream == nullptr);
  CHECK(sync(nullptr));
  upload_gate.release = true;
  CHECK(cuStreamSynchronize(blocked));
  REQUIRE(!upload_gate.timed_out);
  CHECK(cuStreamDestroy(blocked));
  CHECK(cuGraphExecDestroy(uploaded));
  CHECK(cuGraphDestroy(empty));

  // A null stream nested in CUlaunchConfig must capture into this graph.
  const char *ptx = R"(.version 7.0
.target sm_52
.address_size 64
.visible .entry store_value(.param .u64 output) {
.reg .u64 address;
.reg .u32 value;
ld.param.u64 address, [output];
mov.u32 value, 123;
st.global.u32 [address], value;
ret;
})";
  CUmodule module = nullptr;
  CUfunction kernel = nullptr;
  CHECK(cuModuleLoadData(&module, ptx));
  CHECK(cuModuleGetFunction(&kernel, module, "store_value"));
  CUlaunchConfig config{};
  config.gridDimX = config.gridDimY = config.gridDimZ = 1;
  config.blockDimX = config.blockDimY = config.blockDimZ = 1;
  void *arguments[] = {&device};
  using KernelEx =
      CUresult (*)(const CUlaunchConfig *, CUfunction, void **, void **);
  CHECK(begin(nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  CHECK(resolve<KernelEx>("cuLaunchKernelEx", 12000)(&config, kernel, arguments,
                                                     nullptr));
  CHECK(end(nullptr, &empty));
  CHECK(cuGraphInstantiateWithFlags(&uploaded, empty, 0));
  CHECK(resolve<Launch>("cuGraphLaunch", 10000)(uploaded, nullptr));
  CHECK(sync(nullptr));
  CHECK(get(&value, device, sizeof(value)));
  REQUIRE(value == 123);
  REQUIRE(config.hStream == nullptr);
  CHECK(cuGraphExecDestroy(uploaded));
  CHECK(cuGraphDestroy(empty));
  CHECK(cuModuleUnload(module));

  std::atomic<int> callbacks{0};
  CHECK(symbol<Host>("cuLaunchHostFunc_ptsz")(nullptr, increment, &callbacks));
  CHECK(sync(nullptr));
  REQUIRE(callbacks == 1);
  using AddCallback =
      CUresult (*)(CUstream, CUstreamCallback, void *, unsigned int);
  CHECK(symbol<AddCallback>("cuStreamAddCallback_ptsz")(
      nullptr, stream_callback, &callbacks, 0));
  CHECK(sync(nullptr));
  REQUIRE(callbacks == 2);
  REQUIRE(symbol<AddCallback>("cuStreamAddCallback_ptsz")(
              nullptr, stream_callback, &callbacks, 1) ==
          CUDA_ERROR_INVALID_VALUE);

#if CUDA_VERSION >= 12050
  using GetCtxV2 = CUresult (*)(CUstream, CUcontext *, CUgreenCtx *);
  CUcontext queried_ctx = nullptr;
  CUgreenCtx queried_gctx = reinterpret_cast<CUgreenCtx>(1);
  CHECK(resolve<GetCtxV2>("cuStreamGetCtx", 12050)(nullptr, &queried_ctx,
                                                   &queried_gctx));
  REQUIRE(queried_ctx == context && queried_gctx == nullptr);
#endif

  // Device-only _ptds operations must NOT host-sync when the thread's own
  // per-thread default stream is blocked, and array/unaligned _ptds variants
  // must stay on the per-thread stream (both unblocked and during capture).
  {
    CUdeviceptr dev_a = 0, dev_b = 0;
    CHECK(cuMemAlloc(&dev_a, 64));
    CHECK(cuMemAlloc(&dev_b, 64));
    CUDA_ARRAY_DESCRIPTOR adesc{};
    adesc.Width = 64;
    adesc.Height = 0;
    adesc.Format = CU_AD_FORMAT_UNSIGNED_INT8;
    adesc.NumChannels = 1;
    CUarray arr_a = nullptr, arr_b = nullptr;
    CHECK(cuArrayCreate(&arr_a, &adesc));
    CHECK(cuArrayCreate(&arr_b, &adesc));

    using MemsetD8 = CUresult (*)(CUdeviceptr, unsigned char, size_t);
    using MemsetD2D8 =
        CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t);
    using DtoD = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
    using Copy2D = CUresult (*)(const CUDA_MEMCPY2D *);
    using DtoA = CUresult (*)(CUarray, size_t, CUdeviceptr, size_t);
    using AtoA = CUresult (*)(CUarray, size_t, CUarray, size_t, size_t);
    using AtoD = CUresult (*)(CUdeviceptr, CUarray, size_t, size_t);

    auto memset_d8_ptds = symbol<MemsetD8>("cuMemsetD8_v2_ptds");
    auto memset_d2d8_ptds = symbol<MemsetD2D8>("cuMemsetD2D8_v2_ptds");
    auto dtod_ptds = symbol<DtoD>("cuMemcpyDtoD_v2_ptds");
    auto copy2d_ptds = symbol<Copy2D>("cuMemcpy2D_v2_ptds");
    auto copy2d_unaligned_ptds = symbol<Copy2D>("cuMemcpy2DUnaligned_v2_ptds");
    auto dtoa_ptds = symbol<DtoA>("cuMemcpyDtoA_v2_ptds");
    auto atoa_ptds = symbol<AtoA>("cuMemcpyAtoA_v2_ptds");
    auto atod_ptds = symbol<AtoD>("cuMemcpyAtoD_v2_ptds");

    Gate ptds_gate;
    CHECK(symbol<Host>("cuLaunchHostFunc_ptsz")(nullptr, block_stream,
                                                &ptds_gate));
    while (!ptds_gate.entered)
      std::this_thread::yield();

    CHECK(memset_d8_ptds(dev_a, 0x3a, 64));
    CHECK(memset_d2d8_ptds(dev_a, 64, 0x5c, 64, 1));
    CHECK(dtod_ptds(dev_b, dev_a, 64));
    CHECK(memcpy_ptds(dev_a, dev_b, 64));
    CUDA_MEMCPY2D dev2d{};
    dev2d.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    dev2d.srcDevice = dev_a;
    dev2d.srcPitch = 64;
    dev2d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    dev2d.dstDevice = dev_b;
    dev2d.dstPitch = 64;
    dev2d.WidthInBytes = 64;
    dev2d.Height = 1;
    CHECK(copy2d_ptds(&dev2d));
    CHECK(copy2d_unaligned_ptds(&dev2d));
    CHECK(dtoa_ptds(arr_a, 0, dev_b, 64));
    CHECK(atoa_ptds(arr_b, 0, arr_a, 0, 64));
    CHECK(atod_ptds(dev_a, arr_b, 0, 64));
    REQUIRE(!ptds_gate.timed_out);
    ptds_gate.release = true;
    CHECK(sync(nullptr));
    REQUIRE(!ptds_gate.timed_out);

    unsigned char check_buf[64]{};
    CHECK(get(check_buf, dev_a, sizeof(check_buf)));
    for (unsigned char byte : check_buf) {
      REQUIRE(byte == 0x5c);
    }

    // Synchronous _ptds calls during per-thread capture must return
    // STREAM_CAPTURE_UNSUPPORTED (900), not STREAM_CAPTURE_IMPLICIT (906), and
    // invalidate the capture.
    auto check_capture_reject = [&](auto fn) {
      CHECK(begin(nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
      REQUIRE(fn() == CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
      CUgraph bad = nullptr;
      REQUIRE(end(nullptr, &bad) == CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    };
    check_capture_reject([&] { return dtod_ptds(dev_b, dev_a, 64); });
    check_capture_reject([&] { return memset_d8_ptds(dev_a, 1, 64); });
    check_capture_reject([&] { return copy2d_unaligned_ptds(&dev2d); });
    check_capture_reject([&] { return dtoa_ptds(arr_a, 0, dev_b, 64); });
    check_capture_reject([&] { return atoa_ptds(arr_b, 0, arr_a, 0, 64); });
    check_capture_reject([&] { return atod_ptds(dev_a, arr_b, 0, 64); });

    CHECK(cuArrayDestroy(arr_b));
    CHECK(cuArrayDestroy(arr_a));
    CHECK(cuMemFree(dev_b));
    CHECK(cuMemFree(dev_a));
  }

  // Concurrent large pageable DtoH copies on CU_STREAM_PER_THREAD must stay
  // ordered behind each thread's own per-thread stream (skipping bulk lanes).
  constexpr size_t kBulkWords = (4u << 20) / sizeof(unsigned int);
  constexpr size_t kBulkBytes = kBulkWords * sizeof(unsigned int);
  CUdeviceptr bulk_devices[2]{};
  CHECK(cuMemAlloc(&bulk_devices[0], kBulkBytes));
  CHECK(cuMemAlloc(&bulk_devices[1], kBulkBytes));
  auto dtoh_async_ptsz = symbol<DtoH>("cuMemcpyDtoHAsync_v2_ptsz");
  auto memset_async_ptsz =
      resolve<CUresult (*)(CUdeviceptr, unsigned int, size_t, CUstream)>(
          "cuMemsetD32Async", 7000);
  Barrier bulk_barrier;
  auto bulk_worker = [&](int index) {
    CHECK(cuCtxSetCurrent(context));
    std::vector<unsigned int> pageable(kBulkWords, 0);
    unsigned int expected = index == 0 ? 0x11223344u : 0x55667788u;
    bulk_barrier.wait();
    CHECK(
        memset_async_ptsz(bulk_devices[index], expected, kBulkWords, nullptr));
    CHECK(dtoh_async_ptsz(pageable.data(), bulk_devices[index], kBulkBytes,
                          nullptr));
    CHECK(sync(nullptr));
    REQUIRE(pageable.front() == expected &&
            pageable[kBulkWords / 2] == expected &&
            pageable.back() == expected);
  };
  std::thread bulk_first(bulk_worker, 0), bulk_second(bulk_worker, 1);
  bulk_first.join();
  bulk_second.join();
  CHECK(cuMemFree(bulk_devices[0]));
  CHECK(cuMemFree(bulk_devices[1]));

  // Captures overlap in two host threads sharing one CUDA context. Their
  // resource maps, capture caches and RPC lanes must be independent even
  // though both streams have the same sentinel handle.
  unsigned int *host = nullptr;
  CHECK(cuMemAllocHost(reinterpret_cast<void **>(&host), 4 * sizeof(*host)));
  host[0] = 101;
  host[1] = 202;
  host[2] = host[3] = 0;
  CUdeviceptr devices[2]{};
  CHECK(cuMemAlloc(&devices[0], sizeof(*host)));
  CHECK(cuMemAlloc(&devices[1], sizeof(*host)));
  Barrier barrier;
  unsigned long long stream_ids[2]{};
  cuuint64_t capture_ids[2]{};
  auto worker = [&](int index) {
    CHECK(cuCtxSetCurrent(context));
    CHECK(resolve<Id>("cuStreamGetId", 12000)(nullptr, &stream_ids[index]));
    CHECK(begin(nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    barrier.wait();
    CUstreamCaptureStatus thread_status{};
    CHECK(resolve<CaptureInfo>("cuStreamGetCaptureInfo", 10010)(
        nullptr, &thread_status, &capture_ids[index]));
    REQUIRE(thread_status == CU_STREAM_CAPTURE_STATUS_ACTIVE);
    CHECK(resolve<HtoD>("cuMemcpyHtoDAsync", 7000)(devices[index], host + index,
                                                   sizeof(*host), nullptr));
    CHECK(symbol<DtoH>("cuMemcpyDtoHAsync_v2_ptsz")(
        host + index + 2, devices[index], sizeof(*host), nullptr));
    barrier.wait();
    CUgraph graph = nullptr;
    CHECK(end(nullptr, &graph));
    barrier.wait();
    CUgraphExec exec = nullptr;
    CHECK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    CHECK(resolve<Launch>("cuGraphLaunch", 10000)(exec, nullptr));
    CHECK(sync(nullptr));
    REQUIRE(host[index + 2] == host[index]);
    CHECK(cuGraphExecDestroy(exec));
    CHECK(cuGraphDestroy(graph));
  };
  std::thread first(worker, 0), second(worker, 1);
  first.join();
  second.join();
  REQUIRE(stream_ids[0] != stream_ids[1]);
  REQUIRE(capture_ids[0] != capture_ids[1]);

  // The capture's staging must outlive its originating thread and lane.
  for (unsigned iteration = 0; iteration < 16; ++iteration) {
    CUgraph graph = nullptr;
    host[0] = 300 + iteration;
    host[2] = 0;
    std::thread capture_thread([&] {
      CHECK(cuCtxSetCurrent(context));
      CHECK(begin(nullptr, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
      CHECK(resolve<HtoD>("cuMemcpyHtoDAsync", 7000)(devices[0], host,
                                                     sizeof(*host), nullptr));
      CHECK(symbol<DtoH>("cuMemcpyDtoHAsync_v2_ptsz")(host + 2, devices[0],
                                                      sizeof(*host), nullptr));
      CHECK(end(nullptr, &graph));
    });
    capture_thread.join();
    CUgraphExec exec = nullptr;
    CHECK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    CHECK(cuGraphDestroy(graph));
    CHECK(resolve<Launch>("cuGraphLaunch", 10000)(exec, nullptr));
    CHECK(sync(nullptr));
    REQUIRE(host[2] == host[0]);
    CHECK(cuGraphExecDestroy(exec));
  }
  CHECK(cuMemFree(devices[0]));
  CHECK(cuMemFree(devices[1]));
  CHECK(cuMemFreeHost(host));
  CHECK(cuMemFree(device));
  CHECK(cuDevicePrimaryCtxRelease(0));
  std::puts("PASS: PTDS lookup, direct aliases, synchronous copies, callbacks, "
            "and concurrent stream-zero graphs");
}

#endif

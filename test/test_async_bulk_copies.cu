#include <cuda.h>

// Async copies large enough for the bulk connections: page-locked sources the
// server pulls in pipelined fragments, page-locked destinations delivered in
// pieces, pageable sources on a created stream, a page-locked buffer that a
// device-to-host copy fills right before a host-to-device copy reads it on the
// same stream, copies queued back to back into one page-locked buffer, and
// copies into page-locked memory whose device pointer has been handed out.
// This file is auto-discovered by test/run_custom_tests.sh.

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

const char *error_name(CUresult result) {
  const char *name = nullptr;
  (void)cuGetErrorName(result, &name);
  return name == nullptr ? "unknown" : name;
}

bool check(CUresult result, const char *operation) {
  if (result == CUDA_SUCCESS) {
    return true;
  }
  std::fprintf(stderr, "%s failed: %s (%d)\n", operation, error_name(result),
               static_cast<int>(result));
  return false;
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

bool same(const unsigned char *a, const unsigned char *b, size_t bytes,
          const char *what) {
  if (std::memcmp(a, b, bytes) == 0) {
    return true;
  }
  std::fprintf(stderr, "%s: mismatch over %zu bytes\n", what, bytes);
  return false;
}

// A copy from pageable memory may return before it lands, and a non-blocking
// stream does not wait for it.
bool settled() { return check(cuCtxSynchronize(), "cuCtxSynchronize"); }

// Page-locked to device and back on `stream`, through freshly filled host
// buffers each way.
bool pinned_round_trip(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr device = 0;
  void *source = nullptr;
  void *readback = nullptr;
  bool ok = check(cuMemAlloc(&device, bytes), "cuMemAlloc") &&
            check(cuMemAllocHost(&source, bytes), "cuMemAllocHost") &&
            check(cuMemAllocHost(&readback, bytes), "cuMemAllocHost");
  if (ok) {
    fill(static_cast<unsigned char *>(source), bytes, seed);
    std::memset(readback, 0, bytes);
    ok = check(cuMemcpyHtoDAsync(device, source, bytes, stream),
               "cuMemcpyHtoDAsync") &&
         check(cuMemcpyDtoHAsync(readback, device, bytes, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuStreamSynchronize(stream), "cuStreamSynchronize") &&
         same(static_cast<unsigned char *>(source),
              static_cast<unsigned char *>(readback), bytes,
              "page-locked round trip");
  }
  (void)cuMemFreeHost(readback);
  (void)cuMemFreeHost(source);
  (void)cuMemFree(device);
  return ok;
}

bool pageable_round_trip(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr device = 0;
  std::vector<unsigned char> source(bytes);
  std::vector<unsigned char> readback(bytes, 0);
  fill(source.data(), bytes, seed);
  bool ok = check(cuMemAlloc(&device, bytes), "cuMemAlloc") &&
            check(cuMemcpyHtoDAsync(device, source.data(), bytes, stream),
                  "cuMemcpyHtoDAsync");
  // A pageable source may be reused once the call returns.
  std::vector<unsigned char> expected = source;
  std::memset(source.data(), 0, bytes);
  ok = ok &&
       check(cuMemcpyDtoHAsync(readback.data(), device, bytes, stream),
             "cuMemcpyDtoHAsync") &&
       check(cuStreamSynchronize(stream), "cuStreamSynchronize") &&
       same(expected.data(), readback.data(), bytes, "pageable round trip");
  (void)cuMemFree(device);
  return ok;
}

// A device-to-host copy into a page-locked buffer, then a host-to-device copy
// out of it, queued together: the second must read what the first wrote.
bool pinned_relay(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr first = 0;
  CUdeviceptr second = 0;
  void *relay = nullptr;
  std::vector<unsigned char> source(bytes);
  std::vector<unsigned char> readback(bytes, 0);
  fill(source.data(), bytes, seed);
  bool ok = check(cuMemAlloc(&first, bytes), "cuMemAlloc") &&
            check(cuMemAlloc(&second, bytes), "cuMemAlloc") &&
            check(cuMemAllocHost(&relay, bytes), "cuMemAllocHost") &&
            check(cuMemcpyHtoD(first, source.data(), bytes), "cuMemcpyHtoD") &&
            settled();
  if (ok) {
    std::memset(relay, 0x5a, bytes);
    ok = check(cuMemcpyDtoHAsync(relay, first, bytes, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuMemcpyHtoDAsync(second, relay, bytes, stream),
               "cuMemcpyHtoDAsync") &&
         check(cuStreamSynchronize(stream), "cuStreamSynchronize") &&
         check(cuMemcpyDtoH(readback.data(), second, bytes), "cuMemcpyDtoH") &&
         same(source.data(), readback.data(), bytes, "page-locked relay");
  }
  (void)cuMemFreeHost(relay);
  (void)cuMemFree(second);
  (void)cuMemFree(first);
  return ok;
}

// Device-to-host copies queued back to back into one page-locked buffer, large
// and small, overlapping: each overwrites what the earlier ones wrote, though
// the large ones may still be landing when the next is queued.
bool pinned_overwrite_order(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr first = 0;
  CUdeviceptr second = 0;
  void *host = nullptr;
  std::vector<unsigned char> a(bytes);
  std::vector<unsigned char> b(bytes);
  fill(a.data(), bytes, seed);
  fill(b.data(), bytes, seed + 1);
  size_t middle = bytes / 3;
  size_t small = 4096;
  bool ok = check(cuMemAlloc(&first, bytes), "cuMemAlloc") &&
            check(cuMemAlloc(&second, bytes), "cuMemAlloc") &&
            check(cuMemAllocHost(&host, bytes), "cuMemAllocHost") &&
            check(cuMemcpyHtoD(first, a.data(), bytes), "cuMemcpyHtoD") &&
            check(cuMemcpyHtoD(second, b.data(), bytes), "cuMemcpyHtoD") &&
            settled();
  if (ok) {
    auto *out = static_cast<unsigned char *>(host);
    std::memset(out, 0, bytes);
    ok = check(cuMemcpyDtoHAsync(out, first, bytes, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuMemcpyDtoHAsync(out + middle, second + middle,
                                 bytes - middle, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuMemcpyDtoHAsync(out, second, small, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuMemcpyDtoHAsync(out + middle, first + middle,
                                 bytes - middle, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuStreamSynchronize(stream), "cuStreamSynchronize");
    std::vector<unsigned char> expected = a;
    std::memcpy(expected.data(), b.data(), small);
    ok = ok && same(expected.data(), out, bytes, "page-locked overwrite order");
  }
  (void)cuMemFreeHost(host);
  (void)cuMemFree(second);
  (void)cuMemFree(first);
  return ok;
}

// Handing out the device pointer makes the client read the memory back from
// the server, so the copy delivers no bytes.
bool mapped_destination(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr device = 0;
  CUdeviceptr mapped_device = 0;
  void *mapped = nullptr;
  std::vector<unsigned char> source(bytes);
  fill(source.data(), bytes, seed);
  bool ok = check(cuMemAlloc(&device, bytes), "cuMemAlloc") &&
            check(cuMemHostAlloc(&mapped, bytes, CU_MEMHOSTALLOC_DEVICEMAP),
                  "cuMemHostAlloc") &&
            check(cuMemHostGetDevicePointer(&mapped_device, mapped, 0),
                  "cuMemHostGetDevicePointer") &&
            check(cuMemcpyHtoD(device, source.data(), bytes), "cuMemcpyHtoD") &&
            settled();
  if (ok) {
    std::memset(mapped, 0, bytes);
    ok = check(cuMemcpyDtoHAsync(mapped, device, bytes, stream),
               "cuMemcpyDtoHAsync") &&
         check(cuStreamSynchronize(stream), "cuStreamSynchronize") &&
         same(source.data(), static_cast<unsigned char *>(mapped), bytes,
              "mapped destination");
  }
  (void)cuMemFreeHost(mapped);
  (void)cuMemFree(device);
  return ok;
}

} // namespace

int main() {
  if (!check(cuInit(0), "cuInit")) {
    return 1;
  }
  CUdevice device = 0;
  CUcontext context = nullptr;
  if (!check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
      !check(cuDevicePrimaryCtxRetain(&context, device),
             "cuDevicePrimaryCtxRetain") ||
      !check(cuCtxSetCurrent(context), "cuCtxSetCurrent")) {
    return 1;
  }
  CUstream stream = nullptr;
  if (!check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
             "cuStreamCreate")) {
    return 1;
  }

  const size_t sizes[] = {
      (256u << 10) + 3, (1u << 20) - 5,   (8u << 20) + 1,
      (8u << 20) * 3,   (64u << 20) + 17, (200u << 20) + 4097,
  };
  unsigned int seed = 1;
  for (CUstream on : {CU_STREAM_LEGACY, stream}) {
    for (size_t bytes : sizes) {
      if (!pinned_round_trip(on, bytes, seed++) ||
          !pageable_round_trip(on, bytes, seed++) ||
          !pinned_relay(on, bytes, seed++) ||
          !pinned_overwrite_order(on, bytes, seed += 2) ||
          !mapped_destination(on, bytes, seed++)) {
        std::fprintf(stderr, "failed at %zu bytes\n", bytes);
        return 1;
      }
    }
  }

  (void)cuStreamDestroy(stream);
  (void)cuDevicePrimaryCtxRelease(device);
  std::printf("PASS: async bulk copies keep their bytes and order\n");
  return 0;
}

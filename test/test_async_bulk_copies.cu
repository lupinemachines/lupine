#include "bulk_copy_test.h"

// Async copies large enough for the bulk connections: page-locked sources the
// server pulls in pipelined fragments, page-locked destinations delivered in
// pieces, pageable sources on a created stream, a page-locked buffer that a
// device-to-host copy fills right before a host-to-device copy reads it on the
// same stream, copies queued back to back into one page-locked buffer, and
// copies into page-locked memory whose device pointer has been handed out.
// This file is auto-discovered by test/run_custom_tests.sh.

namespace {

void fill(unsigned char *buffer, size_t bytes, unsigned int seed) {
  unsigned int x = seed;
  for (size_t i = 0; i < bytes; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buffer[i] = static_cast<unsigned char>(x);
  }
}

void same(const void *a, const void *b, size_t bytes, const char *what) {
  if (std::memcmp(a, b, bytes) == 0) {
    return;
  }
  std::fprintf(stderr, "%s: mismatch over %zu bytes\n", what, bytes);
  std::exit(EXIT_FAILURE);
}

// A copy from pageable memory may return before it lands, and a non-blocking
// stream does not wait for it.
void settled() { CHECK(cuCtxSynchronize()); }

// Page-locked to device and back on `stream`, through freshly filled host
// buffers each way.
void pinned_round_trip(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr device = 0;
  void *source = nullptr;
  void *readback = nullptr;
  CHECK(cuMemAlloc(&device, bytes));
  CHECK(cuMemAllocHost(&source, bytes));
  CHECK(cuMemAllocHost(&readback, bytes));
  fill(static_cast<unsigned char *>(source), bytes, seed);
  std::memset(readback, 0, bytes);
  CHECK(cuMemcpyHtoDAsync(device, source, bytes, stream));
  CHECK(cuMemcpyDtoHAsync(readback, device, bytes, stream));
  CHECK(cuStreamSynchronize(stream));
  same(source, readback, bytes, "page-locked round trip");
  CHECK(cuMemFreeHost(readback));
  CHECK(cuMemFreeHost(source));
  CHECK(cuMemFree(device));
}

void pageable_round_trip(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr device = 0;
  std::vector<unsigned char> source(bytes);
  std::vector<unsigned char> readback(bytes, 0);
  fill(source.data(), bytes, seed);
  CHECK(cuMemAlloc(&device, bytes));
  CHECK(cuMemcpyHtoDAsync(device, source.data(), bytes, stream));
  // A pageable source may be reused once the call returns.
  std::vector<unsigned char> expected = source;
  std::memset(source.data(), 0, bytes);

  CHECK(cuMemcpyDtoHAsync(readback.data(), device, bytes, stream));
  CHECK(cuStreamSynchronize(stream));
  same(expected.data(), readback.data(), bytes, "pageable round trip");
  CHECK(cuMemFree(device));
}

// A device-to-host copy into a page-locked buffer, then a host-to-device copy
// out of it, queued together: the second must read what the first wrote.
void pinned_relay(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr first = 0;
  CUdeviceptr second = 0;
  void *relay = nullptr;
  std::vector<unsigned char> source(bytes);
  std::vector<unsigned char> readback(bytes, 0);
  fill(source.data(), bytes, seed);
  CHECK(cuMemAlloc(&first, bytes));
  CHECK(cuMemAlloc(&second, bytes));
  CHECK(cuMemAllocHost(&relay, bytes));
  CHECK(cuMemcpyHtoD(first, source.data(), bytes));
  settled();
  std::memset(relay, 0x5a, bytes);
  CHECK(cuMemcpyDtoHAsync(relay, first, bytes, stream));
  CHECK(cuMemcpyHtoDAsync(second, relay, bytes, stream));
  CHECK(cuStreamSynchronize(stream));
  CHECK(cuMemcpyDtoH(readback.data(), second, bytes));
  same(source.data(), readback.data(), bytes, "page-locked relay");
  CHECK(cuMemFreeHost(relay));
  CHECK(cuMemFree(second));
  CHECK(cuMemFree(first));
}

// Device-to-host copies queued back to back into one page-locked buffer, large
// and small, overlapping: each overwrites what the earlier ones wrote, though
// the large ones may still be landing when the next is queued.
void pinned_overwrite_order(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr first = 0;
  CUdeviceptr second = 0;
  void *host = nullptr;
  std::vector<unsigned char> a(bytes);
  std::vector<unsigned char> b(bytes);
  fill(a.data(), bytes, seed);
  fill(b.data(), bytes, seed + 1);
  size_t middle = bytes / 3;
  size_t small = 4096;
  CHECK(cuMemAlloc(&first, bytes));
  CHECK(cuMemAlloc(&second, bytes));
  CHECK(cuMemAllocHost(&host, bytes));
  CHECK(cuMemcpyHtoD(first, a.data(), bytes));
  CHECK(cuMemcpyHtoD(second, b.data(), bytes));
  settled();
  auto *out = static_cast<unsigned char *>(host);
  std::memset(out, 0, bytes);
  CHECK(cuMemcpyDtoHAsync(out, first, bytes, stream));
  CHECK(
      cuMemcpyDtoHAsync(out + middle, second + middle, bytes - middle, stream));
  CHECK(cuMemcpyDtoHAsync(out, second, small, stream));
  CHECK(
      cuMemcpyDtoHAsync(out + middle, first + middle, bytes - middle, stream));
  CHECK(cuStreamSynchronize(stream));
  std::vector<unsigned char> expected = a;
  std::memcpy(expected.data(), b.data(), small);
  same(expected.data(), out, bytes, "page-locked overwrite order");
  CHECK(cuMemFreeHost(host));
  CHECK(cuMemFree(second));
  CHECK(cuMemFree(first));
}

// Handing out the device pointer makes the client read the memory back from
// the server, so the copy delivers no bytes.
void mapped_destination(CUstream stream, size_t bytes, unsigned int seed) {
  CUdeviceptr device = 0;
  CUdeviceptr mapped_device = 0;
  void *mapped = nullptr;
  std::vector<unsigned char> source(bytes);
  fill(source.data(), bytes, seed);
  CHECK(cuMemAlloc(&device, bytes));
  CHECK(cuMemHostAlloc(&mapped, bytes, CU_MEMHOSTALLOC_DEVICEMAP));
  CHECK(cuMemHostGetDevicePointer(&mapped_device, mapped, 0));
  CHECK(cuMemcpyHtoD(device, source.data(), bytes));
  settled();
  std::memset(mapped, 0, bytes);
  CHECK(cuMemcpyDtoHAsync(mapped, device, bytes, stream));
  CHECK(cuStreamSynchronize(stream));
  same(source.data(), mapped, bytes, "mapped destination");
  CHECK(cuMemFreeHost(mapped));
  CHECK(cuMemFree(device));
}

} // namespace

int main() {
  CUdevice device;
  CUstream stream = open_stream(device);
  const size_t sizes[] = {
      (256u << 10) + 3, (1u << 20) - 5,   (8u << 20) + 1,
      (8u << 20) * 3,   (64u << 20) + 17, (200u << 20) + 4097,
  };
  unsigned int seed = 1;
  for (CUstream on : {CU_STREAM_LEGACY, stream}) {
    // With four lanes, a 1.75 MiB chunk straddles the 8 MiB slot boundary.
    pinned_round_trip(on, 14u << 20, seed++);
    for (size_t bytes : sizes) {
      pinned_round_trip(on, bytes, seed++);
      pageable_round_trip(on, bytes, seed++);
      pinned_relay(on, bytes, seed++);
      pinned_overwrite_order(on, bytes, seed++);
      mapped_destination(on, bytes, seed++);
    }
  }

  CHECK(cuStreamDestroy(stream));
  CHECK(cuDevicePrimaryCtxRelease(device));
  std::printf("PASS: async bulk copies keep their bytes and order\n");
  return 0;
}

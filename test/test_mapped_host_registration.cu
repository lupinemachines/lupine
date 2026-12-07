// Checks mapped host memory emulation against the driver's registration
// semantics: sub-page and unaligned registration, overlapping
// re-registration, RPC writes into registered memory, direct device access,
// reported flags, unregister of allocated memory, and zero byte allocation.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

static bool cu_ok(CUresult status, const char *call) {
  if (status == CUDA_SUCCESS) {
    return true;
  }
  const char *name = nullptr;
  cuGetErrorName(status, &name);
  std::fprintf(stderr, "%s failed: %d (%s)\n", call, static_cast<int>(status),
               name == nullptr ? "unknown" : name);
  return false;
}

static bool cu_is(CUresult status, CUresult expected, const char *call) {
  if (status == expected) {
    return true;
  }
  std::fprintf(stderr, "%s returned %d, expected %d\n", call,
               static_cast<int>(status), static_cast<int>(expected));
  return false;
}

__global__ void increment_byte(unsigned char *value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    ++*value;
  }
}

int main() {
  if (!cu_ok(cuInit(0), "cuInit")) {
    return 1;
  }

  int device_count = 0;
  if (!cu_ok(cuDeviceGetCount(&device_count), "cuDeviceGetCount")) {
    return 1;
  }
  if (device_count < 1) {
    std::fprintf(stderr, "no CUDA devices visible\n");
    return 2;
  }

  CUdevice device = 0;
  CUcontext context = nullptr;
  if (!cu_ok(cuDeviceGet(&device, 0), "cuDeviceGet") ||
      !cu_ok(cuDevicePrimaryCtxRetain(&context, device),
             "cuDevicePrimaryCtxRetain") ||
      !cu_ok(cuCtxSetCurrent(context), "cuCtxSetCurrent")) {
    return 1;
  }

  int can_use_host_pointer = 0;
  if (!cu_ok(cuDeviceGetAttribute(
                 &can_use_host_pointer,
                 CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
                 device),
             "host pointer capability")) {
    return 1;
  }

  long page_size_value = sysconf(_SC_PAGESIZE);
  size_t page_size =
      page_size_value > 0 ? static_cast<size_t>(page_size_value) : 4096;

  unsigned char *block = static_cast<unsigned char *>(
      std::aligned_alloc(page_size, page_size * 4));
  if (block == nullptr) {
    std::fprintf(stderr, "aligned_alloc failed\n");
    return 1;
  }
  // A sub-page registration (NPP registers a stack-resident label count this
  // way) shares its page with unrelated application bytes. The transfer may
  // only carry the registered range: writing the rest of the page back from
  // the server restores whatever the application had there at flush time.
  unsigned char *interior = block + 64;
  for (size_t i = 0; i < page_size; ++i) {
    block[i] = 0xA5;
  }
  if (!cu_ok(cuMemHostRegister(interior, 4,
                               CU_MEMHOSTREGISTER_PORTABLE |
                                   CU_MEMHOSTREGISTER_DEVICEMAP),
             "sub-page cuMemHostRegister")) {
    return 1;
  }
  CUdeviceptr interior_mapped = 0;
  if (!cu_ok(cuMemHostGetDevicePointer(&interior_mapped, interior, 0),
             "sub-page cuMemHostGetDevicePointer")) {
    return 1;
  }
  interior[0] = 41;
  increment_byte<<<1, 1>>>(
      can_use_host_pointer
          ? interior
          : reinterpret_cast<unsigned char *>(interior_mapped));
  for (size_t i = 0; i < page_size; ++i) {
    if (i < 64 || i >= 68) {
      block[i] = 0x5A;
    }
  }
  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess || interior[0] != 42) {
    std::fprintf(stderr, "sub-page device access produced %u, expected 42\n",
                 static_cast<unsigned int>(interior[0]));
    return 1;
  }
  for (size_t i = 0; i < page_size; ++i) {
    if (i >= 64 && i < 68) {
      continue;
    }
    if (block[i] != 0x5A) {
      std::fprintf(stderr,
                   "sub-page registration clobbered page byte %zu: %u\n", i,
                   static_cast<unsigned int>(block[i]));
      return 1;
    }
  }
  if (!cu_ok(cuMemHostUnregister(interior), "sub-page cuMemHostUnregister")) {
    return 1;
  }

  unsigned char *unaligned = block + 64;
  if (!cu_ok(cuMemHostRegister(unaligned, page_size * 2 + 17,
                               CU_MEMHOSTREGISTER_PORTABLE |
                                   CU_MEMHOSTREGISTER_DEVICEMAP),
             "unaligned cuMemHostRegister")) {
    return 1;
  }
  if (!cu_is(cuMemHostRegister(block + page_size, page_size,
                               CU_MEMHOSTREGISTER_DEVICEMAP),
             CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED,
             "overlapping unaligned cuMemHostRegister")) {
    return 1;
  }

  CUdeviceptr unaligned_mapped = 0;
  if (!cu_ok(cuMemHostGetDevicePointer(&unaligned_mapped, unaligned, 0),
             "unaligned cuMemHostGetDevicePointer")) {
    return 1;
  }
  unaligned[0] = 41;
  increment_byte<<<1, 1>>>(reinterpret_cast<unsigned char *>(unaligned_mapped));
  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess || unaligned[0] != 42) {
    std::fprintf(stderr,
                 "direct unaligned device access produced %u, expected 42\n",
                 static_cast<unsigned int>(unaligned[0]));
    return 1;
  }
  if (!cu_is(cuMemHostUnregister(unaligned + page_size),
             CUDA_ERROR_INVALID_VALUE,
             "interior unaligned cuMemHostUnregister")) {
    return 1;
  }
  if (!cu_ok(cuMemHostUnregister(unaligned), "unaligned cuMemHostUnregister")) {
    return 1;
  }

  unsigned char *aligned = block + page_size;
  if (!cu_ok(cuMemHostRegister(aligned, page_size, 0),
             "cuMemHostRegister without DEVICEMAP")) {
    return 1;
  }
  if (!cu_is(
          cuMemHostRegister(aligned, page_size, CU_MEMHOSTREGISTER_DEVICEMAP),
          CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED,
          "overlapping cuMemHostRegister")) {
    return 1;
  }

  CUdeviceptr scratch = 0;
  unsigned char expected = 37;
  if (!cu_ok(cuMemAlloc(&scratch, 1), "cuMemAlloc") ||
      !cu_ok(cuMemcpyHtoD(scratch, &expected, 1), "cuMemcpyHtoD") ||
      !cu_ok(cuMemcpyDtoH(aligned, scratch, 1),
             "cuMemcpyDtoH into registered memory") ||
      aligned[0] != expected) {
    std::fprintf(stderr, "RPC write into registered memory was not visible\n");
    return 1;
  }

  CUdeviceptr mapped = 0;
  if (!cu_ok(cuMemHostGetDevicePointer(&mapped, aligned, 0),
             "cuMemHostGetDevicePointer")) {
    return 1;
  }
  if (mapped == 0) {
    std::fprintf(stderr, "cuMemHostGetDevicePointer returned a null pointer\n");
    return 1;
  }
  aligned[0] = 41;
  increment_byte<<<1, 1>>>(reinterpret_cast<unsigned char *>(mapped));
  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess || aligned[0] != 42) {
    std::fprintf(stderr, "direct device access produced %u, expected 42\n",
                 static_cast<unsigned int>(aligned[0]));
    return 1;
  }

  if (!cu_ok(cuMemFree(scratch), "cuMemFree") ||
      !cu_ok(cuMemHostUnregister(aligned), "cuMemHostUnregister")) {
    return 1;
  }

  // Page-aligned registrations preserve the caller's virtual address on the
  // server, so kernels can dereference the registered host pointer directly
  // without first querying cuMemHostGetDevicePointer. Re-registering the same
  // page after unregistering must also reclaim that virtual address.
  unsigned char *direct = block + page_size * 2;
  for (int pass = 0; pass < 2; ++pass) {
    if (!cu_ok(
            cuMemHostRegister(direct, page_size, CU_MEMHOSTREGISTER_PORTABLE),
            "direct host-pointer cuMemHostRegister")) {
      return 1;
    }
    direct[0] = static_cast<unsigned char>(41 + pass);
    increment_byte<<<1, 1>>>(direct);
    if (cudaGetLastError() != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess || direct[0] != 42 + pass) {
      std::fprintf(stderr,
                   "direct host-pointer access pass %d produced %u, expected "
                   "%d\n",
                   pass, static_cast<unsigned int>(direct[0]), 42 + pass);
      return 1;
    }
    CUdeviceptr direct_mapped = 0;
    if (!cu_ok(cuMemHostGetDevicePointer(&direct_mapped, direct, 0),
               "direct host-pointer cuMemHostGetDevicePointer") ||
        direct_mapped != reinterpret_cast<CUdeviceptr>(direct)) {
      std::fprintf(stderr,
                   "direct host-pointer mapped to 0x%llx, expected %p\n",
                   static_cast<unsigned long long>(direct_mapped),
                   static_cast<void *>(direct));
      return 1;
    }
    if (!cu_ok(cuMemHostUnregister(direct),
               "direct host-pointer cuMemHostUnregister")) {
      return 1;
    }
  }

  // A page-aligned partial registration and a disjoint sub-page registration on
  // the same page must coexist without clobbering each other or the gap
  // between them.
  unsigned char *aligned_head = direct;
  unsigned char *sub_tail = direct + 128;
  for (size_t i = 0; i < page_size; ++i) {
    direct[i] = 0xCC;
  }
  if (!cu_ok(cuMemHostRegister(aligned_head, 64, 0),
             "page-aligned partial cuMemHostRegister") ||
      !cu_ok(cuMemHostRegister(sub_tail, 64, CU_MEMHOSTREGISTER_DEVICEMAP),
             "disjoint sub-page cuMemHostRegister")) {
    return 1;
  }
  CUdeviceptr head_mapped = 0;
  CUdeviceptr tail_mapped = 0;
  if (!cu_ok(cuMemHostGetDevicePointer(&head_mapped, aligned_head, 0),
             "page-aligned partial cuMemHostGetDevicePointer") ||
      head_mapped != reinterpret_cast<CUdeviceptr>(aligned_head) ||
      !cu_ok(cuMemHostGetDevicePointer(&tail_mapped, sub_tail, 0),
             "disjoint sub-page cuMemHostGetDevicePointer") ||
      tail_mapped == 0) {
    std::fprintf(stderr,
                 "disjoint same-page device pointers invalid: head=0x%llx "
                 "(want %p), tail=0x%llx\n",
                 static_cast<unsigned long long>(head_mapped),
                 static_cast<void *>(aligned_head),
                 static_cast<unsigned long long>(tail_mapped));
    return 1;
  }
  aligned_head[0] = 10;
  sub_tail[0] = 20;
  increment_byte<<<1, 1>>>(aligned_head);
  usleep(200000); // let the first kernel finish before the next launch flushes
  increment_byte<<<1, 1>>>(reinterpret_cast<unsigned char *>(tail_mapped));
  direct[96] = 0x33;
  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess || aligned_head[0] != 11 ||
      sub_tail[0] != 21 || direct[96] != 0x33) {
    std::fprintf(stderr,
                 "disjoint same-page access produced head=%u tail=%u gap=0x%x\n",
                 static_cast<unsigned int>(aligned_head[0]),
                 static_cast<unsigned int>(sub_tail[0]),
                 static_cast<unsigned int>(direct[96]));
    return 1;
  }
  if (!cu_ok(cuMemHostUnregister(sub_tail),
             "disjoint sub-page cuMemHostUnregister") ||
      !cu_ok(cuMemHostUnregister(aligned_head),
             "page-aligned partial cuMemHostUnregister")) {
    return 1;
  }
  std::free(block);

  void *pinned = nullptr;
  unsigned int flags = 0;
  if (!cu_ok(cuMemHostAlloc(&pinned, 4096, 0), "cuMemHostAlloc") ||
      !cu_ok(cuMemHostGetFlags(&flags, pinned), "cuMemHostGetFlags")) {
    return 1;
  }
  if ((flags & CU_MEMHOSTALLOC_DEVICEMAP) == 0) {
    std::fprintf(
        stderr, "cuMemHostGetFlags reported 0x%x, expected DEVICEMAP\n", flags);
    return 1;
  }

  if (!cu_is(cuMemHostUnregister(pinned), CUDA_ERROR_INVALID_VALUE,
             "cuMemHostUnregister of a cuMemHostAlloc pointer")) {
    return 1;
  }
  if (!cu_ok(cuMemFreeHost(pinned), "cuMemFreeHost")) {
    return 1;
  }

  void *empty = nullptr;
  if (!cu_ok(cuMemHostAlloc(&empty, 0, 0), "cuMemHostAlloc(0)") ||
      !cu_ok(cuMemFreeHost(empty), "cuMemFreeHost(0)") ||
      !cu_ok(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease")) {
    return 1;
  }

  std::printf("mapped host registration semantics OK\n");
  return 0;
}

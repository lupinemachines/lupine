// Memory that cuMemCreate places on a host location is CPU-accessible at the
// address it is mapped to. Staging rings use it that way: the CPU fills it,
// copies move it to and from the device, and kernels may read it directly.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t status = (call);                                               \
    if (status != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorName(status));     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CHECK_DRIVER(call)                                                     \
  do {                                                                         \
    CUresult status = (call);                                                  \
    if (status != CUDA_SUCCESS) {                                              \
      const char *name = nullptr;                                              \
      cuGetErrorName(status, &name);                                           \
      fprintf(stderr, "%s failed: %s\n", #call, name ? name : "?");            \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define EXPECT(condition)                                                      \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "expectation failed: %s\n", #condition);                 \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#if CUDA_VERSION < 12020
int main() {
  printf("vmm host mapping: skipped (CUDA headers before 12.2)\n");
  return 0;
}
#else
__global__ void sum_bytes(const unsigned char *bytes, size_t size,
                          unsigned long long *sum) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += (size_t)gridDim.x * blockDim.x) {
    local += bytes[i];
  }
  atomicAdd(sum, local);
}

static int map_host(CUdevice device, int numa, size_t size, CUdeviceptr *ptr) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = numa;
  CUmemGenericAllocationHandle handle = 0;
  CHECK_DRIVER(cuMemCreate(&handle, size, &prop, 0));
  CHECK_DRIVER(cuMemAddressReserve(ptr, size, 0, 0, 0));
  CHECK_DRIVER(cuMemMap(*ptr, size, 0, handle, 0));
  CHECK_DRIVER(cuMemRelease(handle));
  CUmemAccessDesc access[2] = {};
  access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access[0].location.id = device;
  access[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  access[1].location = prop.location;
  access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK_DRIVER(cuMemSetAccess(*ptr, size, access, 2));
  return 0;
}

int main() {
  CHECK_CUDA(cudaSetDevice(0));
  CUdevice device = 0;
  CHECK_DRIVER(cuDeviceGet(&device, 0));
  int numa = -1;
  CHECK_DRIVER(
      cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device));

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = numa;
  size_t granularity = 0;
  CUmemGenericAllocationHandle probe = 0;
  if (numa < 0 ||
      cuMemGetAllocationGranularity(&granularity, &prop,
                                    CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
          CUDA_SUCCESS ||
      granularity == 0 ||
      cuMemCreate(&probe, granularity, &prop, 0) != CUDA_SUCCESS) {
    printf("vmm host mapping: skipped (no host NUMA VMM)\n");
    return 0;
  }
  CHECK_DRIVER(cuMemRelease(probe));
  size_t size = 4 * granularity;

  CUdeviceptr host = 0;
  if (map_host(device, numa, size, &host) != 0) {
    return 1;
  }
  unsigned char *bytes = reinterpret_cast<unsigned char *>(host);

  // The CPU writes the mapping and a copy carries it to the device.
  std::vector<unsigned char> expected(size);
  unsigned long long expected_sum = 0;
  for (size_t i = 0; i < size; ++i) {
    expected[i] = static_cast<unsigned char>(i * 131 + 7);
    expected_sum += expected[i];
  }
  memcpy(bytes, expected.data(), size);
  CUdeviceptr device_copy = 0;
  CHECK_DRIVER(cuMemAlloc(&device_copy, size));
  CHECK_DRIVER(cuMemcpyHtoD(device_copy, bytes, size));
  std::vector<unsigned char> readback(size);
  CHECK_DRIVER(cuMemcpyDtoH(readback.data(), device_copy, size));
  EXPECT(memcmp(readback.data(), expected.data(), size) == 0);

  // A device copy lands where the CPU reads it, sync and async.
  CHECK_DRIVER(cuMemsetD8(device_copy, 0x5a, size));
  CHECK_DRIVER(cuMemcpyDtoH(bytes, device_copy, size));
  for (size_t i = 0; i < size; ++i) {
    EXPECT(bytes[i] == 0x5a);
  }
  CUstream stream = nullptr;
  CHECK_DRIVER(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  CHECK_DRIVER(cuMemcpyHtoDAsync(device_copy, expected.data(), size, stream));
  CHECK_DRIVER(cuMemcpyDtoHAsync(bytes, device_copy, size, stream));
  CHECK_DRIVER(cuStreamSynchronize(stream));
  EXPECT(memcmp(bytes, expected.data(), size) == 0);

  // A kernel reads the mapping directly, after a CPU write.
  bytes[size - 1] = static_cast<unsigned char>(expected[size - 1] + 1);
  ++expected_sum;
  unsigned long long *sum = nullptr;
  CHECK_CUDA(cudaMalloc(&sum, sizeof(*sum)));
  CHECK_CUDA(cudaMemset(sum, 0, sizeof(*sum)));
  sum_bytes<<<64, 256>>>(bytes, size, sum);
  CHECK_CUDA(cudaGetLastError());
  unsigned long long got = 0;
  CHECK_CUDA(cudaMemcpy(&got, sum, sizeof(got), cudaMemcpyDeviceToHost));
  EXPECT(got == expected_sum);

  // Unmapping drops the view, and the range can be mapped again.
  CHECK_DRIVER(cuMemUnmap(host, size));
  CHECK_DRIVER(cuMemAddressFree(host, size));
  CUdeviceptr again = 0;
  if (map_host(device, numa, size, &again) != 0) {
    return 1;
  }
  memset(reinterpret_cast<void *>(again), 0x33, size);
  CHECK_DRIVER(cuMemcpyHtoD(device_copy, reinterpret_cast<void *>(again), size));
  CHECK_DRIVER(cuMemcpyDtoH(readback.data(), device_copy, size));
  for (size_t i = 0; i < size; ++i) {
    EXPECT(readback[i] == 0x33);
  }
  CHECK_DRIVER(cuMemUnmap(again, size));
  CHECK_DRIVER(cuMemAddressFree(again, size));

  CHECK_CUDA(cudaFree(sum));
  CHECK_DRIVER(cuMemFree(device_copy));
  CHECK_DRIVER(cuStreamDestroy(stream));
  printf("vmm host mapping: passed\n");
  return 0;
}
#endif

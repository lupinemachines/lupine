// Checks pageable host memory access when the device advertises
// CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: anonymous mmap read/munmap/reuse,
// heap writeback without clobbering adjacent bytes on the same page, read-only
// mmap access, multi-stream isolation, event synchronization, chained launches
// before sync, and CUDA graph capture/replay.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

namespace {

bool cu_ok(CUresult status, const char *call) {
  if (status == CUDA_SUCCESS) {
    return true;
  }
  const char *name = nullptr;
  cuGetErrorName(status, &name);
  std::fprintf(stderr, "%s failed: %d (%s)\n", call, static_cast<int>(status),
               name == nullptr ? "unknown" : name);
  return false;
}

bool rt_ok(cudaError_t status, const char *call) {
  if (status == cudaSuccess) {
    return true;
  }
  std::fprintf(stderr, "%s failed: %d (%s)\n", call, static_cast<int>(status),
               cudaGetErrorString(status));
  return false;
}

__global__ void gather_u32(const uint32_t *table, const uint32_t *indices,
                           uint32_t *out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = table[indices[i]];
  }
}

__global__ void increment_range(unsigned char *buf, int offset, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    buf[offset + i] = static_cast<unsigned char>(buf[offset + i] + 1);
  }
}

__global__ void double_value(uint32_t *buf) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    buf[0] *= 2;
  }
}

__global__ void add_const(uint32_t *buf, uint32_t delta) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    buf[0] += delta;
  }
}

} // namespace

int main() {
  if (!cu_ok(cuInit(0), "cuInit")) {
    return 1;
  }
  int device_count = 0;
  if (!cu_ok(cuDeviceGetCount(&device_count), "cuDeviceGetCount") ||
      device_count < 1) {
    std::fprintf(stderr, "no CUDA devices visible\n");
    return 1;
  }

  CUdevice device = 0;
  CUcontext context = nullptr;
  if (!cu_ok(cuDeviceGet(&device, 0), "cuDeviceGet") ||
      !cu_ok(cuDevicePrimaryCtxRetain(&context, device),
             "cuDevicePrimaryCtxRetain") ||
      !cu_ok(cuCtxSetCurrent(context), "cuCtxSetCurrent")) {
    return 1;
  }

  int driver_pageable = 0;
  int driver_host_pt = 1;
  int runtime_pageable = 0;
  cudaDeviceProp prop = {};
  if (!cu_ok(cuDeviceGetAttribute(&driver_pageable,
                                  CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
                                  device),
             "cuDeviceGetAttribute(PAGEABLE_MEMORY_ACCESS)") ||
      !cu_ok(
          cuDeviceGetAttribute(
              &driver_host_pt,
              CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
              device),
          "cuDeviceGetAttribute(HOST_PAGE_TABLES)") ||
      !rt_ok(cudaDeviceGetAttribute(&runtime_pageable,
                                    cudaDevAttrPageableMemoryAccess, 0),
             "cudaDeviceGetAttribute(pageableMemoryAccess)") ||
      !rt_ok(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties")) {
    return 1;
  }
  if (driver_pageable != 1 || runtime_pageable != 1 ||
      prop.pageableMemoryAccess != 1) {
    std::fprintf(stderr,
                 "expected pageable memory access == 1, got driver=%d "
                 "runtime=%d prop=%d\n",
                 driver_pageable, runtime_pageable, prop.pageableMemoryAccess);
    return 1;
  }
  if (driver_host_pt != 0) {
    std::fprintf(stderr, "expected host page tables == 0, got %d\n",
                 driver_host_pt);
    return 1;
  }

  long configured_page_size = sysconf(_SC_PAGESIZE);
  size_t page_size = configured_page_size > 0
                         ? static_cast<size_t>(configured_page_size)
                         : 4096;

  // 1. Unregistered anonymous mmap read (NGramTable kind="host" pattern),
  //    then munmap and re-mmap with different values.
  {
    constexpr int kCount = 8;
    const size_t table_bytes = 256 * 1024;
    uint32_t *d_indices = nullptr;
    uint32_t *d_out = nullptr;
    if (!rt_ok(cudaMalloc(&d_indices, kCount * sizeof(uint32_t)),
               "cudaMalloc d_indices") ||
        !rt_ok(cudaMalloc(&d_out, kCount * sizeof(uint32_t)),
               "cudaMalloc d_out")) {
      return 1;
    }
    const uint32_t h_indices[kCount] = {0, 1, 7, 63, 1024, 4095, 16384, 65535};
    if (!rt_ok(cudaMemcpy(d_indices, h_indices, sizeof(h_indices),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy indices")) {
      return 1;
    }

    for (uint32_t round = 1; round <= 2; ++round) {
      void *raw = mmap(nullptr, table_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (raw == MAP_FAILED) {
        std::perror("mmap");
        return 1;
      }
      auto *table = static_cast<uint32_t *>(raw);
      for (uint32_t idx : h_indices) {
        table[idx] = round * 1000000u + idx * 13u + 7u;
      }

      gather_u32<<<1, kCount>>>(table, d_indices, d_out, kCount);
      uint32_t h_out[kCount] = {};
      if (!rt_ok(cudaGetLastError(), "gather_u32 launch") ||
          !rt_ok(cudaDeviceSynchronize(), "gather_u32 sync") ||
          !rt_ok(
              cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost),
              "cudaMemcpy out")) {
        munmap(raw, table_bytes);
        return 1;
      }
      for (int i = 0; i < kCount; ++i) {
        uint32_t expected = round * 1000000u + h_indices[i] * 13u + 7u;
        if (h_out[i] != expected) {
          std::fprintf(stderr, "mmap gather round %u[%d]: got %u expected %u\n",
                       round, i, h_out[i], expected);
          munmap(raw, table_bytes);
          return 1;
        }
      }
      munmap(raw, table_bytes);
    }

    cudaFree(d_indices);
    cudaFree(d_out);
  }

  // 2. Unregistered heap writeback without clobbering sibling bytes on the
  //    same 4 KiB page modified concurrently by CPU.
  {
    auto *heap_buf = static_cast<unsigned char *>(std::malloc(page_size * 2));
    if (heap_buf == nullptr) {
      std::fprintf(stderr, "malloc failed\n");
      return 1;
    }
    std::memset(heap_buf, 0x33, page_size * 2);
    for (int i = 0; i < 16; ++i) {
      heap_buf[64 + i] = static_cast<unsigned char>(10 + i);
    }

    increment_range<<<1, 16>>>(heap_buf, 64, 16);
    if (!rt_ok(cudaGetLastError(), "increment_range launch")) {
      std::free(heap_buf);
      return 1;
    }
    // Modify sibling bytes on the exact same page before sync.
    for (size_t i = 0; i < page_size * 2; ++i) {
      if (i < 64 || i >= 80) {
        heap_buf[i] = 0x77;
      }
    }
    if (!rt_ok(cudaDeviceSynchronize(), "increment_range sync")) {
      std::free(heap_buf);
      return 1;
    }
    for (int i = 0; i < 16; ++i) {
      unsigned char expected = static_cast<unsigned char>(11 + i);
      if (heap_buf[64 + i] != expected) {
        std::fprintf(stderr, "heap writeback[%d]: got %u expected %u\n", i,
                     static_cast<unsigned>(heap_buf[64 + i]),
                     static_cast<unsigned>(expected));
        std::free(heap_buf);
        return 1;
      }
    }
    for (size_t i = 0; i < page_size * 2; ++i) {
      if (i >= 64 && i < 80) {
        continue;
      }
      if (heap_buf[i] != 0x77) {
        std::fprintf(stderr, "heap writeback clobbered byte %zu: got 0x%02x\n",
                     i, static_cast<unsigned>(heap_buf[i]));
        std::free(heap_buf);
        return 1;
      }
    }
    std::free(heap_buf);
  }

  // 3. Read-only mmap passed unregistered to GPU kernel.
  {
    void *ro = mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ro == MAP_FAILED) {
      std::perror("mmap ro");
      return 1;
    }
    auto *table = static_cast<uint32_t *>(ro);
    table[0] = 0x12345678u;
    table[5] = 0x9abcdef0u;
    if (mprotect(ro, page_size, PROT_READ) != 0) {
      std::perror("mprotect PROT_READ");
      munmap(ro, page_size);
      return 1;
    }
    uint32_t *d_indices = nullptr;
    uint32_t *d_out = nullptr;
    uint32_t h_indices[2] = {0, 5};
    uint32_t h_out[2] = {};
    if (!rt_ok(cudaMalloc(&d_indices, sizeof(h_indices)), "malloc ro idx") ||
        !rt_ok(cudaMalloc(&d_out, sizeof(h_out)), "malloc ro out") ||
        !rt_ok(cudaMemcpy(d_indices, h_indices, sizeof(h_indices),
                          cudaMemcpyHostToDevice),
               "copy ro idx")) {
      munmap(ro, page_size);
      return 1;
    }
    gather_u32<<<1, 2>>>(table, d_indices, d_out, 2);
    if (!rt_ok(cudaGetLastError(), "ro gather launch") ||
        !rt_ok(cudaDeviceSynchronize(), "ro gather sync") ||
        !rt_ok(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost),
               "ro gather copy") ||
        h_out[0] != 0x12345678u || h_out[1] != 0x9abcdef0u) {
      std::fprintf(stderr, "ro mmap gather failed: got 0x%x, 0x%x\n", h_out[0],
                   h_out[1]);
      munmap(ro, page_size);
      return 1;
    }
    cudaFree(d_indices);
    cudaFree(d_out);
    munmap(ro, page_size);
  }

  // 4. Multi-stream isolation + chained launches before sync + event sync.
  {
    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev = nullptr;
    if (!rt_ok(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking),
               "create s1") ||
        !rt_ok(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking),
               "create s2") ||
        !rt_ok(cudaEventCreate(&ev), "create event")) {
      return 1;
    }

    auto *val = static_cast<uint32_t *>(std::malloc(sizeof(uint32_t)));
    *val = 5;
    // Two chained kernels on s1 without syncing in between: (5 + 3) * 2 = 16.
    add_const<<<1, 1, 0, s1>>>(val, 3);
    double_value<<<1, 1, 0, s1>>>(val);
    // Syncing unrelated stream s2 must not drop s1's mirror.
    if (!rt_ok(cudaStreamSynchronize(s2), "sync s2") ||
        !rt_ok(cudaEventRecord(ev, s1), "record ev") ||
        !rt_ok(cudaEventSynchronize(ev), "sync ev") || *val != 16) {
      std::fprintf(stderr,
                   "chained/event pageable result: got %u expected 16\n", *val);
      std::free(val);
      return 1;
    }
    if (!rt_ok(cudaStreamSynchronize(s1), "sync s1")) {
      std::free(val);
      return 1;
    }
    std::free(val);
    cudaEventDestroy(ev);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
  }

  // 5. CUDA graph capture and repeated replay with unregistered host memory.
  {
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (!rt_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create graph stream")) {
      return 1;
    }
    void *raw = mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
      std::perror("mmap graph");
      return 1;
    }
    auto *val = static_cast<uint32_t *>(raw);
    *val = 10;

    if (!rt_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "begin capture")) {
      munmap(raw, page_size);
      return 1;
    }
    add_const<<<1, 1, 0, stream>>>(val, 7);
    if (!rt_ok(cudaStreamEndCapture(stream, &graph), "end capture") ||
        !rt_ok(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
               "instantiate graph") ||
        !rt_ok(cudaGraphLaunch(graph_exec, stream), "graph launch 1") ||
        !rt_ok(cudaStreamSynchronize(stream), "graph sync 1") || *val != 17) {
      std::fprintf(stderr, "graph launch 1: got %u expected 17\n", *val);
      munmap(raw, page_size);
      return 1;
    }
    // Mutate on CPU and replay graph: 100 + 7 = 107.
    *val = 100;
    if (!rt_ok(cudaGraphLaunch(graph_exec, stream), "graph launch 2") ||
        !rt_ok(cudaStreamSynchronize(stream), "graph sync 2") || *val != 107) {
      std::fprintf(stderr, "graph launch 2: got %u expected 107\n", *val);
      munmap(raw, page_size);
      return 1;
    }
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    munmap(raw, page_size);
  }

  std::puts("pageable memory access: all checks passed");
  return 0;
}

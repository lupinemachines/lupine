// Kernel arguments passed as structs by value (spans, iterators, descriptors)
// and kernel nodes added explicitly to CUDA graphs can carry mapped, portable,
// or managed pointers without those pointers ever appearing as bare 8-byte
// launch arguments or passing through cudaHostGetDevicePointer.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

struct SpanArg {
  uint32_t *ptr;
  uint32_t value;
  uint32_t count;
};

struct ChainNode {
  ChainNode *next;
  uint32_t *interior;
  uint32_t tag;
  uint32_t payload;
  uint32_t out;
};

__global__ void write_span(SpanArg arg) {
  for (uint32_t i = 0; i < arg.count; ++i) {
    arg.ptr[i] = arg.value + i;
  }
}

__global__ void copy_word(uint32_t *dst, const uint32_t *src) { *dst = *src; }

__global__ void walk_chain(ChainNode *root, ChainNode **slot, int hops,
                           uint32_t addend) {
  ChainNode *cur = slot ? *slot : root;
  uint32_t sum = addend;
  for (int i = 0; i < hops; ++i) {
    sum += cur->tag + (cur->interior ? *cur->interior : 0);
    cur = cur->next;
  }
  cur->out = sum;
}

__global__ void write_word_delayed(uint32_t *dst, uint32_t val,
                                   uint64_t cycles) {
  uint64_t start = clock64();
  while (clock64() - start < cycles) {
  }
  *dst = val;
}

void check(cudaError_t result, const char *what) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(result));
  std::exit(EXIT_FAILURE);
}

} // namespace

int main() {
  int device_count = 0;
  check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (device_count == 0) {
    std::printf("SKIP: no CUDA devices found\n");
    return EXIT_SUCCESS;
  }

  int failures = 0;
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags");

  // 1. Unexposed mapped host pointer embedded in a struct-by-value launch arg.
  uint32_t *mapped = nullptr;
  check(cudaHostAlloc(&mapped, sizeof(uint32_t), cudaHostAllocMapped),
        "cudaHostAlloc(mapped)");
  *mapped = 11;
  write_span<<<1, 1, 0, stream>>>(SpanArg{mapped, 77, 1});
  check(cudaGetLastError(), "write_span(mapped)");
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  uint32_t got_mapped = *static_cast<volatile uint32_t *>(mapped);
  if (got_mapped != 77) {
    std::fprintf(stderr,
                 "FAIL: struct-by-value mapped write: got %u, want 77\n",
                 got_mapped);
    ++failures;
  }
  check(cudaFreeHost(mapped), "cudaFreeHost(mapped)");

  // 2. Managed pointer embedded in a struct-by-value launch arg: touching a
  // disjoint word on the same page before synchronizing must fetch behind the
  // launch rather than flushing pre-launch bytes over the kernel's write.
  uint32_t *managed = nullptr;
  uint32_t *device_out = nullptr;
  check(cudaMallocManaged(&managed, 2 * sizeof(uint32_t)), "cudaMallocManaged");
  check(cudaMalloc(&device_out, sizeof(uint32_t)), "cudaMalloc");
  managed[0] = 11;
  managed[1] = 21;
  write_span<<<1, 1, 0, stream>>>(SpanArg{&managed[0], 88, 1});
  check(cudaGetLastError(), "write_span(managed)");
  managed[1] = 99;
  copy_word<<<1, 1, 0, stream>>>(device_out, &managed[0]);
  check(cudaGetLastError(), "copy_word");
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  uint32_t got_managed_dev = 0;
  check(cudaMemcpy(&got_managed_dev, device_out, sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "cudaMemcpy(device_out)");
  uint32_t got_managed_host = static_cast<volatile uint32_t *>(managed)[0];
  uint32_t got_managed_sib = static_cast<volatile uint32_t *>(managed)[1];
  if (got_managed_dev != 88 || got_managed_host != 88 ||
      got_managed_sib != 99) {
    std::fprintf(stderr,
                 "FAIL: struct-by-value managed write: dev=%u host=%u sib=%u, "
                 "want 88/88/99\n",
                 got_managed_dev, got_managed_host, got_managed_sib);
    ++failures;
  }
  check(cudaFree(device_out), "cudaFree");
  check(cudaFree(managed), "cudaFree(managed)");

  // 3. Explicit graph kernel nodes (AddKernelNode and ExecKernelNodeSetParams)
  // given fresh unexposed mapped host allocations inside a struct argument.
  uint32_t *graph_a = nullptr;
  uint32_t *graph_b = nullptr;
  check(cudaHostAlloc(&graph_a, sizeof(uint32_t), cudaHostAllocMapped),
        "cudaHostAlloc(graph_a)");
  check(cudaHostAlloc(&graph_b, sizeof(uint32_t), cudaHostAllocMapped),
        "cudaHostAlloc(graph_b)");
  *graph_a = 1;
  *graph_b = 2;

  cudaGraph_t graph = nullptr;
  cudaGraphNode_t node = nullptr;
  cudaGraphExec_t exec = nullptr;
  check(cudaGraphCreate(&graph, 0), "cudaGraphCreate");

  SpanArg span_a{graph_a, 55, 1};
  void *node_args_a[] = {&span_a};
  cudaKernelNodeParams node_params{};
  node_params.func = reinterpret_cast<void *>(write_span);
  node_params.gridDim = dim3(1, 1, 1);
  node_params.blockDim = dim3(1, 1, 1);
  node_params.kernelParams = node_args_a;
  check(cudaGraphAddKernelNode(&node, graph, nullptr, 0, &node_params),
        "cudaGraphAddKernelNode");
  check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
        "cudaGraphInstantiate");
  check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch(a)");
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(graph_a)");
  uint32_t got_graph_a = *static_cast<volatile uint32_t *>(graph_a);
  if (got_graph_a != 55) {
    std::fprintf(stderr, "FAIL: graph AddKernelNode mapped write: got %u, want 55\n",
                 got_graph_a);
    ++failures;
  }

  SpanArg span_b{graph_b, 66, 1};
  void *node_args_b[] = {&span_b};
  node_params.kernelParams = node_args_b;
  check(cudaGraphExecKernelNodeSetParams(exec, node, &node_params),
        "cudaGraphExecKernelNodeSetParams");
  check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch(b)");
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(graph_b)");
  uint32_t got_graph_b = *static_cast<volatile uint32_t *>(graph_b);
  if (got_graph_b != 66) {
    std::fprintf(stderr,
                 "FAIL: graph ExecKernelNodeSetParams mapped write: got %u, want 66\n",
                 got_graph_b);
    ++failures;
  }

  check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
  check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  check(cudaFreeHost(graph_b), "cudaFreeHost(graph_b)");
  check(cudaFreeHost(graph_a), "cudaFreeHost(graph_a)");

  // 4. 16-hop cyclic host pointer chain with an interior pointer and back-edge:
  // exercised via by-value arg, pushed HtoD, deferred HtoD, and child swap.
  auto make_chain = [](int hops, uint32_t base_tag,
                       std::vector<ChainNode *> &nodes) {
    nodes.resize(hops, nullptr);
    for (int i = 0; i < hops; ++i) {
      check(cudaHostAlloc(&nodes[i], sizeof(ChainNode), cudaHostAllocMapped),
            "cudaHostAlloc(chain)");
      nodes[i]->tag = base_tag + static_cast<uint32_t>(i);
      nodes[i]->payload = 100u + static_cast<uint32_t>(i);
      nodes[i]->out = 0;
    }
    for (int i = 0; i < hops; ++i) {
      nodes[i]->next = nodes[(i + 1) % hops];
      nodes[i]->interior = &nodes[(i + 1) % hops]->payload;
    }
  };
  auto expect_eq = [&](uint32_t got, uint32_t want, const char *label) {
    if (got != want) {
      std::fprintf(stderr, "FAIL: %s: got %u, want %u\n", label, got, want);
      ++failures;
    }
  };
  constexpr int kHops = 16;
  auto chain_sum = [&](uint32_t base_tag, uint32_t addend) {
    uint32_t sum = addend;
    for (int i = 0; i < kHops; ++i) {
      sum += (base_tag + static_cast<uint32_t>(i)) +
             (100u + static_cast<uint32_t>((i + 1) % kHops));
    }
    return sum;
  };

  // 4a. By-value kernel arg directly to a fresh 16-hop cyclic chain.
  std::vector<ChainNode *> c1;
  make_chain(kHops, 1, c1);
  walk_chain<<<1, 1, 0, stream>>>(c1[0], nullptr, kHops, 7);
  check(cudaStreamSynchronize(stream), "sync(4a)");
  expect_eq(static_cast<volatile ChainNode *>(c1[0])->out, chain_sum(1, 7),
            "16-hop by-value cyclic chain");
  for (ChainNode *n : c1)
    check(cudaFreeHost(n), "cudaFreeHost(4a)");

  // 4b. Device slot populated via pushed HtoD, then child swapped on host.
  std::vector<ChainNode *> c2;
  make_chain(kHops, 20, c2);
  ChainNode **d_slot = nullptr;
  check(cudaMalloc(&d_slot, sizeof(ChainNode *)), "cudaMalloc(d_slot)");
  check(cudaMemcpy(d_slot, &c2[0], sizeof(ChainNode *), cudaMemcpyHostToDevice),
        "cudaMemcpy(pushed HtoD)");
  walk_chain<<<1, 1, 0, stream>>>(nullptr, d_slot, kHops, 3);
  check(cudaStreamSynchronize(stream), "sync(4b)");
  expect_eq(static_cast<volatile ChainNode *>(c2[0])->out, chain_sum(20, 3),
            "16-hop pushed HtoD cyclic chain");

  ChainNode *fresh_child = nullptr;
  check(cudaHostAlloc(&fresh_child, sizeof(ChainNode), cudaHostAllocMapped),
        "cudaHostAlloc(fresh_child)");
  *fresh_child = {c2[1], &c2[1]->payload, 500, 700, 0};
  c2[0]->next = fresh_child;
  c2[0]->interior = &fresh_child->payload;
  walk_chain<<<1, 1, 0, stream>>>(nullptr, d_slot, 2, 11);
  check(cudaStreamSynchronize(stream), "sync(4b-swap)");
  expect_eq(static_cast<volatile ChainNode *>(c2[1])->out,
            11u + c2[0]->tag + 700u + 500u + c2[1]->payload,
            "child replacement through already-exposed slot");
  check(cudaFreeHost(fresh_child), "cudaFreeHost(fresh_child)");
  for (ChainNode *n : c2)
    check(cudaFreeHost(n), "cudaFreeHost(4b)");

  // 4c. Deferred HtoD (unexposed pinned source pulled via host-read callback)
  // populating a device slot with a fresh 16-hop chain.
  std::vector<ChainNode *> c3;
  make_chain(kHops, 40, c3);
  ChainNode **pinned_src = nullptr;
  check(cudaMallocHost(&pinned_src, sizeof(ChainNode *)),
        "cudaMallocHost(pinned_src)");
  *pinned_src = c3[0];
  check(cudaMemcpyAsync(d_slot, pinned_src, sizeof(ChainNode *),
                        cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(deferred HtoD)");
  walk_chain<<<1, 1, 0, stream>>>(nullptr, d_slot, kHops, 5);
  check(cudaStreamSynchronize(stream), "sync(4c)");
  expect_eq(static_cast<volatile ChainNode *>(c3[0])->out, chain_sum(40, 5),
            "16-hop deferred HtoD cyclic chain");
  check(cudaFreeHost(pinned_src), "cudaFreeHost(pinned_src)");
  for (ChainNode *n : c3)
    check(cudaFreeHost(n), "cudaFreeHost(4c)");

  // 4d. Graph memcpy node copying an unexposed host pointer into a device slot.
  std::vector<ChainNode *> c4;
  make_chain(kHops, 60, c4);
  cudaGraph_t mgraph = nullptr;
  cudaGraphNode_t mnode = nullptr;
  cudaGraphExec_t mexec = nullptr;
  check(cudaGraphCreate(&mgraph, 0), "cudaGraphCreate(memcpy)");
  check(cudaGraphAddMemcpyNode1D(&mnode, mgraph, nullptr, 0, d_slot, &c4[0],
                                 sizeof(ChainNode *), cudaMemcpyHostToDevice),
        "cudaGraphAddMemcpyNode1D");
  check(cudaGraphInstantiate(&mexec, mgraph, nullptr, nullptr, 0),
        "cudaGraphInstantiate(memcpy)");
  check(cudaGraphLaunch(mexec, stream), "cudaGraphLaunch(memcpy)");
  walk_chain<<<1, 1, 0, stream>>>(nullptr, d_slot, kHops, 9);
  check(cudaStreamSynchronize(stream), "sync(4d)");
  expect_eq(static_cast<volatile ChainNode *>(c4[0])->out, chain_sum(60, 9),
            "graph memcpy node nested host chain");
  check(cudaGraphExecDestroy(mexec), "cudaGraphExecDestroy(memcpy)");
  check(cudaGraphDestroy(mgraph), "cudaGraphDestroy(memcpy)");
  check(cudaFree(d_slot), "cudaFree(d_slot)");
  for (ChainNode *n : c4)
    check(cudaFreeHost(n), "cudaFreeHost(4d)");

  // 5. Partial async DtoH issued before exposure: exposing the destination
  // while the DtoH is in flight must preserve both the DtoH word and a
  // subsequent host write to a sibling word on the same page.
  uint32_t *d_src = nullptr;
  uint32_t *race_host = nullptr;
  check(cudaMalloc(&d_src, sizeof(uint32_t)), "cudaMalloc(d_src)");
  check(cudaHostAlloc(&race_host, 4096, cudaHostAllocMapped),
        "cudaHostAlloc(race_host)");
  race_host[0] = 0x11111111u;
  race_host[1] = 0x22222222u;
  write_word_delayed<<<1, 1, 0, stream>>>(d_src, 0xabcdef01u, 200000);
  check(cudaMemcpyAsync(&race_host[0], d_src, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync(pre-expose partial DtoH)");
  // Expose race_host while the unmirrored DtoH is still in flight.
  void *race_dev = nullptr;
  check(cudaHostGetDevicePointer(&race_dev, race_host, 0),
        "cudaHostGetDevicePointer(race_host)");
  check(cudaStreamSynchronize(stream), "sync(race stream)");
  race_host[1] = 0x44444444u;
  expect_eq(static_cast<volatile uint32_t *>(race_host)[0], 0xabcdef01u,
            "partial DtoH before exposure preserved");
  expect_eq(static_cast<volatile uint32_t *>(race_host)[1], 0x44444444u,
            "sibling write after partial DtoH preserved");
  copy_word<<<1, 1, 0, stream>>>(d_src, &race_host[0]);
  uint32_t roundtrip = 0;
  check(cudaMemcpyAsync(&roundtrip, d_src, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync(roundtrip)");
  check(cudaStreamSynchronize(stream), "sync(roundtrip)");
  expect_eq(roundtrip, 0xabcdef01u, "partial DtoH flushed to server backing");
  check(cudaFreeHost(race_host), "cudaFreeHost(race_host)");
  check(cudaFree(d_src), "cudaFree(d_src)");
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: %d sub-cases failed\n", failures);
    return EXIT_FAILURE;
  }
  std::printf("PASS: struct-by-value and graph kernel node pointers prepared\n");
  return EXIT_SUCCESS;
}

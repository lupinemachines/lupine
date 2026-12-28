// Verifies cuGetProcAddress / dlsym per-thread default stream (PTDS) contracts
// on the client shim without requiring a GPU or server.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <initializer_list>

namespace {

constexpr int kCudaSuccess = 0;
constexpr int kCudaErrorInvalidValue = 1;
constexpr int kCudaErrorNotFound = 500;

constexpr uint64_t kFlagLegacy = 1ULL << 0;
constexpr uint64_t kFlagPerThread = 1ULL << 1;

constexpr int kStatusSuccess = 0;
constexpr int kStatusSymbolNotFound = 1;
constexpr int kStatusVersionNotSufficient = 2;

using ProcV1 = int (*)(const char *, void **, int, uint64_t);
using ProcV2 = int (*)(const char *, void **, int, uint64_t, int *);

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond);  \
      return 1;                                                                \
    }                                                                          \
  } while (0)

} // namespace

int main(int argc, char **argv) {
  void *client = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : nullptr;
  if (client == nullptr) {
    std::fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }

  auto proc_v1 = reinterpret_cast<ProcV1>(dlsym(client, "cuGetProcAddress"));
  auto proc_v2 = reinterpret_cast<ProcV2>(dlsym(client, "cuGetProcAddress_v2"));
  REQUIRE(proc_v1 != nullptr);
  REQUIRE(proc_v2 != nullptr);

  // Unknown flags and null arguments return CUDA_ERROR_INVALID_VALUE.
  void *fn = reinterpret_cast<void *>(0x1234);
  int status = -1;
  REQUIRE(proc_v2("cuStreamSynchronize", &fn, 7000, 8, &status) ==
          kCudaErrorInvalidValue);
  REQUIRE(proc_v2(nullptr, &fn, 7000, 0, &status) == kCudaErrorInvalidValue);
  REQUIRE(proc_v2("cuStreamSynchronize", nullptr, 7000, 0, &status) ==
          kCudaErrorInvalidValue);

  // Explicit _ptsz / _ptds suffixes are rejected by cuGetProcAddress (matching
  // native CUDA), while dlsym exports them directly.
  for (const char *suffixed :
       {"cuStreamSynchronize_ptsz", "cuMemcpy_ptds",
        "cuStreamUpdateCaptureDependencies_ptsz", "cuMemPrefetchAsync_ptsz"}) {
    REQUIRE(dlsym(client, suffixed) != nullptr);
    fn = reinterpret_cast<void *>(0x1234);
    status = -1;
    REQUIRE(proc_v2(suffixed, &fn, 13010, 0, &status) == kCudaSuccess);
    REQUIRE(fn == nullptr && status == kStatusSymbolNotFound);
    REQUIRE(proc_v2(suffixed, &fn, 13010, kFlagPerThread, &status) ==
            kCudaSuccess);
    REQUIRE(fn == nullptr && status == kStatusSymbolNotFound);
    void *sentinel = reinterpret_cast<void *>(0x5678);
    fn = sentinel;
    REQUIRE(proc_v1(suffixed, &fn, 13010, 0) == kCudaErrorNotFound);
    REQUIRE(fn == sentinel);
  }

  // Version < 7000 with PTDS reports VERSION_NOT_SUFFICIENT (v2) / NOT_FOUND
  // (v1, leaving *pfn untouched) for per-thread-capable symbols, while
  // non-stream symbols like cuInit still succeed.
  for (const char *sym :
       {"cuStreamSynchronize", "cuMemsetD32", "cuStreamBeginCapture"}) {
    fn = reinterpret_cast<void *>(0xdeadbeef);
    status = -1;
    REQUIRE(proc_v2(sym, &fn, 3020, kFlagPerThread, &status) == kCudaSuccess);
    REQUIRE(fn == nullptr);
    REQUIRE(status == kStatusVersionNotSufficient);

    void *sentinel = reinterpret_cast<void *>(0x5678);
    fn = sentinel;
    REQUIRE(proc_v1(sym, &fn, 3020, kFlagPerThread) == kCudaErrorNotFound);
    REQUIRE(fn == sentinel);
  }

  // Per-entry minimum versions apply to both legacy and PTDS queries.
  struct MinVerCase {
    const char *sym;
    int below;
  };
  for (const auto &mv : {MinVerCase{"cuStreamGetCtx", 9010},
                         MinVerCase{"cuStreamBeginCapture", 9020},
                         MinVerCase{"cuLaunchHostFunc", 9020},
                         MinVerCase{"cuLaunchKernelEx", 11050},
                         MinVerCase{"cuStreamGetId", 11080},
                         MinVerCase{"cuGraphInstantiateWithParams", 11080}}) {
    for (uint64_t flag : {kFlagLegacy, kFlagPerThread}) {
      fn = reinterpret_cast<void *>(0xdeadbeef);
      status = -1;
      REQUIRE(proc_v2(mv.sym, &fn, mv.below, flag, &status) == kCudaSuccess);
      REQUIRE(fn == nullptr && status == kStatusVersionNotSufficient);
    }
  }

  fn = nullptr;
  status = -1;
  REQUIRE(proc_v2("cuInit", &fn, 3020, kFlagPerThread, &status) ==
          kCudaSuccess);
  REQUIRE(fn != nullptr && status == kStatusSuccess);

  // Combined LEGACY | PTDS prefers PTDS.
  void *ptds_sync = nullptr;
  void *both_sync = nullptr;
  REQUIRE(proc_v2("cuStreamSynchronize", &ptds_sync, 7000, kFlagPerThread,
                  &status) == kCudaSuccess);
  REQUIRE(status == kStatusSuccess && ptds_sync != nullptr);
  REQUIRE(proc_v2("cuStreamSynchronize", &both_sync, 7000,
                  kFlagLegacy | kFlagPerThread, &status) == kCudaSuccess);
  REQUIRE(both_sync == ptds_sync);

  // Verify legacy vs PTDS resolution and exported _ptsz / _ptds symbols.
  struct Case {
    const char *query;
    int version;
    const char *expected_ptds_symbol;
  };
  const Case cases[] = {
      {"cuStreamGetCtx", 10000, "cuStreamGetCtx_ptsz"},
      {"cuStreamBeginCapture", 10000, "cuStreamBeginCapture_ptsz"},
      {"cuStreamBeginCapture", 10010, "cuStreamBeginCapture_v2_ptsz"},
      {"cuStreamGetCaptureInfo", 10010, "cuStreamGetCaptureInfo_ptsz"},
      {"cuStreamGetCaptureInfo", 11030, "cuStreamGetCaptureInfo_v2_ptsz"},
      {"cuStreamGetCaptureInfo", 12030, "cuStreamGetCaptureInfo_v3_ptsz"},
      {"cuStreamUpdateCaptureDependencies", 11030,
       "cuStreamUpdateCaptureDependencies_ptsz"},
      {"cuStreamUpdateCaptureDependencies", 12030,
       "cuStreamUpdateCaptureDependencies_v2_ptsz"},
      {"cuMemPrefetchAsync", 11000, "cuMemPrefetchAsync_ptsz"},
      {"cuStreamAddCallback", 7000, "cuStreamAddCallback_ptsz"},
      {"cuLaunchHostFunc", 10000, "cuLaunchHostFunc_ptsz"},
      {"cuLaunchHostFunc", 13010, "cuLaunchHostFunc_v2_ptsz"},
      {"cuLaunchKernelEx", 11060, "cuLaunchKernelEx_ptsz"},
      {"cuStreamGetId", 12000, "cuStreamGetId_ptsz"},
      {"cuGraphInstantiateWithParams", 12000,
       "cuGraphInstantiateWithParams_ptsz"},
      {"cuStreamBeginCaptureToGraph", 12030,
       "cuStreamBeginCaptureToGraph_ptsz"},
      {"cuGraphicsMapResources", 7000, "cuGraphicsMapResources_ptsz"},
      {"cuGraphicsUnmapResources", 7000, "cuGraphicsUnmapResources_ptsz"},
      {"cuMemcpy", 7000, "cuMemcpy_ptds"},
      {"cuMemcpyAsync", 7000, "cuMemcpyAsync_ptsz"},
      {"cuMemcpyHtoD", 7000, "cuMemcpyHtoD_v2_ptds"},
      {"cuMemcpyDtoH", 7000, "cuMemcpyDtoH_v2_ptds"},
      {"cuMemcpyDtoD", 7000, "cuMemcpyDtoD_v2_ptds"},
      {"cuMemcpyDtoHAsync", 7000, "cuMemcpyDtoHAsync_v2_ptsz"},
      {"cuMemcpy2D", 7000, "cuMemcpy2D_v2_ptds"},
      {"cuMemcpy2DUnaligned", 7000, "cuMemcpy2DUnaligned_v2_ptds"},
      {"cuMemcpy3D", 7000, "cuMemcpy3D_v2_ptds"},
      {"cuMemcpyAtoA", 7000, "cuMemcpyAtoA_v2_ptds"},
      {"cuMemcpyAtoD", 7000, "cuMemcpyAtoD_v2_ptds"},
      {"cuMemcpyDtoA", 7000, "cuMemcpyDtoA_v2_ptds"},
      {"cuMemsetD8", 7000, "cuMemsetD8_v2_ptds"},
      {"cuMemsetD16", 7000, "cuMemsetD16_v2_ptds"},
      {"cuMemsetD32", 7000, "cuMemsetD32_v2_ptds"},
      {"cuStreamCopyAttributes", 11000, "cuStreamCopyAttributes_ptsz"},
  };
  for (const auto &c : cases) {
    void *legacy_fn = nullptr;
    void *ptds_fn = nullptr;
    void *exported = dlsym(client, c.expected_ptds_symbol);
    REQUIRE(exported != nullptr);
    REQUIRE(proc_v2(c.query, &legacy_fn, c.version, kFlagLegacy, &status) ==
            kCudaSuccess);
    REQUIRE(status == kStatusSuccess && legacy_fn != nullptr);
    REQUIRE(proc_v2(c.query, &ptds_fn, c.version, kFlagPerThread, &status) ==
            kCudaSuccess);
    REQUIRE(status == kStatusSuccess && ptds_fn != nullptr);
    if (ptds_fn != exported || ptds_fn == legacy_fn) {
      std::fprintf(stderr,
                   "mismatch for %s@%d: legacy=%p ptds=%p exported(%s)=%p\n",
                   c.query, c.version, legacy_fn, ptds_fn,
                   c.expected_ptds_symbol, exported);
      return 1;
    }
  }

  if (void *prefetch_v2_ptsz = dlsym(client, "cuMemPrefetchAsync_v2_ptsz")) {
    fn = nullptr;
    REQUIRE(proc_v2("cuMemPrefetchAsync", &fn, 12020, kFlagPerThread,
                    &status) == kCudaSuccess);
    REQUIRE(fn == prefetch_v2_ptsz);
  }
  if (void *get_ctx_v2_ptsz = dlsym(client, "cuStreamGetCtx_v2_ptsz")) {
    fn = nullptr;
    REQUIRE(proc_v2("cuStreamGetCtx", &fn, 12050, kFlagPerThread, &status) ==
            kCudaSuccess);
    REQUIRE(fn == get_ctx_v2_ptsz);
  }

  std::puts("PASS: PTDS cuGetProcAddress and symbol export checks");
  return 0;
}

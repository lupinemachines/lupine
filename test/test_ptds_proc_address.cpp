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
      {"cuLaunchKernelEx", 12000, "cuLaunchKernelEx_ptsz"},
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
      {"cuMemcpyDtoHAsync", 7000, "cuMemcpyDtoHAsync_v2_ptsz"},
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

  // Explicitly querying versioned *_ptsz names returns the right ABI variant.
  void *upd_v2_ptsz =
      dlsym(client, "cuStreamUpdateCaptureDependencies_v2_ptsz");
  REQUIRE(upd_v2_ptsz != nullptr);
  fn = nullptr;
  REQUIRE(proc_v2("cuStreamUpdateCaptureDependencies_ptsz", &fn, 12030, 0,
                  &status) == kCudaSuccess);
  REQUIRE(fn == upd_v2_ptsz);

  if (void *prefetch_v2_ptsz = dlsym(client, "cuMemPrefetchAsync_v2_ptsz")) {
    fn = nullptr;
    REQUIRE(proc_v2("cuMemPrefetchAsync", &fn, 12020, kFlagPerThread,
                    &status) == kCudaSuccess);
    REQUIRE(fn == prefetch_v2_ptsz);
    fn = nullptr;
    REQUIRE(proc_v2("cuMemPrefetchAsync_ptsz", &fn, 12020, 0, &status) ==
            kCudaSuccess);
    REQUIRE(fn == prefetch_v2_ptsz);
  }

  std::puts("PASS: PTDS cuGetProcAddress and symbol export checks");
  return 0;
}

// Regression test for cuGetExportTable (issue #740):
//  - UUID f8cff95121468b4eb9e2fb469e7c0dd9 (CUDA error-logging export table)
//    is served locally with 3 slots (size + 2 void no-op handlers) and zero
//    RPC.
//  - Invalid/unknown UUIDs fail cleanly without hanging.
//  - On Windows, calling cuGetExportTable during DllMain (OS loader lock)
//    answers known tables locally and skips remote metadata RPC for unknown
//    tables instead of deadlocking.
#include "test_platform.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace {

struct test_cu_uuid {
  unsigned char bytes[16];
};

using cu_get_export_table_fn = int (*)(const void **, const test_cu_uuid *);
using error_log_vprintf_fn = void (*)(const char *, int, const char *, va_list);
using error_log_set_override_fn = void (*)(int);

constexpr int kCudaSuccess = 0;
constexpr int kCudaErrorInvalidValue = 1;

constexpr test_cu_uuid kErrorLogUuid = {{0xf8, 0xcf, 0xf9, 0x51, 0x21, 0x46,
                                         0x8b, 0x4e, 0xb9, 0xe2, 0xfb, 0x46,
                                         0x9e, 0x7c, 0x0d, 0xd9}};

constexpr test_cu_uuid kUnknownUuid = {{0xde, 0xad, 0xbe, 0xef, 0x01, 0x23,
                                        0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                                        0xfe, 0xdc, 0xba, 0x98}};

void invoke_log_slot(error_log_vprintf_fn fn, const char *fmt, ...) {
  va_list args;
  va_start(args, fmt);
  fn("CUDA", 0, fmt, args);
  va_end(args);
}

int fail(const char *message) {
  std::fprintf(stderr, "export_table_test FAIL: %s\n", message);
  return 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    return fail("expected path to lupine_cuda_client shared library");
  }
  lupine_test_unsetenv("LUPINE_SERVER");
  lupine_test_unsetenv("LUPINE_CONNECTION_LIBRARY");
  lupine_test_unsetenv("LUPINE_REAL_LIBCUDA");

#ifdef _WIN32
  HMODULE client = LoadLibraryA(argv[1]);
  if (client == nullptr) {
    return fail("LoadLibraryA(lupine_cuda_client) failed");
  }
  auto get_export_table = reinterpret_cast<cu_get_export_table_fn>(
      GetProcAddress(client, "cuGetExportTable"));
#else
  void *client = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (client == nullptr) {
    std::fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  auto get_export_table = reinterpret_cast<cu_get_export_table_fn>(
      dlsym(client, "cuGetExportTable"));
#endif
  if (get_export_table == nullptr) {
    return fail("cuGetExportTable symbol missing");
  }

  // Known CUDA error-logging export table (f8cff95121468b4eb9e2fb469e7c0dd9)
  // must resolve locally with zero RPC and expose 3 valid slots.
  const void *table = nullptr;
  if (get_export_table(&table, &kErrorLogUuid) != kCudaSuccess ||
      table == nullptr) {
    return fail("error-logging export table f8cff951... did not succeed");
  }
  const auto *slots = static_cast<const void *const *>(table);
  if (reinterpret_cast<uintptr_t>(slots[0]) != 3 * sizeof(void *)) {
    return fail("error-logging export table size is not 3 pointers");
  }
  if (slots[1] == nullptr || slots[2] == nullptr) {
    return fail("error-logging export table slots[1..2] must be non-null");
  }
  invoke_log_slot(
      reinterpret_cast<error_log_vprintf_fn>(const_cast<void *>(slots[1])),
      "test message %d", 740);
  reinterpret_cast<error_log_set_override_fn>(const_cast<void *>(slots[2]))(0);
  reinterpret_cast<error_log_set_override_fn>(const_cast<void *>(slots[2]))(1);

  // Null argument checks.
  if (get_export_table(nullptr, &kErrorLogUuid) != kCudaErrorInvalidValue) {
    return fail("null ppExportTable must fail with CUDA_ERROR_INVALID_VALUE");
  }
  table = reinterpret_cast<const void *>(static_cast<uintptr_t>(1));
  if (get_export_table(&table, nullptr) != kCudaErrorInvalidValue ||
      table != nullptr) {
    return fail("null pExportTableId must clear output and fail");
  }

  // Unknown UUID without a server must fail cleanly without hanging.
  table = reinterpret_cast<const void *>(static_cast<uintptr_t>(1));
  if (get_export_table(&table, &kUnknownUuid) != kCudaErrorInvalidValue ||
      table != nullptr) {
    return fail("unknown UUID without server must fail cleanly");
  }

#ifdef _WIN32
  if (argc >= 3) {
    // Point LUPINE_SERVER at a live silent TCP listener so any attempted
    // rpc_open() inside DllMain would deadlock on worker-thread creation.
    WSADATA wsa = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      return fail("WSAStartup failed");
    }
    SOCKET listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener == INVALID_SOCKET) {
      return fail("socket failed");
    }
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    int addr_len = sizeof(addr);
    if (bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) !=
            0 ||
        listen(listener, 4) != 0 ||
        getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &addr_len) !=
            0) {
      closesocket(listener);
      return fail("failed to bind loopback listener");
    }
    char endpoint[64];
    std::snprintf(endpoint, sizeof(endpoint), "127.0.0.1:%u",
                  static_cast<unsigned>(ntohs(addr.sin_port)));
    lupine_test_setenv("LUPINE_SERVER", endpoint);
    lupine_test_setenv("LUPINE_TEST_NVCUDA_PATH", argv[1]);

    HMODULE helper = LoadLibraryA(argv[2]);
    closesocket(listener);
    if (helper == nullptr) {
      return fail("DllMain export-table helper failed or rejected attach");
    }
    FreeLibrary(helper);
  }
#endif

  std::printf("export_table_test: PASS\n");
  return 0;
}

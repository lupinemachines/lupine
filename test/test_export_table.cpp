// Regression test for cuGetExportTable (issue #740):
//  - UUID f8cff95121468b4eb9e2fb469e7c0dd9 (CUDA error-logging export table)
//    is served locally with 3 slots (size + 2 no-op handlers) and zero RPC.
//  - Invalid/unknown UUIDs fail cleanly without hanging.
//  - On Windows, calling cuGetExportTable during DllMain (OS loader lock)
//    answers known tables locally and skips opening the transport for unknown
//    tables instead of deadlocking (tested in a fresh child process so /MT
//    static-CRT nvcuda.dll observes LUPINE_SERVER from process startup).
#include "test_platform.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

bool check_error_log_table(cu_get_export_table_fn get_export_table) {
  const void *table = nullptr;
  if (get_export_table(&table, &kErrorLogUuid) != kCudaSuccess ||
      table == nullptr) {
    return false;
  }
  const auto *slots = static_cast<const void *const *>(table);
  return reinterpret_cast<uintptr_t>(slots[0]) == 3 * sizeof(void *) &&
         slots[1] != nullptr && slots[2] != nullptr;
}

} // namespace

#ifdef LUPINE_EXPORT_TABLE_DLLMAIN_HELPER

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID) {
  if (reason != DLL_PROCESS_ATTACH) {
    return TRUE;
  }
  const char *path = std::getenv("LUPINE_TEST_NVCUDA_PATH");
  HMODULE nvcuda = path != nullptr ? GetModuleHandleA(path) : nullptr;
  auto get_export_table = nvcuda != nullptr
                              ? reinterpret_cast<cu_get_export_table_fn>(
                                    GetProcAddress(nvcuda, "cuGetExportTable"))
                              : nullptr;
  if (get_export_table == nullptr || !check_error_log_table(get_export_table)) {
    return FALSE;
  }
  // With LUPINE_SERVER set in the child process's startup env, an unknown UUID
  // must NOT open the RPC transport under the Windows OS loader lock.
  const void *table = reinterpret_cast<const void *>(static_cast<uintptr_t>(1));
  return get_export_table(&table, &kUnknownUuid) == kCudaErrorInvalidValue &&
         table == nullptr;
}

#else

namespace {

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

#ifdef _WIN32
int run_dllmain_child(const char *nvcuda_path, const char *helper_path) {
  HMODULE client = LoadLibraryA(nvcuda_path);
  if (client == nullptr) {
    return fail("child LoadLibraryA(nvcuda.dll) failed");
  }
  HMODULE helper = LoadLibraryA(helper_path);
  if (helper == nullptr) {
    return fail("child DllMain export-table helper rejected attach");
  }
  FreeLibrary(helper);
  return 0;
}

int test_windows_dllmain(const char *self_path, const char *nvcuda_path,
                         const char *helper_path) {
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
  int addr_len = sizeof(addr);
  if (bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
      listen(listener, 4) != 0 ||
      getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &addr_len) !=
          0) {
    closesocket(listener);
    return fail("failed to bind loopback listener");
  }
  char endpoint[64];
  std::snprintf(endpoint, sizeof(endpoint), "127.0.0.1:%u",
                static_cast<unsigned>(ntohs(addr.sin_port)));
  // Set via Win32 env before spawning a fresh child so /MT nvcuda.dll sees
  // LUPINE_SERVER in its own CRT environment snapshot on LoadLibraryA.
  SetEnvironmentVariableA("LUPINE_SERVER", endpoint);
  SetEnvironmentVariableA("LUPINE_TEST_NVCUDA_PATH", nvcuda_path);

  char cmd[4096];
  std::snprintf(cmd, sizeof(cmd), "\"%s\" --dllmain \"%s\" \"%s\"", self_path,
                nvcuda_path, helper_path);
  STARTUPINFOA si = {};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi = {};
  if (!CreateProcessA(nullptr, cmd, nullptr, nullptr, FALSE, 0, nullptr,
                      nullptr, &si, &pi)) {
    closesocket(listener);
    return fail("CreateProcessA for DllMain child failed");
  }
  DWORD wait = WaitForSingleObject(pi.hProcess, 5000);
  DWORD exit_code = 1;
  if (wait != WAIT_OBJECT_0) {
    TerminateProcess(pi.hProcess, 1);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    closesocket(listener);
    return fail("DllMain child timed out (loader-lock deadlock)");
  }
  GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);

  fd_set rfds;
  FD_ZERO(&rfds);
  FD_SET(listener, &rfds);
  timeval tv = {0, 0};
  int dialed = select(0, &rfds, nullptr, nullptr, &tv);
  closesocket(listener);
  if (exit_code != 0) {
    return fail("DllMain child returned non-zero exit status");
  }
  if (dialed > 0) {
    return fail("cuGetExportTable dialed LUPINE_SERVER inside DllMain");
  }
  return 0;
}
#endif

} // namespace

int main(int argc, char **argv) {
#ifdef _WIN32
  if (argc == 4 && std::strcmp(argv[1], "--dllmain") == 0) {
    return run_dllmain_child(argv[2], argv[3]);
  }
#endif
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

  if (!check_error_log_table(get_export_table)) {
    return fail("error-logging export table f8cff951... check failed");
  }
  const void *table = nullptr;
  get_export_table(&table, &kErrorLogUuid);
  const auto *slots = static_cast<const void *const *>(table);
  invoke_log_slot(
      reinterpret_cast<error_log_vprintf_fn>(const_cast<void *>(slots[1])),
      "test message %d", 740);
  reinterpret_cast<error_log_set_override_fn>(const_cast<void *>(slots[2]))(0);
  reinterpret_cast<error_log_set_override_fn>(const_cast<void *>(slots[2]))(1);

  if (get_export_table(nullptr, &kErrorLogUuid) != kCudaErrorInvalidValue) {
    return fail("null ppExportTable must fail with CUDA_ERROR_INVALID_VALUE");
  }
  table = reinterpret_cast<const void *>(static_cast<uintptr_t>(1));
  if (get_export_table(&table, nullptr) != kCudaErrorInvalidValue ||
      table != nullptr) {
    return fail("null pExportTableId must clear output and fail");
  }
  table = reinterpret_cast<const void *>(static_cast<uintptr_t>(1));
  if (get_export_table(&table, &kUnknownUuid) != kCudaErrorInvalidValue ||
      table != nullptr) {
    return fail("unknown UUID without server must fail cleanly");
  }

#ifdef _WIN32
  if (argc >= 3 && test_windows_dllmain(argv[0], argv[1], argv[2]) != 0) {
    return 1;
  }
#endif

  std::printf("export_table_test: PASS\n");
  return 0;
}

#endif

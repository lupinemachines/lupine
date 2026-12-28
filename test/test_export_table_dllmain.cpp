#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cstdint>
#include <cstdlib>

namespace {

struct test_cu_uuid {
  unsigned char bytes[16];
};

using cu_get_export_table_fn = int (*)(const void **, const test_cu_uuid *);

constexpr int kCudaSuccess = 0;
constexpr int kCudaErrorInvalidValue = 1;

constexpr test_cu_uuid kErrorLogUuid = {{0xf8, 0xcf, 0xf9, 0x51, 0x21, 0x46,
                                         0x8b, 0x4e, 0xb9, 0xe2, 0xfb, 0x46,
                                         0x9e, 0x7c, 0x0d, 0xd9}};

constexpr test_cu_uuid kUnknownUuid = {{0xde, 0xad, 0xbe, 0xef, 0x01, 0x23,
                                        0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
                                        0xfe, 0xdc, 0xba, 0x98}};

} // namespace

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID) {
  if (reason != DLL_PROCESS_ATTACH) {
    return TRUE;
  }
  const char *path = std::getenv("LUPINE_TEST_NVCUDA_PATH");
  if (path == nullptr || path[0] == '\0') {
    return FALSE;
  }
  HMODULE nvcuda = GetModuleHandleA(path);
  if (nvcuda == nullptr) {
    return FALSE;
  }
  auto get_export_table = reinterpret_cast<cu_get_export_table_fn>(
      GetProcAddress(nvcuda, "cuGetExportTable"));
  if (get_export_table == nullptr) {
    return FALSE;
  }

  const void *table = nullptr;
  if (get_export_table(&table, &kErrorLogUuid) != kCudaSuccess ||
      table == nullptr) {
    return FALSE;
  }
  const auto *slots = static_cast<const void *const *>(table);
  if (reinterpret_cast<uintptr_t>(slots[0]) != 3 * sizeof(void *) ||
      slots[1] == nullptr || slots[2] == nullptr) {
    return FALSE;
  }

  // With LUPINE_SERVER set, an unknown UUID must NOT attempt rpc_open() under
  // the OS loader lock.
  table = reinterpret_cast<const void *>(static_cast<uintptr_t>(1));
  if (get_export_table(&table, &kUnknownUuid) != kCudaErrorInvalidValue ||
      table != nullptr) {
    return FALSE;
  }
  return TRUE;
}

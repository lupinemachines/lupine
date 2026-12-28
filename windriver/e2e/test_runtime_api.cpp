// Windows CUDA Runtime API end-to-end validation workload.
// Verifies that an unmodified CUDA Runtime API application loads Lupine's
// nvcuda.dll (without a Lupine launcher or preload), enumerates the remote
// Linux GPU, allocates/copies/memsets device memory, and reports exact loaded
// module paths.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

std::string loaded_module_path(const wchar_t *name) {
#ifdef _WIN32
  HMODULE mod = GetModuleHandleW(name);
  if (mod == nullptr) {
    return "<not-loaded>";
  }
  wchar_t buf[MAX_PATH] = {};
  if (GetModuleFileNameW(mod, buf, MAX_PATH) == 0) {
    return "<unknown>";
  }
  int len =
      WideCharToMultiByte(CP_UTF8, 0, buf, -1, nullptr, 0, nullptr, nullptr);
  if (len <= 1) {
    return {};
  }
  std::string out(static_cast<size_t>(len - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, buf, -1, out.data(), len - 1, nullptr,
                      nullptr);
  return out;
#else
  (void)name;
  return "<non-windows>";
#endif
}

} // namespace

int main(int argc, char **argv) {
#ifndef _WIN32
  (void)argc;
  (void)argv;
  std::cerr << "test_runtime_api is a Windows CUDA Runtime API validator.\n";
  return 1;
#else
  std::wstring cudart_path = L"cudart64_12.dll";
  std::string expected_dll_substr;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--cudart" && i + 1 < argc) {
      std::string next(argv[++i]);
      cudart_path.assign(next.begin(), next.end());
    } else if (arg == "--dll-dir" && i + 1 < argc) {
      std::string next(argv[++i]);
      std::wstring wdir(next.begin(), next.end());
      SetDllDirectoryW(wdir.c_str());
      // cudart64_*.dll uses LOAD_LIBRARY_SEARCH_SYSTEM32 for nvcuda.dll; in
      // isolated/side-by-side mode (when --dll-dir is passed to avoid mutating
      // System32), load nvcuda.dll from --dll-dir so cudart resolves it.
      LoadLibraryW((wdir + L"\\nvcuda.dll").c_str());
    } else if (arg == "--expect-nvcuda-substr" && i + 1 < argc) {
      expected_dll_substr = argv[++i];
    }
  }

  HMODULE cudart = LoadLibraryW(cudart_path.c_str());
  if (cudart == nullptr) {
    std::cerr << "Failed to load CUDA Runtime DLL (Win32 error "
              << GetLastError() << ")\n";
    return 1;
  }

  using cudaError_t = int;
  enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
  };

  auto fn_get_count = reinterpret_cast<cudaError_t (*)(int *)>(
      GetProcAddress(cudart, "cudaGetDeviceCount"));
  auto fn_runtime_ver = reinterpret_cast<cudaError_t (*)(int *)>(
      GetProcAddress(cudart, "cudaRuntimeGetVersion"));
  auto fn_driver_ver = reinterpret_cast<cudaError_t (*)(int *)>(
      GetProcAddress(cudart, "cudaDriverGetVersion"));
  auto fn_set_device = reinterpret_cast<cudaError_t (*)(int)>(
      GetProcAddress(cudart, "cudaSetDevice"));
  auto fn_malloc = reinterpret_cast<cudaError_t (*)(void **, size_t)>(
      GetProcAddress(cudart, "cudaMalloc"));
  auto fn_free = reinterpret_cast<cudaError_t (*)(void *)>(
      GetProcAddress(cudart, "cudaFree"));
  auto fn_memcpy =
      reinterpret_cast<cudaError_t (*)(void *, const void *, size_t, int)>(
          GetProcAddress(cudart, "cudaMemcpy"));
  auto fn_memset = reinterpret_cast<cudaError_t (*)(void *, int, size_t)>(
      GetProcAddress(cudart, "cudaMemset"));
  auto fn_sync = reinterpret_cast<cudaError_t (*)()>(
      GetProcAddress(cudart, "cudaDeviceSynchronize"));

  if (!fn_get_count || !fn_set_device || !fn_malloc || !fn_free || !fn_memcpy ||
      !fn_memset || !fn_sync) {
    std::cerr << "Missing expected exports in cudart DLL\n";
    return 1;
  }

  int count = 0;
  int rc = fn_get_count(&count);
  if (rc != 0 || count <= 0) {
    std::cerr << "cudaGetDeviceCount failed: rc=" << rc << " count=" << count
              << "\n";
    return 1;
  }

  int rt_ver = 0, drv_ver = 0;
  if (fn_runtime_ver) {
    fn_runtime_ver(&rt_ver);
  }
  if (fn_driver_ver) {
    fn_driver_ver(&drv_ver);
  }

  if (fn_set_device(0) != 0) {
    std::cerr << "cudaSetDevice(0) failed\n";
    return 1;
  }

  constexpr size_t kCount = 4096;
  constexpr size_t kBytes = kCount * sizeof(uint32_t);
  std::vector<uint32_t> src(kCount), dst(kCount, 0);
  for (size_t i = 0; i < kCount; ++i) {
    src[i] = static_cast<uint32_t>(i * 2654435761u ^ 0x5a5a1234u);
  }

  void *dev_ptr = nullptr;
  if (fn_malloc(&dev_ptr, kBytes) != 0) {
    std::cerr << "cudaMalloc failed\n";
    return 1;
  }

  bool ok = true;
  if (fn_memset(dev_ptr, 0xAB, kBytes) != 0 || fn_sync() != 0 ||
      fn_memcpy(dst.data(), dev_ptr, kBytes, cudaMemcpyDeviceToHost) != 0) {
    std::cerr << "cudaMemset + D2H verification failed\n";
    ok = false;
  } else {
    for (size_t i = 0; i < kCount; ++i) {
      if (dst[i] != 0xABABABABu) {
        std::cerr << "cudaMemset mismatch at " << i << "\n";
        ok = false;
        break;
      }
    }
  }

  if (ok) {
    if (fn_memcpy(dev_ptr, src.data(), kBytes, cudaMemcpyHostToDevice) != 0 ||
        fn_sync() != 0 ||
        fn_memcpy(dst.data(), dev_ptr, kBytes, cudaMemcpyDeviceToHost) != 0) {
      std::cerr << "H2D/D2H round-trip failed\n";
      ok = false;
    } else if (std::memcmp(src.data(), dst.data(), kBytes) != 0) {
      std::cerr << "H2D/D2H data corruption detected\n";
      ok = false;
    }
  }

  fn_free(dev_ptr);

  std::string nvcuda_loaded = loaded_module_path(L"nvcuda.dll");
  std::string cudart_loaded = loaded_module_path(cudart_path.c_str());

  if (!expected_dll_substr.empty()) {
    if (nvcuda_loaded.find(expected_dll_substr) == std::string::npos) {
      std::cerr << "Loaded nvcuda.dll path '" << nvcuda_loaded
                << "' did not contain expected substring '"
                << expected_dll_substr << "'\n";
      ok = false;
    }
  }

  std::cout << "RuntimeAPI: " << (ok ? "PASS" : "FAIL") << "\n"
            << "  cudart_dll:      " << cudart_loaded << "\n"
            << "  nvcuda_dll:      " << nvcuda_loaded << "\n"
            << "  runtime_version: " << rt_ver << "\n"
            << "  driver_version:  " << drv_ver << "\n"
            << "  device_count:    " << count << "\n";
  return ok ? 0 : 1;
#endif
}

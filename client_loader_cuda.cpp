// The CUDA driver's client loader, client-loader/libcuda.so.1 (see
// client_loader.cpp). Like its client, it implements dlsym and the open
// family itself: dlsym hands out driver functions, and opening a remote GPU
// device is a first GPU use, which loads the client.

#include "client_loader.h"

#include <atomic>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/types.h>

namespace {

using dlsym_fn = void *(*)(void *, const char *);

int no_device() { return 100; /* CUDA_ERROR_NO_DEVICE */ }

bool looks_like_driver_api(const char *name) {
  return name != nullptr && name[0] == 'c' && name[1] == 'u' &&
         name[2] >= 'A' && name[2] <= 'Z';
}

// What the client's own device proxy would claim: opening one is a GPU use.
bool remote_device(const char *path) {
  if (path == nullptr || (strcmp(path, "/dev/nvidia-uvm") != 0 &&
                          strcmp(path, "/dev/nvidiactl") != 0)) {
    return false;
  }
  const char *server = getenv("LUPINE_SERVER");
  const char *library = getenv("LUPINE_CONNECTION_LIBRARY");
  return (server != nullptr && server[0] != '\0') ||
         (library != nullptr && library[0] != '\0');
}

// One open family function's libc and client definitions, looked up once:
// programs open files far more often than they call the driver.
struct open_targets {
  std::atomic<void *> next{nullptr};
  std::atomic<void *> client{nullptr};
};

void *cached(std::atomic<void *> &slot, void *handle, const char *name) {
  void *target = slot.load(std::memory_order_acquire);
  if (target == nullptr) {
    target = lupine_loader_dlsym(handle, name);
    slot.store(target, std::memory_order_release);
  }
  return target;
}

// An open family function: the client's once loaded (it proxies remote
// devices and passes the rest to libc), else libc's.
template <typename Function>
Function open_target(open_targets &targets, const char *name,
                     const char *path) {
  if (lupine_loader_loaded() == nullptr && remote_device(path)) {
    lupine_loader_load();
  }
  if (void *loaded = lupine_loader_loaded()) {
    if (void *target = cached(targets.client, loaded, name)) {
      return reinterpret_cast<Function>(target);
    }
  }
  return reinterpret_cast<Function>(cached(targets.next, RTLD_NEXT, name));
}

// open and openat, as openat.
int open_at(int directory, const char *path, int flags, va_list arguments) {
  static open_targets targets;
  mode_t mode = (flags & O_CREAT) != 0 || (flags & O_TMPFILE) == O_TMPFILE
                    ? static_cast<mode_t>(va_arg(arguments, unsigned int))
                    : 0;
  return open_target<int (*)(int, const char *, int, ...)>(
      targets, "openat", path)(directory, path, flags, mode);
}

// __open_2 and __openat_2, as __openat_2.
int open_at_2(int directory, const char *path, int flags) {
  static open_targets targets;
  return open_target<int (*)(int, const char *, int)>(
      targets, "__openat_2", path)(directory, path, flags);
}

} // namespace

const lupine_loader_config lupine_loader_library = {
    "libcuda.so.1", reinterpret_cast<void (*)()>(&no_device), nullptr};

extern "C" {

__attribute__((visibility("default"))) void *dlsym(void *handle,
                                                   const char *name) noexcept {
  if (looks_like_driver_api(name)) {
    void *loaded = lupine_loader_loaded();
    if (loaded == nullptr) {
      // Until the client is loaded, the loader's stub, whose first call loads
      // it.
      for (size_t i = 0; i < lupine_loader_symbol_count; ++i) {
        if (strcmp(lupine_loader_symbols[i].name, name) == 0) {
          return reinterpret_cast<void *>(lupine_loader_symbols[i].stub);
        }
      }
      loaded = lupine_loader_load();
    }
    // Then the client's dlsym answers with its own functions, as it would were
    // it loaded directly, so calls skip the stubs.
    if (loaded != nullptr) {
      if (auto client_dlsym = reinterpret_cast<dlsym_fn>(
              lupine_loader_dlsym(loaded, "dlsym"))) {
        return client_dlsym(handle, name);
      }
    }
  }
  return lupine_loader_dlsym(handle, name);
}

// As the client's own (device_ioctl_preload.cpp): open is openat at the
// working directory, and on 64-bit Linux each *64 name is the same function.
__attribute__((visibility("default"))) int open(const char *path, int flags,
                                                ...) {
  va_list arguments;
  va_start(arguments, flags);
  int result = open_at(AT_FDCWD, path, flags, arguments);
  va_end(arguments);
  return result;
}
__attribute__((visibility("default"))) int open64(const char *path, int flags,
                                                  ...)
    __attribute__((alias("open")));

__attribute__((visibility("default"))) int
openat(int directory, const char *path, int flags, ...) {
  va_list arguments;
  va_start(arguments, flags);
  int result = open_at(directory, path, flags, arguments);
  va_end(arguments);
  return result;
}
__attribute__((visibility("default"))) int
openat64(int directory, const char *path, int flags, ...)
    __attribute__((alias("openat")));

__attribute__((visibility("default"))) int __open_2(const char *path,
                                                    int flags) {
  return open_at_2(AT_FDCWD, path, flags);
}
__attribute__((visibility("default"))) int __open64_2(const char *path,
                                                      int flags)
    __attribute__((alias("__open_2")));

__attribute__((visibility("default"))) int
__openat_2(int directory, const char *path, int flags) {
  return open_at_2(directory, path, flags);
}
__attribute__((visibility("default"))) int
__openat64_2(int directory, const char *path, int flags)
    __attribute__((alias("__openat_2")));

} // extern "C"

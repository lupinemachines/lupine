// The client loader is the CUDA driver library a program loads when the
// client it talks to is chosen by its server. It implements no driver call:
// the first one fetches the client bundle from the server the program
// connects to (the same server, through the same connection library, that
// the client then connects to), loads that client, and forwards every call to
// it. The client and its server are always one build, so the RPC between them
// is free to change; only the bundle fetch is a contract.
//
// Every function the client exports has a generated stub here
// (cmake/client_loader_stubs.py) that jumps through lupine_loader_table, so
// arguments pass untouched whatever the signature. dlsym and the open family
// are the loader's own: dlsym hands out the stubs, and opening a remote GPU
// device is a first GPU use, which loads the client.

#include "client_loader.h"
#include "lupine_log.h"

#include <atomic>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/types.h>

namespace {

using dlsym_fn = void *(*)(void *, const char *);

void *real_dlsym(void *handle, const char *name) {
  static const dlsym_fn real = [] {
#if defined(__x86_64__)
    return reinterpret_cast<dlsym_fn>(
        dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5"));
#elif defined(__aarch64__)
    return reinterpret_cast<dlsym_fn>(dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17"));
#else
    return static_cast<dlsym_fn>(nullptr);
#endif
  }();
  return real != nullptr ? real(handle, name) : nullptr;
}

// libc's function, for a call made before the client is loaded.
void *next_symbol(const char *name) { return real_dlsym(RTLD_NEXT, name); }

std::atomic<void *> client{nullptr};
pthread_once_t load_once = PTHREAD_ONCE_INIT;

// Where a driver call goes when no client could be loaded.
int unavailable() { return 100; /* CUDA_ERROR_NO_DEVICE */ }

void load_client() {
  std::string directory, etag, error;
  void *loaded = nullptr;
  if (!lupine_loader_fetch_bundle(&directory, &etag, &error)) {
    LUPINE_LOG_ERROR("Lupine could not get its client: " << error);
  } else {
    // The client asserts the bundle it came from when it connects, so a
    // server replaced in between refuses it rather than mismatching.
    setenv("LUPINE_CLIENT_ETAG", etag.c_str(), 1);
    setenv("LUPINE_CLIENT_PLATFORM", lupine_loader_platform(), 1);
    std::string path = directory + "/libcuda.so.1";
    // Its own calls to the functions it exports must reach its own
    // definitions, not the loader's stubs of the same names.
    loaded = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (loaded == nullptr) {
      LUPINE_LOG_ERROR("Lupine could not load its client " << path << ": "
                                                           << dlerror());
    }
  }
  for (size_t i = 0; i < lupine_loader_symbol_count; ++i) {
    const lupine_loader_symbol &symbol = lupine_loader_symbols[i];
    void *target =
        loaded != nullptr ? real_dlsym(loaded, symbol.name) : nullptr;
    if (target == nullptr) {
      target = symbol.passthrough ? next_symbol(symbol.name)
                                  : reinterpret_cast<void *>(&unavailable);
    }
    __atomic_store_n(&lupine_loader_table[i], target, __ATOMIC_RELEASE);
  }
  client.store(loaded, std::memory_order_release);
}

void ensure_loaded() { pthread_once(&load_once, load_client); }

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
    target = real_dlsym(handle, name);
    slot.store(target, std::memory_order_release);
  }
  return target;
}

// An open family function: the client's once loaded (it proxies remote
// devices and passes the rest to libc), else libc's.
template <typename Function>
Function open_target(open_targets &targets, const char *name,
                     const char *path) {
  if (client.load(std::memory_order_acquire) == nullptr &&
      remote_device(path)) {
    ensure_loaded();
  }
  if (void *loaded = client.load(std::memory_order_acquire)) {
    if (void *target = cached(targets.client, loaded, name)) {
      return reinterpret_cast<Function>(target);
    }
  }
  return reinterpret_cast<Function>(cached(targets.next, RTLD_NEXT, name));
}

mode_t open_mode(int flags, va_list arguments) {
  return (flags & O_CREAT) != 0 || (flags & O_TMPFILE) == O_TMPFILE
             ? static_cast<mode_t>(va_arg(arguments, unsigned int))
             : 0;
}

} // namespace

extern "C" {

void *lupine_loader_resolve(size_t index) {
  const lupine_loader_symbol &symbol = lupine_loader_symbols[index];
  if (!symbol.passthrough ||
      client.load(std::memory_order_acquire) != nullptr) {
    ensure_loaded();
    return __atomic_load_n(&lupine_loader_table[index], __ATOMIC_ACQUIRE);
  }
  // A libc call before the client is loaded goes to libc, unless a load
  // that finished meanwhile set the client's.
  void *expected = nullptr;
  void *next = next_symbol(symbol.name);
  __atomic_compare_exchange_n(&lupine_loader_table[index], &expected, next,
                              false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
  return __atomic_load_n(&lupine_loader_table[index], __ATOMIC_ACQUIRE);
}

__attribute__((visibility("default"))) void *dlsym(void *handle,
                                                   const char *name) noexcept {
  if (looks_like_driver_api(name)) {
    for (size_t i = 0; i < lupine_loader_symbol_count; ++i) {
      if (strcmp(lupine_loader_symbols[i].name, name) == 0) {
        return reinterpret_cast<void *>(lupine_loader_symbols[i].stub);
      }
    }
    // A driver function this loader has no stub for: the client's dlsym
    // answers for it, as it would were it loaded directly.
    ensure_loaded();
    if (void *loaded = client.load(std::memory_order_acquire)) {
      if (auto client_dlsym =
              reinterpret_cast<dlsym_fn>(real_dlsym(loaded, "dlsym"))) {
        return client_dlsym(handle, name);
      }
    }
  }
  return real_dlsym(handle, name);
}

__attribute__((visibility("default"))) int open(const char *path, int flags,
                                                ...) {
  static open_targets targets;
  va_list arguments;
  va_start(arguments, flags);
  mode_t mode = open_mode(flags, arguments);
  va_end(arguments);
  return open_target<int (*)(const char *, int, ...)>(targets, "open",
                                                      path)(path, flags, mode);
}

__attribute__((visibility("default"))) int open64(const char *path, int flags,
                                                  ...) {
  static open_targets targets;
  va_list arguments;
  va_start(arguments, flags);
  mode_t mode = open_mode(flags, arguments);
  va_end(arguments);
  return open_target<int (*)(const char *, int, ...)>(targets, "open64",
                                                      path)(path, flags, mode);
}

__attribute__((visibility("default"))) int
openat(int directory, const char *path, int flags, ...) {
  static open_targets targets;
  va_list arguments;
  va_start(arguments, flags);
  mode_t mode = open_mode(flags, arguments);
  va_end(arguments);
  return open_target<int (*)(int, const char *, int, ...)>(
      targets, "openat", path)(directory, path, flags, mode);
}

__attribute__((visibility("default"))) int
openat64(int directory, const char *path, int flags, ...) {
  static open_targets targets;
  va_list arguments;
  va_start(arguments, flags);
  mode_t mode = open_mode(flags, arguments);
  va_end(arguments);
  return open_target<int (*)(int, const char *, int, ...)>(
      targets, "openat64", path)(directory, path, flags, mode);
}

__attribute__((visibility("default"))) int __open_2(const char *path,
                                                    int flags) {
  static open_targets targets;
  return open_target<int (*)(const char *, int)>(targets, "__open_2",
                                                 path)(path, flags);
}

__attribute__((visibility("default"))) int __open64_2(const char *path,
                                                      int flags) {
  static open_targets targets;
  return open_target<int (*)(const char *, int)>(targets, "__open64_2",
                                                 path)(path, flags);
}

__attribute__((visibility("default"))) int
__openat_2(int directory, const char *path, int flags) {
  static open_targets targets;
  return open_target<int (*)(int, const char *, int)>(
      targets, "__openat_2", path)(directory, path, flags);
}

__attribute__((visibility("default"))) int
__openat64_2(int directory, const char *path, int flags) {
  static open_targets targets;
  return open_target<int (*)(int, const char *, int)>(
      targets, "__openat64_2", path)(directory, path, flags);
}

} // extern "C"

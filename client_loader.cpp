// The client loader is the library a program loads when the client it talks
// to is chosen by its server: client-loader/libcuda.so.1 or
// client-loader/libnvidia-ml.so.1. It implements none of its functions. The
// first call opens a bootstrap connection (bootstrap.h) to the server the
// client connects to, fetches the client bundle on it, loads the client, and
// hands it the connection, so the server that served the client serves its
// calls. Every call then goes to the client. The client and its server are
// always one build, so the RPC between them is free to change; only the
// bootstrap fetch and the handover (client_connection.h) are contracts.
//
// Every function the client exports has a generated stub here
// (cmake/client_loader_stubs.py) that jumps through lupine_loader_table, so
// arguments pass untouched whatever the signature.

#include "client_loader.h"
#include "lupine_log.h"
#include "transport.h"

#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
#include <pthread.h>

namespace {

using dlsym_fn = void *(*)(void *, const char *);

std::atomic<void *> client{nullptr};
pthread_once_t load_once = PTHREAD_ONCE_INIT;

void *next_symbol(const char *name) {
  return lupine_loader_dlsym(RTLD_NEXT, name);
}

void load_client() {
  const lupine_loader_config &library = lupine_loader_library;
  std::string directory, etag, server, error;
  lupine_client_connection_v1 connection = {};
  connection.fd = -1;
  void *loaded = nullptr;
  if (!lupine_loader_fetch_bundle(library.file, &directory, &etag, &connection,
                                  &server, &error)) {
    LUPINE_LOG_ERROR("Lupine could not get its client: " << error);
  } else {
    std::string path = directory + "/" + library.file;
    // Its own calls to the functions it exports must reach its own
    // definitions, not the loader's stubs of the same names.
    loaded = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    if (loaded == nullptr) {
      LUPINE_LOG_ERROR("Lupine could not load its client " << path << ": "
                                                           << dlerror());
    }
  }
  if (connection.fd >= 0) {
    // The client asserts the bundle it came from on each connection it opens,
    // so a server it dials afresh refuses it rather than mismatching. It is
    // the client's own to know, not the process's: the CUDA and NVML loaders
    // may load clients from different bundles.
    connection.bundle_etag = etag.c_str();
    connection.bundle_platform = lupine_loader_platform();
    using adopt_fn = int (*)(const lupine_client_connection_v1 *);
    auto adopt = loaded == nullptr
                     ? nullptr
                     : reinterpret_cast<adopt_fn>(lupine_loader_dlsym(
                           loaded, "lupine_client_adopt_connection_v1"));
    if (adopt == nullptr || adopt(&connection) != 0) {
      lupine_client_transport_close_bootstrap(&connection);
    }
  }
  for (size_t i = 0; i < lupine_loader_symbol_count; ++i) {
    const lupine_loader_symbol &symbol = lupine_loader_symbols[i];
    void *target =
        loaded != nullptr ? lupine_loader_dlsym(loaded, symbol.name) : nullptr;
    if (target == nullptr && symbol.passthrough) {
      target = next_symbol(symbol.name);
    }
    if (target == nullptr && library.stand_in != nullptr) {
      target = library.stand_in(symbol.name);
    }
    if (target == nullptr) {
      target = reinterpret_cast<void *>(library.unavailable);
    }
    __atomic_store_n(&lupine_loader_table[i], target, __ATOMIC_RELEASE);
  }
  client.store(loaded, std::memory_order_release);
}

} // namespace

void *lupine_loader_dlsym(void *handle, const char *name) {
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

void *lupine_loader_loaded() { return client.load(std::memory_order_acquire); }

void *lupine_loader_load() {
  pthread_once(&load_once, load_client);
  return client.load(std::memory_order_acquire);
}

extern "C" void *lupine_loader_resolve(size_t index) {
  const lupine_loader_symbol &symbol = lupine_loader_symbols[index];
  if (!symbol.passthrough || lupine_loader_loaded() != nullptr) {
    lupine_loader_load();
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

#pragma once

// The client loader: a library that implements none of the functions it
// exports, which a program loads in place of NVIDIA's libcuda.so.1 or
// libnvidia-ml.so.1. Its first call fetches the client the program's server
// serves, loads it, and from then on every call goes to that client. See
// client_loader.cpp.

#include "client_connection.h"

#include <cstddef>
#include <string>

#define LUPINE_LOADER_HIDDEN __attribute__((visibility("hidden")))

// One exported function of the client, forwarded by a generated stub
// (cmake/client_loader_stubs.py). A passthrough is a libc call the client
// interposes, which reaches libc until the client is loaded.
struct lupine_loader_symbol {
  const char *name;
  void (*stub)();
  bool passthrough;
};

extern "C" {
// Each stub's target, set once known; generated.
LUPINE_LOADER_HIDDEN extern void *lupine_loader_table[];
LUPINE_LOADER_HIDDEN extern const lupine_loader_symbol lupine_loader_symbols[];
LUPINE_LOADER_HIDDEN extern const size_t lupine_loader_symbol_count;

// Called by a stub whose target isn't set yet: returns it.
LUPINE_LOADER_HIDDEN void *lupine_loader_resolve(size_t index);
}

// The library a loader stands in for (client_loader_cuda.cpp,
// client_loader_nvml.cpp).
struct lupine_loader_config {
  // The bundle's file the loader loads.
  const char *file;
  // Where a call goes when no client could be loaded: it returns the
  // library's error for a missing driver, whatever the call's arguments.
  void (*unavailable)();
  // For the calls that return something else, their stand-ins; else null.
  void *(*stand_in)(const char *name);
};
LUPINE_LOADER_HIDDEN extern const lupine_loader_config lupine_loader_library;

// The client, once loaded, without loading it; null before.
LUPINE_LOADER_HIDDEN void *lupine_loader_loaded();
// Loads the client unless that's done: returns it, or null when none could be.
LUPINE_LOADER_HIDDEN void *lupine_loader_load();
// libc's dlsym, which the CUDA loader's own dlsym doesn't stand in for.
LUPINE_LOADER_HIDDEN void *lupine_loader_dlsym(void *handle, const char *name);

// The platform whose client the loader fetches, as the server names it.
LUPINE_LOADER_HIDDEN const char *lupine_loader_platform();

// Fetches the client bundle on a bootstrap connection to the server the client
// connects to, or takes it from the cache when the server still serves it, and
// returns the directory of its verified files, which include file, and its
// strong ETag. The connection stays open, in connection, for the client to
// adopt; its server string is server's.
LUPINE_LOADER_HIDDEN bool
lupine_loader_fetch_bundle(const char *file, std::string *directory,
                           std::string *etag,
                           lupine_client_connection_v1 *connection,
                           std::string *server, std::string *error);

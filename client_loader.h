#pragma once

// The client loader: a CUDA driver library that implements no driver call. A
// program loads it as libcuda.so.1; its first driver call fetches the client
// that the program's server serves, loads it, and from then on every call
// goes to that client. See client_loader.cpp.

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

// The platform whose client the loader fetches, as the server names it.
LUPINE_LOADER_HIDDEN const char *lupine_loader_platform();

// Fetches the client bundle from the server that the client connects to, or
// takes it from the cache when the server still serves it, and returns the
// directory of its verified files and its strong ETag.
LUPINE_LOADER_HIDDEN bool lupine_loader_fetch_bundle(std::string *directory,
                                                     std::string *etag,
                                                     std::string *error);

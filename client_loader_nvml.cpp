// NVML's client loader, client-loader/libnvidia-ml.so.1 (see
// client_loader.cpp). Without a client, every call fails as NVML does
// without a driver; nvmlErrorString, which returns a string, still answers.

#include "client_loader.h"

#include <cstring>

namespace {

constexpr int kSuccess = 0;         // NVML_SUCCESS
constexpr int kDriverNotLoaded = 9; // NVML_ERROR_DRIVER_NOT_LOADED

int driver_not_loaded() { return kDriverNotLoaded; }

// The strings NVML gives the only results a call here returns.
const char *error_string(int result) {
  switch (result) {
  case kSuccess:
    return "Success";
  case kDriverNotLoaded:
    return "Driver Not Loaded";
  default:
    return "Unknown Error";
  }
}

void *stand_in(const char *name) {
  return strcmp(name, "nvmlErrorString") == 0
             ? reinterpret_cast<void *>(&error_string)
             : nullptr;
}

} // namespace

const lupine_loader_config lupine_loader_library = {
    "libnvidia-ml.so.1", reinterpret_cast<void (*)()>(&driver_not_loaded),
    stand_in};

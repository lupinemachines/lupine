// A program or preload that hooks a driver call finds the client's own entry
// point through dlsym, not the hook, as it does with the real libcuda.
#include <cstdio>
#include <dlfcn.h>

extern "C" int cuMemFree_v2(unsigned long long) { return -1; }

int main(int argc, char **argv) {
  void *client = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : nullptr;
  if (client == nullptr) {
    std::fprintf(stderr, "dlopen: %s\n", dlerror());
    return 1;
  }
  void *hook = reinterpret_cast<void *>(&cuMemFree_v2);
  // The client's dlsym, which is the program's own when it is preloaded.
  using dlsym_fn = void *(*)(void *, const char *);
  auto client_dlsym = reinterpret_cast<dlsym_fn>(dlsym(client, "dlsym"));
  void *found = client_dlsym ? client_dlsym(client, "cuMemFree_v2") : nullptr;
  if (found == nullptr || found == hook) {
    std::fprintf(stderr, "dlsym returned %s\n", found ? "the hook" : "null");
    return 1;
  }

  using get_proc_address = int (*)(const char *, void **, int, unsigned long long);
  auto get = reinterpret_cast<get_proc_address>(dlsym(client, "cuGetProcAddress"));
  found = nullptr;
  if (get == nullptr || get("cuMemFree_v2", &found, 12000, 0) != 0 ||
      found == nullptr || found == hook) {
    std::fprintf(stderr, "cuGetProcAddress returned %s\n", found ? "the hook" : "null");
    return 1;
  }
  return 0;
}

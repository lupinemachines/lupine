#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

inline void check_copy(cudaError_t result, const char *operation) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s: %s\n", operation, cudaGetErrorString(result));
  std::exit(EXIT_FAILURE);
}

inline void fill(unsigned char *buffer, size_t bytes, unsigned int seed) {
  unsigned int x = seed + 1u;
  for (size_t i = 0; i < bytes; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buffer[i] = static_cast<unsigned char>(x);
  }
}

inline void expect(const unsigned char *actual, const unsigned char *expected,
                   size_t bytes, const char *what, int index = 0) {
  if (std::memcmp(actual, expected, bytes) == 0) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s (copy %d): mismatch over %zu bytes\n", what,
               index, bytes);
  std::exit(EXIT_FAILURE);
}

#define CHECK(call) check_copy((call), #call)

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>

__attribute__((target("clflushopt"))) static inline void
lupine_clflushopt(unsigned char *data, size_t size) {
  for (size_t i = 0; i < size; i += 64) {
    _mm_clflushopt(data + i);
  }
  _mm_sfence();
}
#endif

// Page-locked memory a core just wrote or read is left in its private cache,
// where the GPU's DMA reaches it line by line several times slower than in
// memory; evicting it first costs less than that.
static inline void lupine_evict_for_dma(const void *data, size_t size) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported = [] {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) != 0 &&
           (ebx & (1u << 23)) != 0;
  }();
  if (supported && size != 0) {
    auto start = reinterpret_cast<uintptr_t>(data) & ~uintptr_t{63};
    lupine_clflushopt(reinterpret_cast<unsigned char *>(start),
                      size + (reinterpret_cast<uintptr_t>(data) - start));
  }
#else
  (void)data, (void)size;
#endif
}

// Copies into page-locked memory without leaving it in this core's cache, so
// the DMA that reads it next runs at full speed.
static inline void lupine_stream_copy_for_dma(void *dst, const void *src,
                                              size_t size) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  auto *out = static_cast<unsigned char *>(dst);
  auto *in = static_cast<const unsigned char *>(src);
  size_t head = (16 - (reinterpret_cast<uintptr_t>(out) & 15)) & 15;
  head = head < size ? head : size;
  memcpy(out, in, head);
  size_t i = head;
  for (; i + 16 <= size; i += 16) {
    _mm_stream_si128(
        reinterpret_cast<__m128i *>(out + i),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + i)));
  }
  memcpy(out + i, in + i, size - i);
  _mm_sfence();
#else
  memcpy(dst, src, size);
#endif
}

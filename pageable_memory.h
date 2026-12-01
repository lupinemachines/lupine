#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint64_t LUPINE_PAGEABLE_MIN_ADDR = 0x10000ULL;
static constexpr uint64_t LUPINE_PAGEABLE_MAX_ADDR = uint64_t{1} << 56;
static constexpr size_t LUPINE_PAGEABLE_HEAP_BELOW_BYTES = 64 * 1024;
static constexpr size_t LUPINE_PAGEABLE_HEAP_ABOVE_BYTES = 2 * 1024 * 1024;
static constexpr size_t LUPINE_PAGEABLE_VMA_MAX_BYTES = 256 * 1024 * 1024;

struct lupine_vma_region {
  uintptr_t start = 0;
  uintptr_t end = 0;
  bool readable = false;
  bool writable = false;
  bool executable = false;
  bool is_heap = false;
  std::string pathname;
};

struct lupine_byte_span {
  size_t offset = 0;
  size_t bytes = 0;
};

static inline bool lupine_is_plausible_pageable_addr(uintptr_t addr) {
  return addr >= LUPINE_PAGEABLE_MIN_ADDR && addr < LUPINE_PAGEABLE_MAX_ADDR;
}

static inline bool lupine_path_is_shared_object(const std::string &path) {
  size_t slash = path.find_last_of('/');
  const char *base =
      slash == std::string::npos ? path.c_str() : path.c_str() + slash + 1;
  size_t len = std::strlen(base);
  return (len >= 3 && std::strcmp(base + len - 3, ".so") == 0) ||
         std::strstr(base, ".so.") != nullptr;
}

static inline bool lupine_vma_is_mirrorable(const lupine_vma_region &vma,
                                            bool file_has_executable_vma) {
  if (!vma.readable || vma.executable || vma.end <= vma.start) {
    return false;
  }
  if (vma.pathname.empty() || vma.is_heap) {
    return true;
  }
  if (vma.pathname[0] == '[' ||
      vma.pathname.compare(0, 11, "anon_inode:") == 0 ||
      (vma.pathname.compare(0, 5, "/dev/") == 0 &&
       vma.pathname.compare(0, 9, "/dev/shm/") != 0)) {
    return false;
  }
  return !file_has_executable_vma &&
         !lupine_path_is_shared_object(vma.pathname);
}

static inline bool lupine_parse_maps_line(const char *line, size_t len,
                                          lupine_vma_region *out) {
  std::string copy(line, len);
  const char *p = copy.c_str();
  char *next = nullptr;
  unsigned long long vma_start = std::strtoull(p, &next, 16);
  if (next == p || *next != '-') {
    return false;
  }
  p = next + 1;
  unsigned long long vma_end = std::strtoull(p, &next, 16);
  if (next == p || *next != ' ') {
    return false;
  }
  p = next;
  while (*p == ' ') {
    ++p;
  }
  if (std::strlen(p) < 4) {
    return false;
  }
  out->start = static_cast<uintptr_t>(vma_start);
  out->end = static_cast<uintptr_t>(vma_end);
  out->readable = p[0] == 'r';
  out->writable = p[1] == 'w';
  out->executable = p[2] == 'x';
  p += 4;
  // Skip offset, dev, inode.
  for (int field = 0; field < 3; ++field) {
    while (*p == ' ') {
      ++p;
    }
    if (*p == '\0') {
      return false;
    }
    while (*p != '\0' && *p != ' ' && *p != '\t') {
      ++p;
    }
  }
  while (*p == ' ' || *p == '\t') {
    ++p;
  }
  const char *end = p + std::strlen(p);
  while (end > p && (end[-1] == '\n' || end[-1] == '\r')) {
    --end;
  }
  out->pathname.assign(p, static_cast<size_t>(end - p));
  out->is_heap = out->pathname == "[heap]";
  return true;
}

static inline bool lupine_find_mirrorable_vma_in_maps(const char *maps_text,
                                                      size_t maps_len,
                                                      uintptr_t addr,
                                                      lupine_vma_region *out) {
  if (maps_text == nullptr || maps_len == 0 || out == nullptr) {
    return false;
  }
  auto for_each_line = [&](auto &&fn) {
    const char *cursor = maps_text;
    const char *text_end = maps_text + maps_len;
    while (cursor < text_end) {
      const char *nl = static_cast<const char *>(
          std::memchr(cursor, '\n', static_cast<size_t>(text_end - cursor)));
      const char *line_end = nl != nullptr ? nl : text_end;
      lupine_vma_region region;
      if (lupine_parse_maps_line(cursor, static_cast<size_t>(line_end - cursor),
                                 &region) &&
          fn(region)) {
        return;
      }
      cursor = nl != nullptr ? nl + 1 : text_end;
    }
  };

  lupine_vma_region match;
  bool found = false;
  for_each_line([&](lupine_vma_region &region) {
    if (addr >= region.start && addr < region.end) {
      match = std::move(region);
      found = true;
      return true;
    }
    return false;
  });
  if (!found) {
    return false;
  }

  bool file_has_exec = false;
  if (!match.pathname.empty() && !match.is_heap && match.pathname[0] != '[' &&
      !lupine_path_is_shared_object(match.pathname)) {
    for_each_line([&](lupine_vma_region &region) {
      if (region.executable && region.pathname == match.pathname) {
        file_has_exec = true;
        return true;
      }
      return false;
    });
  }
  if (!lupine_vma_is_mirrorable(match, file_has_exec)) {
    return false;
  }
  *out = std::move(match);
  return true;
}

static inline void lupine_compute_pageable_mirror_window(
    const lupine_vma_region &vma, uintptr_t addr, size_t page_size,
    uintptr_t *out_start, uintptr_t *out_end) {
  uintptr_t mask = static_cast<uintptr_t>(page_size) - 1;
  uintptr_t addr_page = addr & ~mask;
  uintptr_t start = vma.start;
  uintptr_t end = vma.end;
  if (vma.is_heap) {
    start = addr_page - std::min<uintptr_t>(addr_page - vma.start,
                                            LUPINE_PAGEABLE_HEAP_BELOW_BYTES);
    end = addr_page + std::min<uintptr_t>(vma.end - addr_page,
                                          LUPINE_PAGEABLE_HEAP_ABOVE_BYTES);
  } else if (vma.end - vma.start > LUPINE_PAGEABLE_VMA_MAX_BYTES) {
    start = addr_page;
    end = addr_page + std::min<uintptr_t>(vma.end - addr_page,
                                          LUPINE_PAGEABLE_VMA_MAX_BYTES);
  }
  start = std::max(vma.start, start & ~mask);
  end = std::min(vma.end, (end + mask) & ~mask);
  if (end <= start) {
    start = std::max(vma.start, addr_page);
    end = std::min(vma.end, start + page_size);
  }
  *out_start = start;
  *out_end = end;
}

static inline void
lupine_collect_nonzero_page_spans(const unsigned char *data, size_t bytes,
                                  size_t page_size,
                                  std::vector<lupine_byte_span> *out) {
  out->clear();
  for (size_t offset = 0; offset < bytes;) {
    size_t chunk = std::min(page_size, bytes - offset);
    uint64_t acc = 0;
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= chunk; i += sizeof(uint64_t)) {
      uint64_t word = 0;
      std::memcpy(&word, data + offset + i, sizeof(word));
      acc |= word;
    }
    for (; i < chunk; ++i) {
      acc |= data[offset + i];
    }
    if (acc != 0) {
      if (!out->empty() && out->back().offset + out->back().bytes == offset) {
        out->back().bytes += chunk;
      } else {
        out->push_back({offset, chunk});
      }
    }
    offset += chunk;
  }
}

static inline void
lupine_collect_dirty_spans(const unsigned char *current,
                           unsigned char *snapshot, size_t bytes,
                           std::vector<lupine_byte_span> *out) {
  out->clear();
  if (bytes == 0 || std::memcmp(current, snapshot, bytes) == 0) {
    return;
  }
  for (size_t i = 0; i < bytes;) {
    while (i < bytes && current[i] == snapshot[i]) {
      ++i;
    }
    if (i >= bytes) {
      break;
    }
    size_t run_start = i;
    while (i < bytes && current[i] != snapshot[i]) {
      snapshot[i] = current[i];
      ++i;
    }
    out->push_back({run_start, i - run_start});
  }
}

static inline size_t
lupine_apply_diff_writeback(unsigned char *client_dst, unsigned char *snapshot,
                            const unsigned char *server_after, size_t bytes,
                            bool update_snapshot) {
  if (bytes == 0 || std::memcmp(server_after, snapshot, bytes) == 0) {
    return 0;
  }
  size_t written = 0;
  for (size_t i = 0; i < bytes; ++i) {
    if (server_after[i] != snapshot[i]) {
      client_dst[i] = server_after[i];
      if (update_snapshot) {
        snapshot[i] = server_after[i];
      }
      ++written;
    }
  }
  return written;
}

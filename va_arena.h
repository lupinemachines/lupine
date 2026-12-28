#ifndef LUPINE_VA_ARENA_H
#define LUPINE_VA_ARENA_H

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

// Coalescing free-range allocator over a fixed virtual-address arena
// [base, base + size). Used by backends that manage sub-allocations inside a
// driver VA reservation (e.g. Windows WDDM CUDA VMM) so freed and rolled-back
// ranges are reclaimed instead of exhausting the arena monotonically.
class lupine_va_free_list {
public:
  void init(uintptr_t base, size_t size) {
    free_ranges_.clear();
    if (size != 0) {
      free_ranges_.emplace(base, size);
    }
  }

  void clear() { free_ranges_.clear(); }
  bool empty() const { return free_ranges_.empty(); }
  size_t range_count() const { return free_ranges_.size(); }

  bool claim(size_t size, size_t alignment, uintptr_t *claimed) {
    if (claimed == nullptr || size == 0 || alignment == 0 ||
        (alignment & (alignment - 1)) != 0) {
      return false;
    }
    for (auto it = free_ranges_.begin(); it != free_ranges_.end(); ++it) {
      uintptr_t start = it->first;
      size_t length = it->second;
      uintptr_t aligned = (start + alignment - 1) & ~(alignment - 1);
      if (aligned < start) {
        continue;
      }
      size_t prefix = aligned - start;
      if (prefix > length || length - prefix < size) {
        continue;
      }
      size_t suffix = length - prefix - size;
      free_ranges_.erase(it);
      if (prefix != 0) {
        free_ranges_.emplace(start, prefix);
      }
      if (suffix != 0) {
        free_ranges_.emplace(aligned + size, suffix);
      }
      *claimed = aligned;
      return true;
    }
    return false;
  }

  void release(uintptr_t address, size_t size) {
    if (size == 0) {
      return;
    }
    auto next = free_ranges_.lower_bound(address);
    if (next != free_ranges_.end() && address + size == next->first) {
      size += next->second;
      next = free_ranges_.erase(next);
    }
    if (next != free_ranges_.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second == address) {
        prev->second += size;
        return;
      }
    }
    free_ranges_.emplace(address, size);
  }

private:
  std::map<uintptr_t, size_t> free_ranges_;
};

// Tracks step completion for releasing a VMM-backed mapping so a failure during
// unmap or physical-handle release never loses metadata, double-unmaps on
// retry, or returns a still-mapped VA range to the free list.
struct lupine_vmm_release_progress {
  bool unmapped = false;
};

// Runs sync -> unmap -> release for a single VMM mapping. Returns 0 when both
// unmap and physical-handle release have completed (caller may erase metadata
// and return the VA span to the free list), or the failing non-zero status
// while preserving `progress->unmapped` for a later retry or cleanup.
template <typename Status, typename SyncFn, typename UnmapFn,
          typename ReleaseFn>
Status lupine_vmm_complete_free(lupine_vmm_release_progress *progress,
                                Status ok, SyncFn &&sync_context,
                                UnmapFn &&unmap_range,
                                ReleaseFn &&release_handle) {
  if (!progress->unmapped) {
    sync_context();
    Status unmap_status = unmap_range();
    if (unmap_status != ok) {
      return unmap_status;
    }
    progress->unmapped = true;
  }
  return release_handle();
}

#endif

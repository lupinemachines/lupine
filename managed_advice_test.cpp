#include "managed_advice.h"
#include "pageable_memory.h"

#undef NDEBUG
#include <cassert>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

constexpr size_t page = 4096;
constexpr size_t bytes = 3 * page;

int main() {
  lupine_managed_advice advice;
  auto query = [&](CUmem_range_attribute attr, size_t offset = 0,
                   size_t count = bytes) {
    int value = 99;
    assert(advice.query(&value, sizeof(value), attr, offset, count, page) ==
           CUDA_SUCCESS);
    return value;
  };
  auto apply = [&](CUmem_advise hint, int device, size_t offset = 0,
                   size_t count = bytes) {
    assert(advice.advise(offset, count, page, hint, device) == CUDA_SUCCESS);
  };
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY) == 0);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION) == CU_DEVICE_INVALID);
  apply(CU_MEM_ADVISE_SET_READ_MOSTLY, 0);
  apply(CU_MEM_ADVISE_SET_PREFERRED_LOCATION, CU_DEVICE_CPU);
  apply(CU_MEM_ADVISE_SET_ACCESSED_BY, CU_DEVICE_CPU);
  apply(CU_MEM_ADVISE_SET_ACCESSED_BY, 0);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY) == 1);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION) == CU_DEVICE_CPU);
  int devices[3] = {99, 99, 99};
  assert(advice.query(devices, sizeof(devices),
                      CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY, 0, bytes,
                      page) == CUDA_SUCCESS);
  assert(devices[0] == 0 && devices[1] == CU_DEVICE_CPU &&
         devices[2] == CU_DEVICE_INVALID);
  apply(CU_MEM_ADVISE_UNSET_READ_MOSTLY, 0, page + 1, 1);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY) == 0);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, 0, page) == 1);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, page, page) == 0);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, 2 * page, page) == 1);
  apply(CU_MEM_ADVISE_SET_PREFERRED_LOCATION, 1, page, page);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION) == CU_DEVICE_INVALID);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION, page, page) == 1);
  apply(CU_MEM_ADVISE_UNSET_ACCESSED_BY, 0, page, page);
  assert(advice.query(devices, sizeof(devices),
                      CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY, 0, bytes,
                      page) == CUDA_SUCCESS);
  assert(devices[0] == CU_DEVICE_CPU && devices[1] == CU_DEVICE_INVALID);
  apply(CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION, 0);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION) == CU_DEVICE_INVALID);
  apply(CU_MEM_ADVISE_UNSET_READ_MOSTLY, 0);
  assert(query(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY) == 0);
  int value;
  assert(advice.query(&value, 1, CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, 0, bytes,
                      page) == CUDA_ERROR_INVALID_VALUE);
  assert(advice.query(nullptr, sizeof(value),
                      CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, 0, bytes,
                      page) == CUDA_ERROR_INVALID_VALUE);
  assert(advice.advise(0, 0, page, CU_MEM_ADVISE_SET_READ_MOSTLY, 0) ==
         CUDA_ERROR_INVALID_VALUE);
  assert(advice.advise(1, std::numeric_limits<size_t>::max(), page,
                       CU_MEM_ADVISE_SET_READ_MOSTLY,
                       0) == CUDA_ERROR_INVALID_VALUE);
  assert(advice.query(&value, sizeof(value), CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY,
                      0, bytes, 0) == CUDA_ERROR_INVALID_VALUE);

  // Pageable memory VMA parsing, classification, windowing, and diff writeback.
  assert(!lupine_is_plausible_pageable_addr(0));
  assert(!lupine_is_plausible_pageable_addr(4096));
  assert(lupine_is_plausible_pageable_addr(0x00007f1234560000ULL));
  assert(lupine_is_plausible_pageable_addr(0x00ff000000000000ULL));  // LA57
  assert(!lupine_is_plausible_pageable_addr(0x3ff0000000000000ULL)); // 1.0

  const std::string fake_maps =
      "555555554000-555555556000 r--p 00000000 08:01 100 /usr/bin/app\n"
      "555555556000-555555560000 r-xp 00002000 08:01 100 /usr/bin/app\n"
      "555555560000-555555564000 rw-p 0000c000 08:01 100 /usr/bin/app\n"
      "555555564000-555555568000 rw-p 00000000 00:00 0\n"
      "555555580000-555555a80000 rw-p 00000000 00:00 0 [heap]\n"
      "7f0000000000-7f0000040000 rw-p 00000000 00:00 0 \n"
      "7f0000040000-7f0000042000 r--p 00000000 00:00 0\n"
      "7f0000050000-7f0000054000 ---p 00000000 00:00 0\n"
      "7f0000100000-7f0000120000 r--p 00000000 08:01 200 /tmp/weights.bin\n"
      "7f0000200000-7f0000210000 rw-s 00000000 00:10 201 /dev/shm/table\n"
      "7f0000300000-7f0000310000 rw-s 00000000 00:06 202 /dev/nvidia0\n"
      "7f0000400000-7f0000420000 rw-p 00000000 08:01 203 "
      "/lib/x86_64/libc.so.6\n"
      "7ffffffde000-7ffffffff000 rw-p 00000000 00:00 0 [stack]\n"
      "7ffff7ffa000-7ffff7ffe000 r--p 00000000 00:00 0 [vvar]\n";

  lupine_vma_region vma;
  // Anonymous rw-p & r--p VMAs, [heap], data file, /dev/shm allowed:
  assert(lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                            0x7f0000001234ULL, &vma));
  assert(vma.start == 0x7f0000000000ULL && vma.end == 0x7f0000040000ULL &&
         vma.writable && !vma.is_heap);
  assert(lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                            0x7f0000040100ULL, &vma));
  assert(!vma.writable);
  assert(lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                            0x555555564010ULL, &vma));
  assert(lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                            0x5555555a0123ULL, &vma));
  assert(vma.is_heap && vma.writable);
  uintptr_t win_start = 0, win_end = 0;
  lupine_compute_pageable_mirror_window(vma, 0x5555555a0123ULL, page,
                                        &win_start, &win_end);
  assert(win_start == 0x555555590000ULL &&
         win_end == 0x5555555a0000ULL + LUPINE_PAGEABLE_HEAP_ABOVE_BYTES);
  assert(lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                            0x7f0000101000ULL, &vma));
  assert(!vma.writable && vma.pathname == "/tmp/weights.bin");
  assert(lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                            0x7f0000200500ULL, &vma));

  // ELF segments, guard pages, /dev/nvidia0, .so data, [stack], [vvar]
  // rejected:
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x555555554100ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x555555557000ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x555555560100ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x7f0000051000ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x7f0000300100ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x7f0000400100ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x7ffffffef000ULL, &vma));
  assert(!lupine_find_mirrorable_vma_in_maps(fake_maps.data(), fake_maps.size(),
                                             0x7ffff7ffb000ULL, &vma));

  // Non-zero page scan skips zero pages and coalesces contiguous non-zero
  // pages.
  std::vector<unsigned char> sparse(page * 5, 0);
  sparse[page + 17] = 1;
  sparse[page * 2 + 3] = 2;
  sparse[page * 4 + 9] = 3;
  std::vector<lupine_byte_span> spans;
  lupine_collect_nonzero_page_spans(sparse.data(), sparse.size(), page, &spans);
  assert(spans.size() == 2);
  assert(spans[0].offset == page && spans[0].bytes == page * 2);
  assert(spans[1].offset == page * 4 && spans[1].bytes == page);

  // Byte-exact diff writeback preserves concurrent CPU edits on sibling bytes.
  std::vector<unsigned char> client(128, 0x33);
  std::vector<unsigned char> snap = client;
  std::vector<unsigned char> after = snap;
  after[10] = 0xAA;
  after[11] = 0xBB;
  client[0] = 0x99;
  client[9] = 0x88;
  client[12] = 0x77;
  assert(lupine_apply_diff_writeback(client.data(), snap.data(), after.data(),
                                     client.size(), true) == 2);
  assert(client[10] == 0xAA && client[11] == 0xBB);
  assert(client[0] == 0x99 && client[9] == 0x88 && client[12] == 0x77);
  assert(snap[10] == 0xAA && snap[11] == 0xBB && snap[0] == 0x33);

  // Dirty span detection finds only exact CPU-modified runs.
  lupine_collect_dirty_spans(client.data(), snap.data(), client.size(), &spans);
  assert(spans.size() == 3);
  assert(spans[0].offset == 0 && spans[0].bytes == 1);
  assert(spans[1].offset == 9 && spans[1].bytes == 1);
  assert(spans[2].offset == 12 && spans[2].bytes == 1);
}

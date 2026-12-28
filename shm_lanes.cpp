#include "shm_lanes.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "rpc.h"

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

constexpr uint32_t kMagic = 0x324c534c;
constexpr uint32_t kSlots = 64;
constexpr uint64_t kRingBytes = uint64_t{256} << 10;
// A client lane may run ahead of its ring by HTTP/2's receive window.
constexpr size_t kOverflowBytes = LUPINE_FF_STAGING_WINDOW_BYTES;
// As long as an HTTP/2 lane watches for its next bytes before sleeping.
constexpr auto kSpin = std::chrono::microseconds(50);
// A client waiting for an answer spins as CUDA does by default: the GPU reads
// lines a parked core holds several times slower.
constexpr auto kAnswerSpin = std::chrono::microseconds(2000);

static_assert(std::atomic<uint32_t>::is_always_lock_free &&
                  std::atomic<uint64_t>::is_always_lock_free,
              "the rings are shared between processes");

struct alignas(64) ring_ctl {
  std::atomic<uint64_t> head;
  // NUMA node of the thread that last wrote, or -1; read along with head.
  std::atomic<int32_t> writer_node;
  alignas(64) std::atomic<uint64_t> tail;
  alignas(64) std::atomic<uint32_t> data_seq;
  std::atomic<uint32_t> reader_sleeping;
  std::atomic<uint32_t> space_seq;
  std::atomic<uint32_t> writer_sleeping;
  std::atomic<uint32_t> ended;
};

struct alignas(64) slot_ctl {
  // 0 free, 1 open, 2 being opened by the client.
  std::atomic<uint32_t> state;
  std::atomic<uint32_t> generation;
  ring_ctl up;
  ring_ctl down;
};

struct alignas(64) region_header {
  uint32_t magic;
  uint32_t slots;
  uint64_t ring_bytes;
  std::atomic<uint32_t> doorbell;
  std::atomic<uint32_t> closed;
  // Previously zero-filled memfd padding. Old peers keep HTTP/2 on zstd.
  uint64_t netns_inode;
};
static_assert(sizeof(region_header) == 64, "preserve shared slot offsets");

#ifdef __linux__
uint64_t network_namespace_inode() {
  struct stat ns{};
  return stat("/proc/thread-self/ns/net", &ns) == 0 ? ns.st_ino : 0;
}
#endif

constexpr size_t kControlBytes =
    (sizeof(region_header) + sizeof(slot_ctl) * kSlots + 4095) & ~size_t{4095};

// A client slot's bytes that did not fit in its ring yet, in order.
struct overflow {
  std::mutex mutex;
  std::condition_variable drained;
  std::deque<std::vector<unsigned char>> chunks;
  size_t front_offset = 0;
  size_t bytes = 0;
  bool end_pending = false;
  bool pumping = false;
  std::thread pump;
};

struct lanes {
  unsigned char *base = nullptr;
  bool server = false;
  conn_t *conn = nullptr;
  std::mutex mutex;
  // -1 for a lane that is on HTTP/2.
  std::unordered_map<uint64_t, int32_t> by_lane;
  overflow pending[kSlots];
  // Server watcher only.
  uint32_t offered[kSlots] = {};
  std::thread watcher;

  region_header *header() { return reinterpret_cast<region_header *>(base); }
  slot_ctl *slot(uint32_t index) {
    return reinterpret_cast<slot_ctl *>(base + sizeof(region_header)) + index;
  }
  unsigned char *ring(uint32_t index, bool up) {
    return base + kControlBytes + (2 * index + (up ? 0 : 1)) * kRingBytes;
  }
};

lanes *lanes_of(conn_t *conn) {
  return conn == nullptr ? nullptr
                         : static_cast<lanes *>(__atomic_load_n(
                               &conn->shm_lanes, __ATOMIC_ACQUIRE));
}

int32_t stream_of(uint32_t generation, uint32_t index) {
  return LUPINE_SHM_LANE_STREAM_BASE +
         static_cast<int32_t>(((generation & 0xffff) << 6) | index);
}

uint32_t index_of(int32_t stream_id) {
  return static_cast<uint32_t>(stream_id - LUPINE_SHM_LANE_STREAM_BASE) & 63;
}

uint32_t generation_of(int32_t stream_id) {
  return (static_cast<uint32_t>(stream_id - LUPINE_SHM_LANE_STREAM_BASE) >> 6) &
         0xffff;
}

#if defined(__linux__)
struct numa_map {
  std::vector<int> node_of_cpu;
  std::vector<cpu_set_t> cpus_of_node;
};

// Empty on a host with one node.
const numa_map &numa() {
  static const numa_map map = [] {
    numa_map m;
    for (int node = 0;; ++node) {
      std::string path =
          "/sys/devices/system/node/node" + std::to_string(node) + "/cpulist";
      FILE *f = fopen(path.c_str(), "r");
      if (f == nullptr) {
        break;
      }
      cpu_set_t cpus;
      CPU_ZERO(&cpus);
      int first = 0;
      while (fscanf(f, "%d", &first) == 1) {
        int last = first;
        int next = fgetc(f);
        if (next == '-' && fscanf(f, "%d", &last) == 1) {
          next = fgetc(f);
        }
        for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu) {
          CPU_SET(cpu, &cpus);
          if (static_cast<size_t>(cpu) >= m.node_of_cpu.size()) {
            m.node_of_cpu.resize(cpu + 1, -1);
          }
          m.node_of_cpu[cpu] = node;
        }
        if (next != ',') {
          break;
        }
      }
      fclose(f);
      m.cpus_of_node.push_back(cpus);
    }
    if (m.cpus_of_node.size() < 2) {
      m = numa_map();
    }
    return m;
  }();
  return map;
}
#endif

int current_node() {
#if defined(__linux__)
  const numa_map &m = numa();
  int cpu = m.node_of_cpu.empty() ? -1 : sched_getcpu();
  return cpu >= 0 && static_cast<size_t>(cpu) < m.node_of_cpu.size()
             ? m.node_of_cpu[cpu]
             : -1;
#else
  return -1;
#endif
}

// Left alone, the scheduler spreads a spinning lane thread and its spinning
// client across sockets, which costs about 1 us a round trip.
void follow_node(int node) {
#if defined(__linux__)
  thread_local int followed = -1;
  thread_local std::chrono::steady_clock::time_point moved;
  if (node < 0 || node == followed) {
    return;
  }
  const numa_map &m = numa();
  auto now = std::chrono::steady_clock::now();
  if (static_cast<size_t>(node) >= m.cpus_of_node.size() ||
      (followed != -1 && now - moved < std::chrono::milliseconds(10))) {
    return;
  }
  static const cpu_set_t allowed = [] {
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0) {
      CPU_ZERO(&cpus);
    }
    return cpus;
  }();
  cpu_set_t target;
  CPU_AND(&target, &allowed, &m.cpus_of_node[node]);
  if (CPU_COUNT(&target) != 0) {
    sched_setaffinity(0, sizeof(target), &target);
  }
  followed = node;
  moved = now;
#else
  (void)node;
#endif
}

void futex_wait(std::atomic<uint32_t> *word, uint32_t expected) {
#if defined(__linux__)
  // Bounded, so a wake that never comes is not waited on forever.
  timespec timeout = {0, 100 * 1000 * 1000};
  syscall(SYS_futex, reinterpret_cast<uint32_t *>(word), FUTEX_WAIT, expected,
          &timeout, nullptr, 0);
#else
  (void)word, (void)expected;
#endif
}

void futex_wake(std::atomic<uint32_t> *word) {
#if defined(__linux__)
  syscall(SYS_futex, reinterpret_cast<uint32_t *>(word), FUTEX_WAKE, INT_MAX,
          nullptr, nullptr, 0);
#else
  (void)word;
#endif
}

void bump(std::atomic<uint32_t> &seq) {
  seq.fetch_add(1, std::memory_order_release);
  futex_wake(&seq);
}

bool closed(lanes &l) {
  return l.header()->closed.load(std::memory_order_acquire) != 0;
}

// Spins, then sleeps until `ready`; false once the lanes are closed.
template <typename Ready>
bool wait_for(lanes &l, std::atomic<uint32_t> &seq,
              std::atomic<uint32_t> &sleeping, Ready ready,
              std::chrono::microseconds spin_for = kSpin) {
  auto deadline = std::chrono::steady_clock::now() + spin_for;
  for (uint32_t spin = 1;; ++spin) {
    if (ready()) {
      return true;
    }
    lupine_cpu_relax();
    if ((spin & 63) == 0 &&
        (closed(l) || std::chrono::steady_clock::now() >= deadline)) {
      break;
    }
  }
  for (;;) {
    if (ready()) {
      return true;
    }
    if (closed(l)) {
      return false;
    }
    uint32_t seen = seq.load(std::memory_order_acquire);
    sleeping.store(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!ready()) {
      futex_wait(&seq, seen);
    }
    sleeping.store(0, std::memory_order_relaxed);
  }
}

void publish_head(ring_ctl &r, uint64_t head) {
  r.head.store(head, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (r.reader_sleeping.load(std::memory_order_relaxed) != 0) {
    bump(r.data_seq);
  }
}

void publish_tail(ring_ctl &r, uint64_t tail) {
  r.tail.store(tail, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (r.writer_sleeping.load(std::memory_order_relaxed) != 0) {
    bump(r.space_seq);
  }
}

void copy_in(unsigned char *ring, uint64_t at, const unsigned char *data,
             size_t size) {
  size_t offset = static_cast<size_t>(at % kRingBytes);
  size_t first = std::min<size_t>(size, kRingBytes - offset);
  memcpy(ring + offset, data, first);
  memcpy(ring, data + first, size - first);
}

void copy_out(const unsigned char *ring, uint64_t at, unsigned char *data,
              size_t size) {
  size_t offset = static_cast<size_t>(at % kRingBytes);
  size_t first = std::min<size_t>(size, kRingBytes - offset);
  memcpy(data, ring + offset, first);
  memcpy(data + first, ring, size - first);
}

void reset(ring_ctl &r) {
  r.head.store(0, std::memory_order_relaxed);
  r.writer_node.store(-1, std::memory_order_relaxed);
  r.tail.store(0, std::memory_order_relaxed);
  r.reader_sleeping.store(0, std::memory_order_relaxed);
  r.writer_sleeping.store(0, std::memory_order_relaxed);
  r.ended.store(0, std::memory_order_relaxed);
}

void end(ring_ctl &r) {
  r.ended.store(1, std::memory_order_release);
  bump(r.data_seq);
}

// The peer writes the far counter; an impossible one fails the lanes.
bool sane(lanes &l, uint64_t used) {
  if (used <= kRingBytes) {
    return true;
  }
  lupine_shm_lanes_wake(l.conn);
  return false;
}

int ring_read(lanes &l, ring_ctl &r, const unsigned char *ring,
              unsigned char *out, size_t size, size_t *ahead) {
  size_t want = size + (ahead != nullptr ? *ahead : 0);
  size_t copied = 0;
  uint64_t tail = r.tail.load(std::memory_order_relaxed);
  for (;;) {
    uint64_t head = r.head.load(std::memory_order_acquire);
    if (!sane(l, head - tail)) {
      return -1;
    }
    size_t taken =
        static_cast<size_t>(std::min<uint64_t>(head - tail, want - copied));
    if (taken != 0) {
      copy_out(ring, tail, out + copied, taken);
      tail += taken;
      copied += taken;
      publish_tail(r, tail);
    }
    if (copied >= size) {
      break;
    }
    uint32_t ended_state = r.ended.load(std::memory_order_acquire);
    if (ended_state != 0 && r.head.load(std::memory_order_acquire) == tail) {
      return ended_state == 2 ? LUPINE_RPC_HTTP2_STREAM_REFUSED
                              : LUPINE_RPC_HTTP2_STREAM_END;
    }
    if (!wait_for(
            l, r.data_seq, r.reader_sleeping,
            [&] {
              return r.head.load(std::memory_order_acquire) != tail ||
                     r.ended.load(std::memory_order_acquire) != 0;
            },
            l.server ? kSpin : kAnswerSpin)) {
      return -1;
    }
  }
  if (ahead != nullptr) {
    *ahead = copied - size;
  }
  return 0;
}

// Takes a drained cursor's next bytes; false when that fails.
bool refill(rpc_write_cursor &cursor) {
  int refilled = cursor.refill(cursor.refill_context, &cursor);
  if (refilled == 0) {
    cursor.refill = nullptr;
  }
  return refilled >= 0;
}

// Moves what fits of `data` into the ring at `head`; false on a bad tail.
bool fill(lanes &l, ring_ctl &r, unsigned char *ring, uint64_t &head,
          const unsigned char *data, size_t size, size_t *moved) {
  uint64_t used = head - r.tail.load(std::memory_order_acquire);
  if (!sane(l, used)) {
    return false;
  }
  *moved = static_cast<size_t>(std::min<uint64_t>(kRingBytes - used, size));
  copy_in(ring, head, data, *moved);
  head += *moved;
  return true;
}

void pump(lanes *l, uint32_t index) {
  slot_ctl *slot = l->slot(index);
  overflow &queued = l->pending[index];
  unsigned char *ring = l->ring(index, true);
  std::unique_lock<std::mutex> lock(queued.mutex);
  for (;;) {
    uint64_t head = slot->up.head.load(std::memory_order_relaxed);
    bool open = true;
    while (open && !queued.chunks.empty()) {
      std::vector<unsigned char> &front = queued.chunks.front();
      size_t moved = 0;
      open = fill(*l, slot->up, ring, head, front.data() + queued.front_offset,
                  front.size() - queued.front_offset, &moved);
      queued.front_offset += moved;
      queued.bytes -= moved;
      if (queued.front_offset != front.size()) {
        break;
      }
      queued.chunks.pop_front();
      queued.front_offset = 0;
    }
    publish_head(slot->up, head);
    queued.drained.notify_all();
    if (open && queued.chunks.empty()) {
      if (queued.end_pending) {
        end(slot->up);
      }
      queued.pumping = false;
      return;
    }
    if (open) {
      lock.unlock();
      open = wait_for(*l, slot->up.space_seq, slot->up.writer_sleeping, [&] {
        return head - slot->up.tail.load(std::memory_order_acquire) !=
               kRingBytes;
      });
      lock.lock();
    }
    if (!open) {
      queued.chunks.clear();
      queued.bytes = 0;
      queued.pumping = false;
      queued.drained.notify_all();
      return;
    }
  }
}

// Under the overflow's lock.
bool start_pump(lanes &l, uint32_t index, overflow &queued) {
  if (queued.pumping) {
    return true;
  }
  if (queued.pump.joinable()) {
    queued.pump.join();
  }
  try {
    queued.pump = std::thread(pump, &l, index);
  } catch (...) {
    return false;
  }
  queued.pumping = true;
  return true;
}

// Answers wait for room. Requests spill to the overflow queue because
// waiting for a server reader under the client's write lock can deadlock.
int ring_write(lanes &l, uint32_t index, slot_ctl &slot,
               rpc_write_cursor *cursors, size_t count) {
  ring_ctl &r = l.server ? slot.down : slot.up;
  unsigned char *ring = l.ring(index, !l.server);
  overflow &queued = l.pending[index];
  std::unique_lock<std::mutex> lock(queued.mutex, std::defer_lock);
  if (!l.server) {
    lock.lock();
    int node = current_node();
    if (r.writer_node.load(std::memory_order_relaxed) != node) {
      r.writer_node.store(node, std::memory_order_relaxed);
    }
  }
  uint64_t head = r.head.load(std::memory_order_relaxed);
  uint64_t published = head;
  auto publish = [&] {
    if (published != head) {
      publish_head(r, head);
      published = head;
    }
  };
  for (size_t i = 0; i < count; ++i) {
    auto &cursor = cursors[i];
    while (cursor.pending()) {
      if (!cursor.size) {
        if (!refill(cursor)) {
          return -1;
        }
        continue;
      }
      size_t moved = 0;
      if ((l.server || !queued.bytes) &&
          !fill(l, r, ring, head, cursor.data, cursor.size, &moved)) {
        return -1;
      }
      if (!moved && !l.server && queued.bytes < kOverflowBytes) {
        moved = std::min(cursor.size, kOverflowBytes - queued.bytes);
        queued.chunks.emplace_back(cursor.data, cursor.data + moved);
        queued.bytes += moved;
      }
      if (!moved) {
        publish();
        if (l.server) {
          if (!wait_for(l, r.space_seq, r.writer_sleeping, [&] {
                return head - r.tail.load(std::memory_order_acquire) !=
                       kRingBytes;
              })) {
            return -1;
          }
        } else {
          if (!start_pump(l, index, queued)) {
            return -1;
          }
          queued.drained.wait(lock, [&] {
            return queued.bytes < kOverflowBytes || !queued.pumping;
          });
          if (closed(l) || (!queued.pumping && queued.bytes != 0)) {
            return -1;
          }
          published = head = r.head.load(std::memory_order_relaxed);
        }
        continue;
      }
      cursor.data += moved;
      cursor.size -= moved;
    }
  }
  publish();
  return l.server || !queued.bytes || start_pump(l, index, queued) ? 0 : -1;
}

void watch(lanes *l) {
  for (;;) {
    uint32_t bell = l->header()->doorbell.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < kSlots; ++i) {
      slot_ctl *slot = l->slot(i);
      if (slot->state.load(std::memory_order_acquire) != 1) {
        continue;
      }
      uint32_t generation = slot->generation.load(std::memory_order_acquire);
      if (l->offered[i] != generation) {
        l->offered[i] = generation;
        rpc_http2_offer_stream(l->conn, stream_of(generation, i));
      }
    }
    if (closed(*l)) {
      return;
    }
    futex_wait(&l->header()->doorbell, bell);
  }
}

// The slot `stream_id` names, if it is still that stream's.
slot_ctl *slot_for(lanes *l, int32_t stream_id) {
  if (l == nullptr || !lupine_shm_lane_stream(stream_id)) {
    return nullptr;
  }
  slot_ctl *slot = l->slot(index_of(stream_id));
  return (slot->generation.load(std::memory_order_acquire) & 0xffff) ==
                 generation_of(stream_id)
             ? slot
             : nullptr;
}

} // namespace

size_t lupine_shm_lanes_region_bytes() {
  return kControlBytes + kSlots * 2 * kRingBytes;
}

int lupine_shm_lanes_server_create(conn_t *conn) {
#if defined(__linux__)
  if (conn == nullptr) {
    return -1;
  }
  size_t bytes = lupine_shm_lanes_region_bytes();
  int fd = static_cast<int>(
      syscall(SYS_memfd_create, "lupine-shm-lanes", MFD_CLOEXEC));
  if (fd < 0) {
    return -1;
  }
  void *base =
      ftruncate(fd, static_cast<off_t>(bytes)) == 0
          ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
          : MAP_FAILED;
  if (base == MAP_FAILED) {
    close(fd);
    return -1;
  }
  auto *l = new lanes();
  l->base = static_cast<unsigned char *>(base);
  l->server = true;
  l->conn = conn;
  l->header()->magic = kMagic;
  l->header()->slots = kSlots;
  l->header()->ring_bytes = kRingBytes;
  l->header()->netns_inode = network_namespace_inode();
  __atomic_store_n(&conn->shm_lanes, l, __ATOMIC_RELEASE);
  return fd;
#else
  (void)conn;
  return -1;
#endif
}

void lupine_shm_lanes_serve(conn_t *conn) {
  lanes *l = lanes_of(conn);
  if (l == nullptr || !l->server || l->watcher.joinable()) {
    return;
  }
  try {
    l->watcher = std::thread(watch, l);
  } catch (...) {
    // Nothing would serve the lanes the client opens.
    lupine_shm_lanes_wake(conn);
  }
}

bool lupine_shm_lanes_client_attach(conn_t *conn, int fd, size_t bytes) {
#if defined(__linux__)
  if (conn == nullptr || bytes != lupine_shm_lanes_region_bytes()) {
    return false;
  }
  void *base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (base == MAP_FAILED) {
    return false;
  }
  auto *header = static_cast<region_header *>(base);
  if (header->magic != kMagic || header->slots != kSlots ||
      header->ring_bytes != kRingBytes ||
      header->closed.load(std::memory_order_acquire) != 0) {
    munmap(base, bytes);
    return false;
  }
  auto *l = new lanes();
  l->base = static_cast<unsigned char *>(base);
  l->conn = conn;
  // The authenticated descriptor transfer already establishes a common host.
  // A mounted Unix socket, unlike an abstract one, can cross net namespaces.
  const uint64_t peer = header->netns_inode;
  conn->hairpin = peer != 0 && peer == network_namespace_inode();
  __atomic_store_n(&conn->shm_lanes, l, __ATOMIC_RELEASE);
  return true;
#else
  (void)conn, (void)fd, (void)bytes;
  return false;
#endif
}

void lupine_shm_lanes_wake(conn_t *conn) {
  lanes *l = lanes_of(conn);
  if (l == nullptr) {
    return;
  }
  l->header()->closed.store(1, std::memory_order_release);
  bump(l->header()->doorbell);
  for (uint32_t i = 0; i < kSlots; ++i) {
    slot_ctl *slot = l->slot(i);
    for (ring_ctl *r : {&slot->up, &slot->down}) {
      bump(r->data_seq);
      bump(r->space_seq);
    }
  }
}

void lupine_shm_lanes_stop(conn_t *conn) {
  lanes *l = lanes_of(conn);
  if (l == nullptr) {
    return;
  }
  lupine_shm_lanes_wake(conn);
  if (l->watcher.joinable()) {
    l->watcher.join();
  }
  for (overflow &queued : l->pending) {
    std::thread pump;
    {
      std::lock_guard<std::mutex> lock(queued.mutex);
      pump = std::move(queued.pump);
    }
    if (pump.joinable()) {
      pump.join();
    }
  }
}

void lupine_shm_lanes_destroy(conn_t *conn) {
  lanes *l = lanes_of(conn);
  if (l == nullptr) {
    return;
  }
  lupine_shm_lanes_stop(conn);
  __atomic_store_n(&conn->shm_lanes, nullptr, __ATOMIC_RELEASE);
#if defined(__linux__)
  munmap(l->base, lupine_shm_lanes_region_bytes());
#endif
  delete l;
}

int32_t lupine_shm_lane_for(conn_t *conn, uint64_t lane_id) {
  lanes *l = lanes_of(conn);
  // The host-writes lane is every thread's and carries bulk data.
  if (l == nullptr || l->server || lane_id == ~uint64_t{0}) {
    return -1;
  }
  std::lock_guard<std::mutex> lock(l->mutex);
  // A lane keeps its stream even once closed, so its calls fail: moved to a
  // new stream, they would run on a server thread without its context.
  auto existing = l->by_lane.find(lane_id);
  if (existing != l->by_lane.end()) {
    return existing->second;
  }
  if (closed(*l)) {
    return -1;
  }
  for (uint32_t i = 0; i < kSlots; ++i) {
    slot_ctl *slot = l->slot(i);
    uint32_t free_state = 0;
    if (!slot->state.compare_exchange_strong(free_state, 2,
                                             std::memory_order_acq_rel)) {
      continue;
    }
    {
      overflow &queued = l->pending[i];
      std::lock_guard<std::mutex> queued_lock(queued.mutex);
      queued.end_pending = false;
    }
    reset(slot->up);
    reset(slot->down);
    uint32_t generation = slot->generation.load(std::memory_order_relaxed) + 1;
    slot->generation.store(generation, std::memory_order_release);
    slot->state.store(1, std::memory_order_release);
    bump(l->header()->doorbell);
    int32_t stream_id = stream_of(generation, i);
    l->by_lane.emplace(lane_id, stream_id);
    return stream_id;
  }
  l->by_lane.emplace(lane_id, -1);
  return -1;
}

void lupine_shm_lane_terminate(conn_t *conn, uint64_t lane_id) {
  lanes *l = lanes_of(conn);
  if (l == nullptr || l->server) {
    return;
  }
  std::lock_guard<std::mutex> lock(l->mutex);
  auto existing = l->by_lane.find(lane_id);
  if (existing == l->by_lane.end()) {
    return;
  }
  if (slot_ctl *slot = slot_for(l, existing->second)) {
    overflow &queued = l->pending[index_of(existing->second)];
    std::lock_guard<std::mutex> queued_lock(queued.mutex);
    if (queued.pumping) {
      queued.end_pending = true;
    } else {
      end(slot->up);
    }
    // If the server rejected this slot, release it back to free now that the
    // owning client thread is terminating and no longer reads from it.
    uint32_t rejected_state = 3;
    (void)slot->state.compare_exchange_strong(rejected_state, 0,
                                              std::memory_order_acq_rel);
  }
  l->by_lane.erase(existing);
}

int lupine_shm_lane_read(conn_t *conn, int32_t stream_id, void *data,
                         size_t size, size_t *ahead) {
  lanes *l = lanes_of(conn);
  slot_ctl *slot = slot_for(l, stream_id);
  if (slot == nullptr) {
    return -1;
  }
  bool up = l->server;
  int read = ring_read(*l, up ? slot->up : slot->down,
                       l->ring(index_of(stream_id), up),
                       static_cast<unsigned char *>(data), size, ahead);
  if (up && read == 0) {
    follow_node(slot->up.writer_node.load(std::memory_order_relaxed));
  }
  return read;
}

int lupine_shm_lane_write(conn_t *conn, int32_t stream_id,
                          rpc_write_cursor *cursors, size_t count) {
  lanes *l = lanes_of(conn);
  slot_ctl *slot = slot_for(l, stream_id);
  if (slot == nullptr || closed(*l) ||
      (!l->server && slot->state.load(std::memory_order_acquire) == 3)) {
    return -1;
  }
  return ring_write(*l, index_of(stream_id), *slot, cursors, count);
}

int lupine_shm_lane_end(conn_t *conn, int32_t stream_id) {
  lanes *l = lanes_of(conn);
  slot_ctl *slot = slot_for(l, stream_id);
  if (slot == nullptr || !l->server) {
    return -1;
  }
  end(slot->down);
  // The lane's worker is done with the slot; the client may open it again.
  slot->state.store(0, std::memory_order_release);
  return 0;
}

int lupine_shm_lane_reject(conn_t *conn, int32_t stream_id) {
  lanes *l = lanes_of(conn);
  slot_ctl *slot = slot_for(l, stream_id);
  if (slot == nullptr || !l->server) {
    return -1;
  }
  // Mark state=3 (rejected) rather than 0 (free) so another client thread
  // cannot reuse and reset this slot before the rejected reader observes
  // down.ended == 2. lupine_shm_lane_terminate returns state 3 to 0.
  slot->state.store(3, std::memory_order_release);
  slot->down.ended.store(2, std::memory_order_release);
  bump(slot->down.data_seq);
  return 0;
}

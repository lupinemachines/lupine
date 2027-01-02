// Server-side copy machinery: the staging pools the device copies stage
// through, the lifetime rules that tie those pools to a context, and the
// chunked host-to-device and device-to-host loops. HTTP content compression
// is handled transparently by the transport.
#include <cuda.h>

#include "codegen/gen_rpc_ids.h"
#include "cuda_compat.h"
#include "cuda_server.h"
#include "cuda_server_memcpy.h"
#include "dma_evict.h"
#include "ops/smemcpy_module.h"
#include "raw_io.h"
#include "rpc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#endif

#include "lupine_log.h"
#include "quota.h"

extern "C" CUresult CUDAAPI cuCtxCreate_v2(CUcontext *context,
                                           unsigned int flags, CUdevice device);

template <typename Fn>
static bool lupine_with_pushed_context(CUcontext context, Fn &&fn) {
  if (context == nullptr || cuCtxPushCurrent_v2(context) != CUDA_SUCCESS) {
    return false;
  }
  fn();
  CUcontext popped = nullptr;
  (void)cuCtxPopCurrent_v2(&popped);
  return true;
}

class lupine_htod_side_effect_ring;

struct lupine_fetch_stream {
  CUcontext context = nullptr;
  CUstream stream = nullptr;

  ~lupine_fetch_stream() {
    if (stream != nullptr) {
      lupine_with_pushed_context(context,
                                 [&] { (void)cuStreamDestroy_v2(stream); });
    }
  }
};

class lupine_htod_pipeline;

struct lupine_staging_state {
  conn_t *conn = nullptr;
  std::mutex lifecycle_mutex;
  std::mutex mutex;
  std::condition_variable condition;
  bool staging_operation_active = false;
  std::unordered_map<CUdevice, CUcontext> primary_contexts;
  std::unordered_set<CUcontext> created_contexts;
  std::unordered_set<CUcontext> teardown_contexts;
  std::unordered_set<CUdevice> teardown_devices;
  std::unordered_map<CUcontext, std::shared_ptr<lupine_htod_side_effect_ring>>
      htod_rings;
  std::unordered_map<CUcontext, std::shared_ptr<lupine_fetch_stream>>
      fetch_streams;
  std::unordered_map<CUcontext, std::shared_ptr<lupine_htod_pipeline>>
      htod_pipelines;
};

struct lupine_staging_registry {
  std::mutex mutex;
  std::unordered_map<conn_t *, std::unique_ptr<lupine_staging_state>> states;
};

static lupine_staging_registry &lupine_staging_states() {
  return lupine_leaked<lupine_staging_registry>([] {});
}

static lupine_staging_state *lupine_staging_state_for(conn_t *conn) {
  if (conn == nullptr) {
    return nullptr;
  }
  auto &reg = lupine_staging_states();
  std::lock_guard<std::mutex> lock(reg.mutex);
  auto it = reg.states.find(conn);
  return it == reg.states.end() ? nullptr : it->second.get();
}

// Called with state.mutex held. Runtime-created primary contexts
// normally pass through cuDevicePrimaryCtxRetain, but some clients establish
// them through other entry points. Explicitly created contexts are excluded.
static void lupine_note_inferred_primary_context(lupine_staging_state &state,
                                                 CUcontext context,
                                                 CUdevice device) {
  if (context == nullptr || state.created_contexts.count(context) != 0) {
    return;
  }
  state.primary_contexts[device] = context;
}

static CUresult lupine_current_htod_context(conn_t *conn,
                                            lupine_staging_state **state,
                                            CUcontext *context,
                                            CUdevice *device) {
  *state = lupine_staging_state_for(conn);
  if (*state == nullptr) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  CUresult result = cuCtxGetCurrent(context);
  if (result == CUDA_SUCCESS && *context == nullptr) {
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  return result == CUDA_SUCCESS ? cuCtxGetDevice(device) : result;
}

// Holds the connection's staging for one copy on the current context, which
// is not being torn down; `result` says whether it was acquired.
struct lupine_staging_operation {
  explicit lupine_staging_operation(conn_t *conn) {
    result = lupine_current_htod_context(conn, &state, &context, &device);
    if (result != CUDA_SUCCESS) {
      return;
    }
    std::unique_lock<std::mutex> lock(state->mutex);
    auto tearing_down = [&] {
      return state->teardown_contexts.count(context) != 0 ||
             state->teardown_devices.count(device) != 0;
    };
    state->condition.wait(lock, [&] {
      return !state->staging_operation_active || tearing_down();
    });
    if (tearing_down()) {
      result = CUDA_ERROR_INVALID_CONTEXT;
      return;
    }
    state->staging_operation_active = true;
    lupine_note_inferred_primary_context(*state, context, device);
  }

  ~lupine_staging_operation() {
    if (result != CUDA_SUCCESS) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      state->staging_operation_active = false;
    }
    state->condition.notify_all();
  }

  CUresult result;
  lupine_staging_state *state = nullptr;
  CUcontext context = nullptr;
  CUdevice device = 0;
};

// What a capture's host-to-device side effects are keyed by: the graph it
// builds, and the streams and events joined to it while it runs. Monotonic
// non-zero IDs (0 = none) avoid per-capture heap allocations and leaks.
static lupine_capture_id lupine_next_capture_id() {
  static std::atomic<lupine_capture_id> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

template <typename K, typename V> struct lupine_tracked_map {
  std::atomic<size_t> count{0};
  std::mutex mutex;
  std::unordered_map<K, V> entries;

  bool find(const K &key, V &out) {
    if (count.load(std::memory_order_acquire) == 0)
      return false;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = entries.find(key);
    return it != entries.end() && (out = it->second, true);
  }
  void insert_or_assign(const K &key, V value) {
    V replaced;
    std::lock_guard<std::mutex> lock(mutex);
    auto &slot = entries[key];
    replaced = std::move(slot), slot = std::move(value);
    count.store(entries.size(), std::memory_order_release);
  }
  void erase(const K &key) {
    if (count.load(std::memory_order_acquire) == 0)
      return;
    V removed;
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = entries.find(key); it != entries.end()) {
      removed = std::move(it->second), entries.erase(it);
      count.store(entries.size(), std::memory_order_release);
    }
  }
};

struct lupine_capture_tracker {
  struct members {
    std::vector<CUstream> streams;
    std::vector<CUevent> events;
  };
  std::atomic<size_t> active_stream_captures{0};
  std::atomic<size_t> active_event_captures{0};
  std::atomic<size_t> tracked_capture_graphs{0};
  std::mutex mutex;
  std::unordered_map<CUstream, lupine_capture_id> stream_to_capture;
  std::unordered_map<CUevent, lupine_capture_id> event_to_capture;
  std::unordered_map<lupine_capture_id, members> capture_members;
  std::unordered_map<CUgraph, lupine_capture_id> graph_to_capture;

  void sync_counts_locked() {
    active_stream_captures.store(stream_to_capture.size(),
                                 std::memory_order_release);
    active_event_captures.store(event_to_capture.size(),
                                std::memory_order_release);
  }
  void erase_capture_locked(lupine_capture_id id) {
    if (auto m = capture_members.find(id); m != capture_members.end()) {
      auto erase_owned = [id](auto &map, const auto &keys) {
        for (auto k : keys)
          if (auto it = map.find(k); it != map.end() && it->second == id)
            map.erase(it);
      };
      erase_owned(stream_to_capture, m->second.streams);
      erase_owned(event_to_capture, m->second.events);
      capture_members.erase(m);
    }
    sync_counts_locked();
  }
};

static lupine_capture_tracker &lupine_capture_resources() {
  return lupine_leaked<lupine_capture_tracker>([] {});
}

lupine_capture_id lupine_begin_stream_capture_resources(CUstream stream) {
  lupine_capture_id id = lupine_next_capture_id();
  auto &t = lupine_capture_resources();
  std::lock_guard<std::mutex> lock(t.mutex);
  t.stream_to_capture[stream] = id;
  t.capture_members[id].streams.push_back(stream);
  t.sync_counts_locked();
  return id;
}

static lupine_capture_id lupine_captured_stream_resources(CUstream stream) {
  auto &t = lupine_capture_resources();
  if (t.active_stream_captures.load(std::memory_order_acquire) == 0)
    return 0;
  std::lock_guard<std::mutex> lock(t.mutex);
  auto it = t.stream_to_capture.find(stream);
  return it == t.stream_to_capture.end() ? 0 : it->second;
}

void lupine_discard_stream_capture_resources(lupine_capture_id capture_id) {
  if (capture_id != 0) {
    auto &t = lupine_capture_resources();
    std::lock_guard<std::mutex> lock(t.mutex);
    t.erase_capture_locked(capture_id);
  }
}

void lupine_finish_stream_capture_resources(CUstream stream, CUgraph graph,
                                            bool success) {
  auto &t = lupine_capture_resources();
  if (t.active_stream_captures.load(std::memory_order_acquire) == 0)
    return;
  std::lock_guard<std::mutex> lock(t.mutex);
  auto it = t.stream_to_capture.find(stream);
  if (it == t.stream_to_capture.end() || it->second == 0)
    return;
  lupine_capture_id id = it->second;
  t.erase_capture_locked(id);
  if (success) {
    t.graph_to_capture[graph] = id;
    t.tracked_capture_graphs.store(t.graph_to_capture.size(),
                                   std::memory_order_release);
  }
}

void lupine_record_event_capture_resources(CUevent event, CUstream stream) {
  auto &t = lupine_capture_resources();
  if (t.active_stream_captures.load(std::memory_order_acquire) == 0 &&
      t.active_event_captures.load(std::memory_order_acquire) == 0)
    return;
  std::lock_guard<std::mutex> lock(t.mutex);
  auto sit = t.stream_to_capture.find(stream);
  if (sit == t.stream_to_capture.end()) {
    if (t.event_to_capture.erase(event) != 0)
      t.sync_counts_locked();
    return;
  }
  auto [eit, ins] = t.event_to_capture.emplace(event, sit->second);
  if (ins || eit->second != sit->second) {
    eit->second = sit->second;
    t.capture_members[sit->second].events.push_back(event);
    t.sync_counts_locked();
  }
}

void lupine_forget_event_capture_resources(CUevent event) {
  auto &t = lupine_capture_resources();
  if (t.active_event_captures.load(std::memory_order_acquire) == 0)
    return;
  std::lock_guard<std::mutex> lock(t.mutex);
  if (t.event_to_capture.erase(event) != 0)
    t.sync_counts_locked();
}

void lupine_wait_event_capture_resources(CUstream stream, CUevent event) {
  auto &t = lupine_capture_resources();
  if (t.active_event_captures.load(std::memory_order_acquire) == 0)
    return;
  std::lock_guard<std::mutex> lock(t.mutex);
  if (auto eit = t.event_to_capture.find(event);
      eit != t.event_to_capture.end() &&
      t.stream_to_capture.emplace(stream, eit->second).second) {
    t.capture_members[eit->second].streams.push_back(stream);
    t.sync_counts_locked();
  }
}

static lupine_capture_id lupine_graph_capture_id(CUgraph graph) {
  auto &t = lupine_capture_resources();
  if (t.tracked_capture_graphs.load(std::memory_order_acquire) == 0)
    return 0;
  std::lock_guard<std::mutex> lock(t.mutex);
  auto it = t.graph_to_capture.find(graph);
  return it == t.graph_to_capture.end() ? 0 : it->second;
}

static std::mutex &lupine_dtoh_graph_nodes_mutex() {
  return lupine_leaked<std::mutex>([] {});
}

static auto &lupine_dtoh_node_graph_map() {
  return lupine_leaked<std::unordered_map<CUgraphNode, CUgraph>>([] {});
}

static auto &lupine_dtoh_graph_push_nodes_map() {
  return lupine_leaked<std::unordered_map<CUgraph, std::vector<CUgraphNode>>>(
      [] {});
}

void lupine_clone_graph_resources(CUgraph clone, CUgraph original) {
  auto &tracker = lupine_capture_resources();
  if (tracker.tracked_capture_graphs.load(std::memory_order_acquire) != 0) {
    std::lock_guard<std::mutex> lock(tracker.mutex);
    if (auto it = tracker.graph_to_capture.find(original);
        it != tracker.graph_to_capture.end()) {
      tracker.graph_to_capture[clone] = it->second;
      tracker.tracked_capture_graphs.store(tracker.graph_to_capture.size(),
                                           std::memory_order_release);
    }
  }
  std::vector<CUgraphNode> original_nodes;
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_graph_nodes_mutex());
    auto it = lupine_dtoh_graph_push_nodes_map().find(original);
    if (it != lupine_dtoh_graph_push_nodes_map().end()) {
      original_nodes = it->second;
    }
  }
  if (!original_nodes.empty()) {
    std::vector<CUgraphNode> cloned_nodes;
    for (CUgraphNode orig_push : original_nodes) {
      CUgraphNode cloned_push = nullptr;
      if (cuGraphNodeFindInClone(&cloned_push, orig_push, clone) ==
              CUDA_SUCCESS &&
          cloned_push != nullptr) {
        cloned_nodes.push_back(cloned_push);
      }
    }
    if (!cloned_nodes.empty()) {
      std::lock_guard<std::mutex> lock(lupine_dtoh_graph_nodes_mutex());
      auto &slot = lupine_dtoh_graph_push_nodes_map()[clone];
      for (CUgraphNode cloned_push : cloned_nodes) {
        lupine_dtoh_node_graph_map()[cloned_push] = clone;
        slot.push_back(cloned_push);
      }
    }
  }
}

static void lupine_free_retired_dtoh_staging();

void lupine_erase_graph_resources(CUgraph graph) {
  auto &tracker = lupine_capture_resources();
  if (tracker.tracked_capture_graphs.load(std::memory_order_acquire) != 0) {
    std::lock_guard<std::mutex> lock(tracker.mutex);
    if (tracker.graph_to_capture.erase(graph) != 0) {
      tracker.tracked_capture_graphs.store(tracker.graph_to_capture.size(),
                                           std::memory_order_release);
    }
  }
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_graph_nodes_mutex());
    auto it = lupine_dtoh_graph_push_nodes_map().find(graph);
    if (it != lupine_dtoh_graph_push_nodes_map().end()) {
      for (CUgraphNode push : it->second) {
        lupine_dtoh_node_graph_map().erase(push);
      }
      lupine_dtoh_graph_push_nodes_map().erase(it);
    }
  }
  lupine_free_retired_dtoh_staging();
}

class lupine_htod_pipeline;
// Lets a host buffer, or a pipeline's slots from fill sequence `first`, take
// bulk chunks directly: returns the copy id the client pushes them under, or 0
// when no raw bulk connection is open.
static uint64_t
lupine_open_bulk_landing(unsigned char *host, size_t bytes,
                         lupine_htod_pipeline *pipeline = nullptr,
                         uint32_t first = 0);
// Waits for every byte when `pushed`, then forgets the landing; false when the
// bytes cannot all arrive.
static bool lupine_close_bulk_landing(uint64_t copy_id, bool pushed);

// Pinned staging a one-shot copy lands in, or a graph copy's scratch.
struct lupine_dtoh_staging {
  void *host = nullptr;
  // Zero for heap memory, which needs no pinning bookkeeping.
  size_t capacity = 0;
  unsigned long long buffer_id = 0;
  // Bytes charged to LUPINE_QUOTA_HOST_STAGING_BYTES (0 if uncharged).
  size_t quota_bytes = 0;
  conn_t *conn = nullptr;
};

// A delivery's copy id when it carries no bytes: the copy wrote the server's
// copy of memory the client refreshes on access, so the client marks it stale.
static constexpr uint64_t kLupineDtohInvalidate = ~uint64_t{0};
// The copy id of an event record's completion: client.dst names the event and
// client.pitch the client's stamp for the record.
static constexpr uint64_t kLupineDtohEventDone = ~uint64_t{1};

// A device-to-host copy on its way to the client.
static constexpr uint64_t kPushBulkBit = uint64_t{1} << 62;

struct lupine_dtoh_delivery {
  uint64_t number = 0;
  lupine_host_rows client;
  lupine_dtoh_staging bytes;
  bool invalidate = false;
  // Staging capacity this delivery holds against kLupineDtohPushLimitBytes.
  size_t reserved = 0;
  bool event = false;
};

// Staging held by queued copies, from submission until the bytes are sent.
// Handlers about to queue more device-to-host work wait while this is
// exceeded, so a slow client or a long kernel bounds server memory; a CUDA
// callback never waits.
static constexpr size_t kLupineDtohPushLimitBytes = 256ull << 20;
// Deliveries this large leave over a bulk connection, so they do not hold up
// answers on the session connection.
static constexpr size_t kLupineDtohBulkBytes = 8ull << 20;
// Raw bulk connections cost little to start, so smaller deliveries take them.
static constexpr size_t kLupineDtohRawBulkBytes = 512ull << 10;

// The client asks for a bulk delivery's bytes, a round trip that inline bytes
// do not pay. That pays off only past what the session connection carries in a
// round trip: 4 GB/s for that long, and at most a stock 4 MiB send buffer.
static size_t lupine_dtoh_raw_bulk_threshold(conn_t *conn) {
  size_t threshold = kLupineDtohRawBulkBytes;
#ifdef __linux__
  struct tcp_info info = {};
  socklen_t size = sizeof(info);
  if (getsockopt(conn->connfd, IPPROTO_TCP, TCP_INFO, &info, &size) == 0) {
    threshold =
        std::clamp<size_t>(size_t{info.tcpi_rtt} * 4000, threshold, 4ull << 20);
  }
#else
  (void)conn;
#endif
  return threshold;
}
// Raw bulk connections this client has open.
static std::atomic<int> lupine_raw_bulk_connections{0};
// A tunnel can land pinned uploads too, but does not speak raw DtoH frames.
// Once a lane is lost the session stops accepting landings altogether.
static std::atomic<bool> lupine_tunnel_ready{false};
void lupine_server_tunnel_ready() { lupine_tunnel_ready = true; }

struct lupine_dtoh_push {
  conn_t *conn = nullptr;
  std::mutex mutex;
  std::condition_variable changed;
  std::deque<lupine_dtoh_delivery> queue;
  size_t reserved_bytes = 0;
  bool sending = false;
  // Bulk deliveries whose header is sent and whose readers are not done.
  size_t bulk_outstanding = 0;
  // Set when the push lane is gone: no reader comes for what it published.
  bool stopped = false;
  std::atomic<uint64_t> queued{0};
  std::atomic<uint64_t> assigned{0};
  std::atomic<bool> graph_dtoh{false};
};

// Created by whichever comes first, a copy or the client's push lane, and never
// freed: callbacks still queued on a stream may outlive the connection.
static lupine_dtoh_push *lupine_dtoh_push_for(conn_t *conn) {
  return rpc_dtoh_state<lupine_dtoh_push>(
      conn, [](lupine_dtoh_push *push, conn_t *owner) { push->conn = owner; });
}

uint64_t lupine_dtoh_watermark(conn_t *conn) {
  return lupine_dtoh_push_for(conn)->assigned.load(std::memory_order_acquire);
}

void lupine_dtoh_sync_contexts(conn_t *conn) {
  if (conn == nullptr) {
    return;
  }
  auto *push = static_cast<lupine_dtoh_push *>(
      __atomic_load_n(&conn->dtoh_push, __ATOMIC_ACQUIRE));
  if (push == nullptr || (!push->graph_dtoh.load(std::memory_order_acquire) &&
                          push->assigned.load(std::memory_order_acquire) ==
                              push->queued.load(std::memory_order_acquire))) {
    return;
  }
  std::vector<CUcontext> contexts;
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr) {
    contexts.push_back(current);
  }
  if (lupine_staging_state *state = lupine_staging_state_for(conn)) {
    std::lock_guard<std::mutex> lock(state->mutex);
    auto add_ctx = [&](CUcontext ctx, CUdevice dev, bool has_dev) {
      if (ctx == nullptr || state->teardown_contexts.count(ctx) != 0 ||
          (has_dev && state->teardown_devices.count(dev) != 0)) {
        return;
      }
      if (std::find(contexts.begin(), contexts.end(), ctx) == contexts.end()) {
        contexts.push_back(ctx);
      }
    };
    for (const auto &entry : state->primary_contexts) {
      add_ctx(entry.second, entry.first, true);
    }
    for (CUcontext ctx : state->created_contexts) {
      add_ctx(ctx, 0, false);
    }
  }
  for (CUcontext ctx : contexts) {
    lupine_with_pushed_context(ctx, [] { (void)cuCtxSynchronize(); });
  }
}

static unsigned long long lupine_pinned_buffer_id(void *host) {
  unsigned long long buffer_id = 0;
  return host != nullptr &&
                 cuPointerGetAttribute(
                     &buffer_id, CU_POINTER_ATTRIBUTE_BUFFER_ID,
                     reinterpret_cast<CUdeviceptr>(host)) == CUDA_SUCCESS
             ? buffer_id
             : 0;
}

// Sent staging comes back to a pool, since pinning memory costs more than a
// small copy, and the sender could not free it anyway: freeing pinned memory
// can wait for the device, which may be waiting for a host callback, which may
// be waiting for a delivery. The pool evicts to make room, and what it does not
// keep, and graph scratch, is retired for a handler thread to free. The buffer
// id guards against a context teardown having freed a buffer and its address
// having come back.
static constexpr size_t kLupineDtohPoolBytes = 256ull << 20;
static constexpr size_t kLupineDtohMinStagingBytes = 4096;
static constexpr size_t kLupineDtohPieceBytes = 64ull << 20;

static std::mutex &lupine_dtoh_staging_mutex() {
  return lupine_leaked<std::mutex>([] {});
}

static auto &lupine_dtoh_staging_pool() {
  return lupine_leaked<std::vector<lupine_dtoh_staging>>([] {});
}

static auto &lupine_retired_dtoh_staging() {
  return lupine_leaked<std::vector<lupine_dtoh_staging>>([] {});
}

static size_t lupine_dtoh_pooled_bytes = 0;

static size_t lupine_dtoh_staging_capacity(size_t bytes) {
  size_t capacity = kLupineDtohMinStagingBytes;
  while (capacity < bytes) {
    capacity *= 2;
  }
  return capacity;
}

static CUresult lupine_alloc_dtoh_host(conn_t *conn, CUstream stream,
                                       void **host, size_t bytes) {
  CUresult result = cuMemAllocHost(host, bytes);
  if (result != CUDA_ERROR_INVALID_CONTEXT) {
    return result;
  }
  CUcontext ctx = nullptr;
  if (stream != nullptr && stream != CU_STREAM_LEGACY &&
      stream != CU_STREAM_PER_THREAD &&
      cuStreamGetCtx(stream, &ctx) == CUDA_SUCCESS && ctx != nullptr &&
      cuCtxSetCurrent(ctx) == CUDA_SUCCESS) {
    return cuMemAllocHost(host, bytes);
  }
  if (lupine_staging_state *state = lupine_staging_state_for(conn)) {
    ctx = nullptr;
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      for (const auto &entry : state->primary_contexts) {
        if (entry.second != nullptr &&
            state->teardown_contexts.count(entry.second) == 0 &&
            state->teardown_devices.count(entry.first) == 0) {
          ctx = entry.second;
          break;
        }
      }
      if (ctx == nullptr) {
        for (CUcontext created : state->created_contexts) {
          if (created != nullptr &&
              state->teardown_contexts.count(created) == 0) {
            ctx = created;
            break;
          }
        }
      }
    }
    if (ctx != nullptr && cuCtxSetCurrent(ctx) == CUDA_SUCCESS) {
      return cuMemAllocHost(host, bytes);
    }
  }
  return result;
}

void lupine_evict_dtoh_staging_pool(conn_t *conn) {
  std::vector<lupine_dtoh_staging> evicted;
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_staging_mutex());
    auto &pool = lupine_dtoh_staging_pool();
    for (auto it = pool.begin(); it != pool.end();) {
      if (conn == nullptr || it->conn == conn || it->conn == nullptr) {
        lupine_dtoh_pooled_bytes -= it->capacity;
        evicted.push_back(*it);
        it = pool.erase(it);
      } else {
        ++it;
      }
    }
    auto &retired = lupine_retired_dtoh_staging();
    for (auto it = retired.begin(); it != retired.end();) {
      if (conn == nullptr || it->conn == conn || it->conn == nullptr) {
        evicted.push_back(*it);
        it = retired.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto &entry : evicted) {
    if (entry.buffer_id != 0 &&
        lupine_pinned_buffer_id(entry.host) == entry.buffer_id) {
      (void)cuMemFreeHost(entry.host);
    } else if (entry.buffer_id == 0) {
      std::free(entry.host);
    }
    if (entry.quota_bytes != 0) {
      lupine_quota_release(entry.conn != nullptr ? entry.conn : conn,
                           LUPINE_QUOTA_HOST_STAGING_BYTES, entry.quota_bytes);
    }
  }
}

lupine_quota_guard lupine_acquire_host_staging_guard(conn_t *conn, size_t bytes,
                                                     bool record_rejection) {
  if (!lupine_quota_enabled() || bytes == 0) {
    return lupine_quota_guard(conn, LUPINE_QUOTA_HOST_STAGING_BYTES, 0, true);
  }
  auto guard = lupine_quota_acquire_guard(conn, LUPINE_QUOTA_HOST_STAGING_BYTES,
                                          bytes, false);
  if (guard) {
    return guard;
  }
  // Evict idle pooled buffers before rejecting so pool reuse does not trip
  // tight host staging quotas.
  lupine_evict_dtoh_staging_pool(conn);
  return lupine_quota_acquire_guard(conn, LUPINE_QUOTA_HOST_STAGING_BYTES,
                                    bytes, record_rejection);
}

static lupine_dtoh_staging
lupine_take_dtoh_staging(conn_t *conn, CUstream stream, size_t bytes) {
  size_t capacity = lupine_dtoh_staging_capacity(bytes);
  lupine_dtoh_staging staging;
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_staging_mutex());
    auto &pool = lupine_dtoh_staging_pool();
    auto it = std::find_if(pool.begin(), pool.end(), [&](const auto &entry) {
      return entry.capacity == capacity &&
             (entry.conn == conn || !lupine_quota_enabled());
    });
    if (it != pool.end()) {
      staging = *it;
      *it = pool.back();
      pool.pop_back();
      lupine_dtoh_pooled_bytes -= capacity;
    }
  }
  if (staging.host != nullptr &&
      lupine_pinned_buffer_id(staging.host) == staging.buffer_id) {
    return staging;
  }
  if (staging.quota_bytes != 0) {
    lupine_quota_release(staging.conn != nullptr ? staging.conn : conn,
                         LUPINE_QUOTA_HOST_STAGING_BYTES, staging.quota_bytes);
    staging = {};
  }

  auto pinned_guard = lupine_acquire_host_staging_guard(conn, capacity, true);
  if (pinned_guard) {
    if (lupine_alloc_dtoh_host(conn, stream, &staging.host, capacity) ==
        CUDA_SUCCESS) {
      size_t charged = pinned_guard.amount();
      pinned_guard.commit();
      return {staging.host, capacity, lupine_pinned_buffer_id(staging.host),
              charged, conn};
    }
    pinned_guard.release();
  } else {
    return {nullptr, 0, 0, 0, nullptr};
  }
  auto heap_guard = lupine_acquire_host_staging_guard(conn, bytes, true);
  if (!heap_guard) {
    return {nullptr, 0, 0, 0, nullptr};
  }
  void *heap = std::malloc(bytes);
  if (heap == nullptr && bytes != 0) {
    return {nullptr, 0, 0, 0, nullptr};
  }
  size_t charged = heap_guard.amount();
  heap_guard.commit();
  return {heap, 0, 0, charged, conn};
}

static void lupine_give_back_dtoh_staging(const lupine_dtoh_staging &staging) {
  if (staging.buffer_id == 0) {
    std::free(staging.host);
    if (staging.quota_bytes != 0) {
      lupine_quota_release(staging.conn, LUPINE_QUOTA_HOST_STAGING_BYTES,
                           staging.quota_bytes);
    }
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_dtoh_staging_mutex());
  auto &pool = lupine_dtoh_staging_pool();
  auto &retired = lupine_retired_dtoh_staging();
  if (staging.capacity == 0 || staging.capacity > kLupineDtohPoolBytes) {
    retired.push_back(staging);
    return;
  }
  while (lupine_dtoh_pooled_bytes + staging.capacity > kLupineDtohPoolBytes) {
    lupine_dtoh_pooled_bytes -= pool.front().capacity;
    retired.push_back(pool.front());
    pool.erase(pool.begin());
  }
  pool.push_back(staging);
  lupine_dtoh_pooled_bytes += staging.capacity;
}

static void lupine_free_retired_dtoh_staging() {
  std::vector<lupine_dtoh_staging> retired;
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_staging_mutex());
    retired.swap(lupine_retired_dtoh_staging());
  }
  for (const auto &staging : retired) {
    if (lupine_pinned_buffer_id(staging.host) == staging.buffer_id) {
      (void)cuMemFreeHost(staging.host);
    }
    if (staging.quota_bytes != 0) {
      lupine_quota_release(staging.conn, LUPINE_QUOTA_HOST_STAGING_BYTES,
                           staging.quota_bytes);
    }
  }
}

// What the host function queued behind a copy delivers. A one-shot copy hands
// over the staging it landed in; a graph copy's scratch is rewritten by the
// next replay, so each run snapshots it. With no staging at all, the copy
// wrote the server's copy of memory the client refreshes, which only has to be
// marked stale.
struct lupine_dtoh_push_data {
  lupine_dtoh_push *push = nullptr;
  lupine_host_rows client;
  lupine_dtoh_staging source;
  bool one_shot = true;
  size_t reserved = 0;
  CUgraph graph = nullptr;
  bool event = false;
};

// Numbers the copy and hands it to the push lane. It runs in stream order, so
// anything that observes the stream past this point -- a synchronize, an event,
// a host function on any stream that waited for it -- reads a watermark that
// covers it.
static void CUDA_CB lupine_dtoh_push_callback(void *opaque) {
  auto *data = static_cast<lupine_dtoh_push_data *>(opaque);
  bool invalidate = !data->event && data->source.host == nullptr;
  lupine_dtoh_delivery delivery{0,          data->client,   data->source,
                                invalidate, data->reserved, data->event};
  if (!data->one_shot && !invalidate) {
    size_t bytes = delivery.client.bytes();
    delivery.bytes = {std::malloc(bytes), 0, 0};
    delivery.reserved = bytes;
    if (delivery.bytes.host == nullptr && bytes != 0) {
      // Still numbered, so no client waits for a number never sent, but the
      // next synchronize reports the lost copy.
      lupine_keep_async_error(data->push->conn, CUDA_ERROR_OUT_OF_MEMORY);
      delivery.client = {};
      delivery.reserved = 0;
    } else if (bytes != 0) {
      memcpy(delivery.bytes.host, data->source.host, bytes);
    }
  }
  lupine_dtoh_push *push = data->push;
  {
    std::lock_guard<std::mutex> lock(push->mutex);
    delivery.number = push->assigned.load(std::memory_order_relaxed) + 1;
    if (!data->one_shot) {
      push->reserved_bytes += delivery.reserved;
    }
    push->queue.push_back(delivery);
    push->assigned.store(delivery.number, std::memory_order_release);
  }
  push->changed.notify_all();
  if (data->one_shot) {
    delete data;
  }
}

static void lupine_publish_push_bulk(lupine_dtoh_push *push, uint64_t copy_id,
                                     const lupine_dtoh_delivery &delivery);
static void lupine_retire_push_bulk_all(lupine_dtoh_push *push);
static void lupine_open_push_bulk();
static void lupine_close_push_bulk();
static bool lupine_bulk_lost();
static void lupine_bulk_wake();

// The client opens one lane per connection for its deliveries, saying whether
// it reads large ones over a bulk connection, and sends nothing more on it.
// This handler keeps that lane until the connection closes, sending each
// delivery in number order as {number, copy id, rows}, then the bytes unless
// the bulk connection carries them or the copy id says the delivery has none.
int handle_lupineDtohPush(conn_t *conn) {
  uint64_t bulk_reader = 0;
  if (rpc_read(conn, &bulk_reader, sizeof(bulk_reader)) < 0 ||
      rpc_read_end(conn) < 0) {
    return -1;
  }
  if (bulk_reader != 0) {
    lupine_open_push_bulk();
  }
  int32_t stream_id = rpc_current_http2_stream(conn);
  lupine_dtoh_push *push = lupine_dtoh_push_for(conn);
  std::unique_lock<std::mutex> lock(push->mutex);
  for (;;) {
    push->changed.wait(lock,
                       [&] { return conn->closed || !push->queue.empty(); });
    if (conn->closed) {
      break;
    }
    lupine_dtoh_delivery delivery = push->queue.front();
    push->queue.pop_front();
    push->sending = true;
    lock.unlock();
    size_t bytes = delivery.client.bytes();
    // Invalidations and event completions carry no bytes to read.
    bool bulk = bulk_reader != 0 && !delivery.invalidate && !delivery.event &&
                !lupine_bulk_lost() &&
                bytes >= (lupine_raw_bulk_connections.load() != 0
                              ? lupine_dtoh_raw_bulk_threshold(conn)
                              : kLupineDtohBulkBytes) &&
                delivery.client.height == 1 && delivery.client.depth == 1;
    uint64_t copy_id = delivery.event        ? kLupineDtohEventDone
                       : delivery.invalidate ? kLupineDtohInvalidate
                       : bulk                ? kPushBulkBit | delivery.number
                                             : 0;
    rpc_write_cursor cursors[] = {
        rpc_write_cursor(&delivery.number, sizeof(delivery.number)),
        rpc_write_cursor(&copy_id, sizeof(copy_id)),
        rpc_write_cursor(&delivery.client, sizeof(delivery.client)),
        rpc_write_cursor(delivery.bytes.host,
                         bulk || delivery.invalidate ? 0 : bytes)};
    // A bulk delivery is ready for its readers before its header leaves. The
    // worker goes on to the next one without waiting for them, so the client
    // asks for both with no round trip between, and the last reader releases
    // the staging.
    if (bulk) {
      {
        std::lock_guard<std::mutex> guard(push->mutex);
        ++push->bulk_outstanding;
      }
      lupine_publish_push_bulk(push, copy_id, delivery);
    }
    int sent =
        rpc_http2_write_stream(conn, stream_id, cursors, std::size(cursors));
    if (!bulk) {
      if (sent == 0 && !delivery.invalidate && delivery.bytes.buffer_id != 0) {
        lupine_evict_for_dma(delivery.bytes.host, bytes);
      }
      lupine_give_back_dtoh_staging(delivery.bytes);
    }
    lock.lock();
    push->sending = false;
    if (!bulk) {
      push->reserved_bytes -= delivery.reserved;
    }
    push->changed.notify_all();
    if (sent < 0) {
      break;
    }
  }
  // Nothing sends the rest any more; their staging is no longer in use.
  for (const auto &delivery : push->queue) {
    lupine_give_back_dtoh_staging(delivery.bytes);
    push->reserved_bytes -= delivery.reserved;
  }
  push->queue.clear();
  push->changed.notify_all();
  lock.unlock();
  lupine_retire_push_bulk_all(push);
  if (bulk_reader != 0) {
    lupine_close_push_bulk();
  }
  return 0;
}

// Pushes a watched event's record to the client once its stream passes it,
// in delivery order behind every copy the record covers. A captured record
// is left alone: the host function would join the graph.
int handle_lupineEventNotify(conn_t *conn) {
  CUevent event = nullptr;
  CUstream stream = nullptr;
  uint64_t record = 0;
  if (rpc_read(conn, &event, sizeof(event)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      rpc_read(conn, &record, sizeof(record)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_NONE;
  if (cuStreamIsCapturing(stream, &capture) != CUDA_SUCCESS ||
      capture != CU_STREAM_CAPTURE_STATUS_NONE) {
    return 0;
  }
  lupine_dtoh_push *push = lupine_dtoh_push_for(conn);
  lupine_host_rows client;
  client.dst = event;
  client.pitch = record;
  auto *data = new lupine_dtoh_push_data{push, client, {}, true, 0};
  data->event = true;
  push->queued.fetch_add(1, std::memory_order_acq_rel);
  if (cuLaunchHostFunc(stream, lupine_dtoh_push_callback, data) !=
      CUDA_SUCCESS) {
    push->queued.fetch_sub(1, std::memory_order_acq_rel);
    delete data;
  }
  return 0;
}

void lupine_dtoh_wake(conn_t *conn) {
  auto *push = static_cast<lupine_dtoh_push *>(
      __atomic_load_n(&conn->dtoh_push, __ATOMIC_ACQUIRE));
  if (push != nullptr) {
    std::lock_guard<std::mutex> lock(push->mutex);
    push->changed.notify_all();
  }
  lupine_bulk_wake();
}

// Admits `capacity` bytes of staging once the queue has room.
static void lupine_dtoh_reserve(lupine_dtoh_push *push, size_t capacity) {
  lupine_free_retired_dtoh_staging();
  std::unique_lock<std::mutex> lock(push->mutex);
  push->changed.wait(lock, [&] {
    return push->conn->closed || push->reserved_bytes == 0 ||
           push->reserved_bytes + capacity <= kLupineDtohPushLimitBytes;
  });
  push->reserved_bytes += capacity;
}

void lupine_dtoh_wait_for_room(conn_t *conn) {
  lupine_dtoh_push *push = lupine_dtoh_push_for(conn);
  lupine_dtoh_reserve(push, 0);
}

void lupine_dtoh_drain(conn_t *conn) {
  lupine_dtoh_push *push = lupine_dtoh_push_for(conn);
  std::unique_lock<std::mutex> lock(push->mutex);
  push->changed.wait(lock, [&] {
    return conn->closed || (push->queue.empty() && !push->sending &&
                            push->bulk_outstanding == 0);
  });
}

template <typename CopyFn>
static CUresult lupine_capture_dtoh(conn_t *conn, CUstream stream,
                                    const lupine_host_rows &client,
                                    CopyFn &&copy_to_host, void *mirror,
                                    bool refresh);

// Queues a device-to-host copy into client memory on `stream`, and the host
// function that numbers it once the stream has run it. The copy lands in
// staging of its own that is pushed to `client`; with `mirror`, the server's
// copy of the destination is updated from it on the stream first. With
// `refresh`, the copy lands in `mirror` alone and the client is told to mark
// `client` stale, to fetch it from there on access. While the stream captures,
// all of this is recorded into its graph.
template <typename CopyFn>
static CUresult lupine_push_dtoh_with(conn_t *conn, CUstream stream,
                                      const lupine_host_rows &client,
                                      CopyFn &&copy_to_host, void *mirror,
                                      bool refresh) {
  size_t bytes = client.bytes();
  CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_NONE;
  if (stream != nullptr) {
    (void)cuStreamIsCapturing(stream, &capture);
  }
  if (capture != CU_STREAM_CAPTURE_STATUS_NONE) {
    return lupine_capture_dtoh(conn, stream, client,
                               std::forward<CopyFn>(copy_to_host), mirror,
                               refresh);
  }
  if (bytes == 0) {
    return CUDA_SUCCESS;
  }
  lupine_dtoh_push *push = lupine_dtoh_push_for(conn);
  lupine_dtoh_staging staging;
  CUresult result = CUDA_SUCCESS;
  if (refresh) {
    lupine_dtoh_reserve(push, 0);
    result = copy_to_host(mirror, stream);
  } else {
    lupine_dtoh_reserve(push, lupine_dtoh_staging_capacity(bytes));
    staging = lupine_take_dtoh_staging(conn, stream, bytes);
    result = staging.host == nullptr ? CUDA_ERROR_OUT_OF_MEMORY
                                     : copy_to_host(staging.host, stream);
    if (result == CUDA_SUCCESS && mirror != nullptr) {
      result = cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(mirror),
                             reinterpret_cast<CUdeviceptr>(staging.host), bytes,
                             stream);
    }
  }
  size_t reserved = refresh ? 0 : lupine_dtoh_staging_capacity(bytes);
  if (result == CUDA_SUCCESS) {
    auto *data =
        new lupine_dtoh_push_data{push, client, staging, true, reserved};
    push->queued.fetch_add(1, std::memory_order_acq_rel);
    result = cuLaunchHostFunc(stream, lupine_dtoh_push_callback, data);
    if (result == CUDA_SUCCESS) {
      return result;
    }
    push->queued.fetch_sub(1, std::memory_order_acq_rel);
    delete data;
    // The copy may still be running into the staging, which is therefore
    // left alone rather than reused.
    staging = {};
  }
  lupine_give_back_dtoh_staging(staging);
  std::lock_guard<std::mutex> lock(push->mutex);
  push->reserved_bytes -= reserved;
  push->changed.notify_all();
  return result;
}

// A graph copy's staging and push data serve every replay, and live until the
// graph and everything instantiated, cloned or launched from it is gone,
// which CUDA tracks with a user object. Its destructor cannot call CUDA, so it
// retires the staging for a handler thread to free.
static void CUDA_CB lupine_release_graph_dtoh(void *opaque) {
  auto *data = static_cast<lupine_dtoh_push_data *>(opaque);
  lupine_give_back_dtoh_staging(data->source);
  delete data;
}

struct lupine_dtoh_exec_entries {
  conn_t *conn = nullptr;
  std::vector<lupine_dtoh_push_data *> entries;
};

static std::mutex &lupine_dtoh_exec_mutex() {
  return lupine_leaked<std::mutex>([] {});
}

static auto &lupine_dtoh_exec_map() {
  return lupine_leaked<
      std::unordered_map<CUgraphExec, lupine_dtoh_exec_entries>>([] {});
}

static lupine_dtoh_push_data *
lupine_own_graph_dtoh(conn_t *conn, CUgraph graph,
                      const lupine_host_rows &client, void *source,
                      size_t quota_bytes = 0) {
  lupine_dtoh_push *push = lupine_dtoh_push_for(conn);
  push->graph_dtoh.store(true, std::memory_order_release);
  auto *data = new lupine_dtoh_push_data{
      push,
      client,
      {source, 0, lupine_pinned_buffer_id(source), quota_bytes, conn},
      false,
      0,
      graph};
  CUuserObject object = nullptr;
  if (cuUserObjectCreate(&object, data, lupine_release_graph_dtoh, 1,
                         CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) != CUDA_SUCCESS) {
    lupine_release_graph_dtoh(data);
    return nullptr;
  }
  if (cuGraphRetainUserObject(graph, object, 1, CU_GRAPH_USER_OBJECT_MOVE) !=
      CUDA_SUCCESS) {
    (void)cuUserObjectRelease(object, 1);
    return nullptr;
  }
  return data;
}

// A captured copy lands in staging the capture's graph owns, and the push
// behind it is captured too, so each replay delivers its own bytes. A copy the
// client refreshes from the server lands in the server's copy instead, and each
// replay tells the client to mark it stale.
template <typename CopyFn>
static CUresult lupine_capture_dtoh(conn_t *conn, CUstream stream,
                                    const lupine_host_rows &client,
                                    CopyFn &&copy_to_host, void *mirror,
                                    bool refresh) {
  size_t bytes = client.bytes();
  if (bytes == 0) {
    return CUDA_SUCCESS;
  }
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  CUgraph graph = nullptr;
  CUresult result = cuStreamGetCaptureInfo_v3(stream, &status, nullptr, &graph,
                                              nullptr, nullptr, nullptr);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  // Host allocation is an unsafe call under global or thread-local capture and
  // would invalidate the capture, so it runs in relaxed mode.
  void *host = nullptr;
  size_t host_quota = 0;
  CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
  (void)cuThreadExchangeStreamCaptureMode(&mode);
  if (!refresh) {
    auto guard = lupine_acquire_host_staging_guard(conn, bytes, true);
    if (guard &&
        lupine_alloc_dtoh_host(conn, stream, &host, bytes) == CUDA_SUCCESS) {
      host_quota = guard.amount();
      guard.commit();
    } else {
      host = nullptr;
    }
  }
  lupine_dtoh_push_data *data =
      host == nullptr && !refresh
          ? nullptr
          : lupine_own_graph_dtoh(conn, graph, client, host, host_quota);
  (void)cuThreadExchangeStreamCaptureMode(&mode);
  if (data == nullptr) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  result = copy_to_host(refresh ? mirror : host, stream);
  if (result == CUDA_SUCCESS && !refresh && mirror != nullptr) {
    result = cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(mirror),
                           reinterpret_cast<CUdeviceptr>(host), bytes, stream);
  }
  if (result == CUDA_SUCCESS) {
    result = cuLaunchHostFunc(stream, lupine_dtoh_push_callback, data);
  }
  return result;
}

CUresult lupine_graph_add_dtoh_push(conn_t *conn, CUgraph graph,
                                    CUgraphNode copy,
                                    const lupine_host_rows &client,
                                    void *server_src, size_t quota_bytes) {
  lupine_dtoh_push_data *data =
      lupine_own_graph_dtoh(conn, graph, client, server_src, quota_bytes);
  if (data == nullptr || copy == nullptr) {
    return data == nullptr ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
  }
  CUDA_HOST_NODE_PARAMS params = {};
  params.fn = lupine_dtoh_push_callback;
  params.userData = data;
  CUgraphNode push = nullptr;
  CUresult result = cuGraphAddHostNode(&push, graph, &copy, 1, &params);
  if (result == CUDA_SUCCESS && push != nullptr) {
    std::lock_guard<std::mutex> lock(lupine_dtoh_graph_nodes_mutex());
    lupine_dtoh_node_graph_map()[push] = graph;
    lupine_dtoh_graph_push_nodes_map()[graph].push_back(push);
  }
  return result;
}

// The node pushing the bytes of explicit graph copy `copy`, if it has one.
static CUgraphNode lupine_graph_push_node(CUgraphNode copy) {
  CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
  size_t count = 0;
  if (cuGraphNodeGetType(copy, &type) != CUDA_SUCCESS ||
      type != CU_GRAPH_NODE_TYPE_MEMCPY ||
      cuGraphNodeGetDependentNodes_v2(copy, nullptr, nullptr, &count) !=
          CUDA_SUCCESS ||
      count == 0) {
    return nullptr;
  }
  lupine_inline_buf<CUgraphNode, 8> dep_buf;
  CUgraphNode *dependents = dep_buf.alloc(count);
  if (cuGraphNodeGetDependentNodes_v2(copy, dependents, nullptr, &count) !=
      CUDA_SUCCESS) {
    return nullptr;
  }
  for (size_t i = 0; i < count; ++i) {
    CUgraphNode node = dependents[i];
    CUDA_HOST_NODE_PARAMS params = {};
    if (cuGraphNodeGetType(node, &type) == CUDA_SUCCESS &&
        type == CU_GRAPH_NODE_TYPE_HOST &&
        cuGraphHostNodeGetParams(node, &params) == CUDA_SUCCESS &&
        params.fn == lupine_dtoh_push_callback) {
      return node;
    }
  }
  return nullptr;
}

void lupine_graph_push_dependencies(CUgraphNode *deps, size_t count) {
  for (size_t i = 0; deps != nullptr && i < count; ++i) {
    if (CUgraphNode push = lupine_graph_push_node(deps[i])) {
      deps[i] = push;
    }
  }
}

// Retargets an explicit graph copy to client memory, and the node pushing its
// bytes: the copy lands in new staging, owned by the graph or executable so
// replays made before the update still keep their own scratch. With `exec`,
// only that exec changes. Turning such a copy into one that does not reach
// client memory, or the reverse, is not supported.
static CUresult lupine_set_graph_dtoh_params(conn_t *conn, CUgraphExec exec,
                                             CUgraphNode node,
                                             CUDA_MEMCPY3D params,
                                             CUcontext ctx) {
  CUgraphNode push = lupine_graph_push_node(node);
  CUgraphNode exec_node =
      exec == nullptr ? node : lupine_htod_graph_exec_node(exec, node);
  bool to_client = params.dstMemoryType == CU_MEMORYTYPE_HOST;
  if (!to_client || push == nullptr) {
    if (to_client || push != nullptr) {
      return CUDA_ERROR_NOT_SUPPORTED;
    }
    return exec == nullptr
               ? cuGraphMemcpyNodeSetParams(node, &params)
               : cuGraphExecMemcpyNodeSetParams(exec, exec_node, &params, ctx);
  }
  CUDA_HOST_NODE_PARAMS old_push = {};
  if (cuGraphHostNodeGetParams(push, &old_push) != CUDA_SUCCESS ||
      old_push.userData == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto *old_data = static_cast<lupine_dtoh_push_data *>(old_push.userData);
  lupine_host_rows client = lupine_host_destination_rows(params);
  lupine_pack_host_destination(params);
  void *host = nullptr;
  size_t host_quota = 0;
  if (client.bytes() != 0) {
    auto guard = lupine_acquire_host_staging_guard(conn, client.bytes(), true);
    if (!guard) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (lupine_alloc_dtoh_host(conn, nullptr, &host, client.bytes()) !=
            CUDA_SUCCESS &&
        (host = std::malloc(client.bytes())) == nullptr) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    host_quota = guard.amount();
    guard.commit();
  }
  params.dstHost = host;
  CUresult result =
      exec == nullptr
          ? cuGraphMemcpyNodeSetParams(node, &params)
          : cuGraphExecMemcpyNodeSetParams(exec, exec_node, &params, ctx);
  if (result != CUDA_SUCCESS) {
    lupine_give_back_dtoh_staging(
        {host, 0, lupine_pinned_buffer_id(host), host_quota, conn});
    return result;
  }
  lupine_dtoh_push *push_state = lupine_dtoh_push_for(conn);
  push_state->graph_dtoh.store(true, std::memory_order_release);
  CUgraph owning_graph = old_data->graph;
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_graph_nodes_mutex());
    auto it = lupine_dtoh_node_graph_map().find(push);
    if (it != lupine_dtoh_node_graph_map().end()) {
      owning_graph = it->second;
    }
  }
  lupine_dtoh_push_data *data = nullptr;
  if (exec == nullptr) {
    data = lupine_own_graph_dtoh(conn, owning_graph, client, host, host_quota);
    if (data == nullptr) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
  } else {
    data = new lupine_dtoh_push_data{
        push_state,
        client,
        {host, 0, lupine_pinned_buffer_id(host), host_quota, conn},
        false,
        0,
        owning_graph};
  }
  CUDA_HOST_NODE_PARAMS push_params = {};
  push_params.fn = lupine_dtoh_push_callback;
  push_params.userData = data;
  result = exec == nullptr ? cuGraphHostNodeSetParams(push, &push_params)
                           : cuGraphExecHostNodeSetParams(
                                 exec, lupine_htod_graph_exec_node(exec, push),
                                 &push_params);
  if (exec != nullptr) {
    if (result == CUDA_SUCCESS) {
      std::lock_guard<std::mutex> lock(lupine_dtoh_exec_mutex());
      auto &slot = lupine_dtoh_exec_map()[exec];
      slot.conn = conn;
      slot.entries.push_back(data);
    } else {
      lupine_release_graph_dtoh(data);
    }
  }
  return result;
}

static int handle_cuGraphMemcpyNodeSetParamsCommon(conn_t *conn,
                                                   bool exec_node) {
  CUgraphExec exec = nullptr;
  CUgraphNode node = nullptr;
  CUDA_MEMCPY3D params = {};
  CUcontext ctx = nullptr;
  if ((exec_node && rpc_read(conn, &exec, sizeof(exec)) < 0) ||
      rpc_read(conn, &node, sizeof(node)) < 0 ||
      rpc_read(conn, &params, sizeof(params)) < 0 ||
      (exec_node && rpc_read(conn, &ctx, sizeof(ctx)) < 0)) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }
  return lupine_write_lifecycle_response(
      conn, request_id,
      lupine_set_graph_dtoh_params(conn, exec, node, params, ctx));
}

int handle_cuGraphMemcpyNodeSetParams(conn_t *conn) {
  return handle_cuGraphMemcpyNodeSetParamsCommon(conn, false);
}

int handle_cuGraphExecMemcpyNodeSetParams(conn_t *conn) {
  return handle_cuGraphMemcpyNodeSetParamsCommon(conn, true);
}

struct lupine_htod_fragment {
  size_t logical_offset = 0;
  size_t bytes = 0;
  size_t x = 0;
  size_t row = 0;
  size_t slice = 0;
  size_t width = 0;
  size_t rows = 0;
  size_t slices = 0;
};

struct lupine_htod_copy {
  const void *source = nullptr;
  size_t source_row_stride = 0;
  size_t source_slice_stride = 0;
  size_t slices = 0;
  size_t bytes = 0;
  bool use_cuda_memcpy = false;
  bool destination_is_htoa = false;
  CUarray destination_array = nullptr;
  size_t destination_lod = 0;
  size_t destination_x = 0;
  size_t destination_y = 0;
  size_t destination_z = 0;
  lupine_smemcpy_params smemcpy = {};

  lupine_htod_fragment fragment(size_t offset, size_t capacity) const {
    lupine_htod_fragment fragment = {};
    fragment.logical_offset = offset;
    size_t row_index = offset / smemcpy.width;
    fragment.x = offset - row_index * smemcpy.width;
    fragment.slice = row_index / smemcpy.rows;
    fragment.row = row_index - fragment.slice * smemcpy.rows;

    if (!use_cuda_memcpy) {
      fragment.bytes = std::min(capacity, bytes - offset);
      return fragment;
    }
    if (fragment.x != 0 || smemcpy.width > capacity) {
      fragment.bytes =
          std::min({capacity, smemcpy.width - fragment.x, bytes - offset});
      fragment.width = fragment.bytes;
      fragment.rows = 1;
      fragment.slices = 1;
      return fragment;
    }

    size_t rows_per_fragment = capacity / smemcpy.width;
    if (fragment.row != 0 || rows_per_fragment < smemcpy.rows) {
      fragment.width = smemcpy.width;
      fragment.rows = std::min(rows_per_fragment, smemcpy.rows - fragment.row);
      fragment.slices = 1;
      fragment.bytes = fragment.width * fragment.rows;
      return fragment;
    }

    fragment.width = smemcpy.width;
    fragment.rows = smemcpy.rows;
    size_t slice_bytes = fragment.width * fragment.rows;
    fragment.slices = std::min(capacity / slice_bytes, slices - fragment.slice);
    fragment.bytes = slice_bytes * fragment.slices;
    return fragment;
  }

  CUdeviceptr destination_at(size_t logical_offset) const {
    size_t row_index = logical_offset / smemcpy.width;
    size_t x = logical_offset - row_index * smemcpy.width;
    size_t slice = row_index / smemcpy.rows;
    size_t row = row_index - slice * smemcpy.rows;
    return smemcpy.destination + slice * smemcpy.destination_slice_stride +
           row * smemcpy.destination_row_stride + x;
  }
};

struct lupine_htod_graph_execution;
struct lupine_htod_capture_events;

struct lupine_htod_callback_data {
  std::shared_ptr<lupine_htod_side_effect_ring> ring;
  lupine_htod_copy copy;
  lupine_htod_fragment fragment;
  std::shared_ptr<lupine_htod_graph_execution> graph_execution;
  std::shared_ptr<lupine_htod_capture_events> capture_events;
};

// Reads a fragment of the client's host source into `destination`.
// Asks the client to push bytes [offset, offset + bytes) of the copy's linear
// source as bulk copy `copy_id`: 1 when it did, 0 when the plain read must
// fetch them instead, -1 when the session failed.
static int lupine_request_bulk_push(conn_t *conn, const lupine_htod_copy &copy,
                                    uint64_t delivered, uint64_t offset,
                                    uint64_t bytes, uint64_t copy_id) {
  uint8_t pushed = 0;
  if (rpc_write_start_request(conn, LUPINE_SIDE_EFFECT_READ_HOST_MEMORY_BULK) <
          0 ||
      rpc_write(conn, &delivered, sizeof(delivered)) < 0 ||
      rpc_write(conn, &copy.source, sizeof(copy.source)) < 0 ||
      rpc_write(conn, &offset, sizeof(offset)) < 0 ||
      rpc_write(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_write(conn, &copy_id, sizeof(copy_id)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, &pushed, sizeof(pushed)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  return pushed == 1 ? 1 : 0;
}

// Streams the whole linear source into `pipeline`'s slots from fill sequence
// `first`, one round trip for the copy: 1 when it arrived, 0 when the client
// could not push it, -1 when it failed.
static int lupine_stream_client_host(conn_t *conn, const lupine_htod_copy &copy,
                                     lupine_htod_pipeline *pipeline,
                                     uint32_t first) {
  // A device-to-host copy into this source that the stream ran before it got
  // here is numbered by now; the client applies it before reading.
  uint64_t delivered = lupine_dtoh_watermark(conn);
  uint64_t copy_id =
      lupine_open_bulk_landing(nullptr, copy.bytes, pipeline, first);
  if (copy_id == 0) {
    return 0;
  }
  int pushed =
      lupine_request_bulk_push(conn, copy, delivered, 0, copy.bytes, copy_id);
  bool landed = lupine_close_bulk_landing(copy_id, pushed == 1);
  return pushed < 0 || (pushed == 1 && !landed) ? -1 : pushed;
}

static int lupine_fetch_client_host(conn_t *conn, const lupine_htod_copy &copy,
                                    const lupine_htod_fragment &fragment,
                                    unsigned char *destination) {
  uint64_t delivered = lupine_dtoh_watermark(conn);
  // A linear source can come straight into `destination` over the bulk
  // connections.
  uint64_t copy_id = 0;
  if (copy.smemcpy.rows == 1 && copy.slices == 1 &&
      fragment.bytes >= LUPINE_BULK_CHUNK_MIN_BYTES) {
    copy_id = lupine_open_bulk_landing(destination, fragment.bytes);
  }
  if (copy_id != 0) {
    int pushed =
        lupine_request_bulk_push(conn, copy, delivered, fragment.logical_offset,
                                 fragment.bytes, copy_id);
    bool landed = lupine_close_bulk_landing(copy_id, pushed == 1);
    if (pushed != 0) {
      return pushed == 1 && landed ? 0 : -1;
    }
  }
  if (rpc_write_start_request(conn, LUPINE_SIDE_EFFECT_READ_HOST_MEMORY) < 0 ||
      rpc_write(conn, &delivered, sizeof(delivered)) < 0 ||
      rpc_write(conn, &copy.source, sizeof(copy.source)) < 0 ||
      rpc_write(conn, &copy.smemcpy.width, sizeof(copy.smemcpy.width)) < 0 ||
      rpc_write(conn, &copy.smemcpy.rows, sizeof(copy.smemcpy.rows)) < 0 ||
      rpc_write(conn, &copy.source_row_stride, sizeof(copy.source_row_stride)) <
          0 ||
      rpc_write(conn, &copy.slices, sizeof(copy.slices)) < 0 ||
      rpc_write(conn, &copy.source_slice_stride,
                sizeof(copy.source_slice_stride)) < 0 ||
      rpc_write(conn, &fragment.logical_offset,
                sizeof(fragment.logical_offset)) < 0 ||
      rpc_write(conn, &fragment.bytes, sizeof(fragment.bytes)) < 0 ||
      rpc_wait_for_response(conn) < 0 ||
      rpc_read(conn, destination, fragment.bytes) < 0 ||
      rpc_read_end(conn) < 0) {
    return -1;
  }
  // The transport's read thread wrote it.
  lupine_evict_for_dma(destination, fragment.bytes);
  return 0;
}

// Each CUDA host callback fetches one bounded fragment into this ring and
// returns. The following copy runs on the same private stream, so slot reuse is
// stream ordered and the callback never waits for CUDA work.
class lupine_htod_side_effect_ring {
public:
  static constexpr size_t fragment_bytes = 8 * 1024 * 1024;
  static constexpr size_t storage_headroom = 15;
  static constexpr size_t storage_bytes =
      (fragment_bytes + storage_headroom + 127) & ~size_t(127);

  lupine_htod_side_effect_ring(conn_t *conn, CUcontext context)
      : conn_(conn), context_(context) {}

  ~lupine_htod_side_effect_ring() {
    lupine_with_pushed_context(context_, [&] {
      if (transfer_stream_ != nullptr) {
        (void)cuStreamDestroy_v2(transfer_stream_);
      }
      if (ordering_event_ != nullptr) {
        (void)cuEventDestroy_v2(ordering_event_);
      }
      lupine_smemcpy_cached_module_unload(&smemcpy_module);
    });
    if (storage_ != nullptr) {
      (void)cuMemHostUnregister(storage_);
      free_storage(storage_);
      if (quota_charged_ != 0) {
        lupine_quota_release(conn_, LUPINE_QUOTA_HOST_STAGING_BYTES,
                             quota_charged_);
      }
    }
  }

  CUresult prepare() {
    std::lock_guard<std::mutex> lock(prepare_mutex_);
    if (storage_ != nullptr) {
      return CUDA_SUCCESS;
    }

    auto staging_guard = lupine_quota_acquire_guard(
        conn_, LUPINE_QUOTA_HOST_STAGING_BYTES, storage_bytes);
    if (!staging_guard) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    void *storage = allocate_storage();
    CUresult result = cuMemHostRegister(storage, storage_bytes,
                                        CU_MEMHOSTREGISTER_PORTABLE |
                                            CU_MEMHOSTREGISTER_DEVICEMAP);
    if (result != CUDA_SUCCESS) {
      free_storage(storage);
      return result;
    }
    CUdeviceptr device_storage = 0;
    CUstream transfer_stream = nullptr;
    CUevent ordering_event = nullptr;
    result = cuMemHostGetDevicePointer_v2(&device_storage, storage, 0);
    if (result == CUDA_SUCCESS) {
      result = cuStreamCreate(&transfer_stream, CU_STREAM_NON_BLOCKING);
    }
    if (result == CUDA_SUCCESS) {
      result = cuEventCreate(&ordering_event,
                             CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC);
    }
    // Load and JIT the fatbin before graph capture can enqueue a copy that
    // needs one of its kernels.
    if (result == CUDA_SUCCESS) {
      result = lupine_smemcpy_cached_module_load(&smemcpy_module);
    }
    if (result != CUDA_SUCCESS) {
      if (ordering_event != nullptr) {
        (void)cuEventDestroy_v2(ordering_event);
      }
      if (transfer_stream != nullptr) {
        (void)cuStreamDestroy_v2(transfer_stream);
      }
      (void)cuMemHostUnregister(storage);
      free_storage(storage);
      return result;
    }
    storage_ = storage;
    device_storage_ = device_storage;
    transfer_stream_ = transfer_stream;
    ordering_event_ = ordering_event;
    quota_charged_ = staging_guard.amount();
    staging_guard.commit();
    return CUDA_SUCCESS;
  }

  void acquire_execution() {
    std::unique_lock<std::mutex> lock(execution_mutex_);
    execution_condition_.wait(lock, [&] { return !execution_active_; });
    execution_active_ = true;
  }

  void release_execution() {
    {
      std::lock_guard<std::mutex> lock(execution_mutex_);
      execution_active_ = false;
    }
    execution_condition_.notify_all();
  }

  void *data(size_t offset = 0) const {
    return static_cast<unsigned char *>(storage_) + offset;
  }

  CUdeviceptr device_data(size_t offset = 0) const {
    return device_storage_ + offset;
  }

  CUstream transfer_stream() const { return transfer_stream_; }

  CUevent ordering_event() const { return ordering_event_; }

  conn_t *connection() const { return conn_; }

  CUcontext context() const { return context_; }

  bool data_offset(const void *pointer, size_t *offset) const {
    uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    uintptr_t begin = reinterpret_cast<uintptr_t>(storage_);
    size_t bytes = storage_bytes;
    if (address < begin || address - begin >= bytes) {
      return false;
    }
    *offset = address - begin;
    return true;
  }

  bool device_data_offset(CUdeviceptr pointer, size_t *offset) const {
    size_t bytes = storage_bytes;
    if (pointer < device_storage_ || pointer - device_storage_ >= bytes) {
      return false;
    }
    *offset = static_cast<size_t>(pointer - device_storage_);
    return true;
  }

  CUresult synchronize() const { return cuStreamSynchronize(transfer_stream_); }

  size_t ring_offset(const lupine_htod_copy &copy,
                     size_t logical_offset) const {
    return copy.destination_array == nullptr
               ? copy.destination_at(logical_offset) & 15
               : 0;
  }

  lupine_smemcpy_cached_module smemcpy_module;

  int fetch(const lupine_htod_copy &copy,
            const lupine_htod_fragment &fragment) {
    return lupine_fetch_client_host(
        conn_, copy, fragment,
        static_cast<unsigned char *>(
            data(ring_offset(copy, fragment.logical_offset))));
  }

private:
  static constexpr size_t storage_alignment = 4096;

  static void *allocate_storage() {
    return ::operator new(storage_bytes, std::align_val_t(storage_alignment));
  }

  static void free_storage(void *storage) noexcept {
    ::operator delete(storage, std::align_val_t(storage_alignment));
  }

  conn_t *conn_ = nullptr;
  CUcontext context_ = nullptr;
  std::mutex prepare_mutex_;
  std::mutex execution_mutex_;
  std::condition_variable execution_condition_;
  bool execution_active_ = false;
  void *storage_ = nullptr;
  CUdeviceptr device_storage_ = 0;
  CUstream transfer_stream_ = nullptr;
  CUevent ordering_event_ = nullptr;
  size_t quota_charged_ = 0;
};

struct lupine_htod_capture_events {
  explicit lupine_htod_capture_events(CUcontext event_context)
      : context(event_context) {}

  ~lupine_htod_capture_events() {
    lupine_with_pushed_context(context, [&] {
      if (join != nullptr) {
        (void)cuEventDestroy_v2(join);
      }
      if (fork != nullptr) {
        (void)cuEventDestroy_v2(fork);
      }
    });
  }

  CUcontext context = nullptr;
  CUevent fork = nullptr;
  CUevent join = nullptr;
};

// Event creation does not enqueue context work, so it is valid during stream
// capture. Each HtoD owns a pair to keep its fork/join edges independent.
static CUresult lupine_make_htod_capture_events(
    CUcontext context, std::shared_ptr<lupine_htod_capture_events> &events) {
  events = std::make_shared<lupine_htod_capture_events>(context);
  CUresult result = cuEventCreate(&events->fork, CU_EVENT_DISABLE_TIMING);
  if (result == CUDA_SUCCESS) {
    result = cuEventCreate(&events->join, CU_EVENT_DISABLE_TIMING);
  }
  if (result != CUDA_SUCCESS) {
    events.reset();
  }
  return result;
}

static std::shared_ptr<lupine_htod_side_effect_ring>
lupine_prepare_htod_side_effect_ring(lupine_staging_state &state,
                                     CUcontext context, CUresult &result) {
  std::shared_ptr<lupine_htod_side_effect_ring> ring;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    auto existing = state.htod_rings.find(context);
    if (existing != state.htod_rings.end()) {
      ring = existing->second;
    } else {
      ring =
          std::make_shared<lupine_htod_side_effect_ring>(state.conn, context);
      state.htod_rings.emplace(context, ring);
    }
  }
  result = ring->prepare();
  return result == CUDA_SUCCESS ? ring : nullptr;
}

struct lupine_htod_graph_execution {
  lupine_htod_graph_execution(std::shared_ptr<lupine_htod_side_effect_ring> r,
                              size_t count = 0)
      : ring(std::move(r)), callback_count(count) {}

  std::shared_ptr<lupine_htod_side_effect_ring> ring;
  std::atomic<size_t> callback_count;
};

struct lupine_htod_graph_state {
  explicit lupine_htod_graph_state(
      const std::shared_ptr<lupine_htod_side_effect_ring> &ring)
      : execution(std::make_shared<lupine_htod_graph_execution>(ring)) {}

  std::shared_ptr<lupine_htod_graph_execution> execution;
  std::mutex callbacks_mutex;
  std::vector<std::shared_ptr<lupine_htod_callback_data>> callbacks;
};

static auto &lupine_htod_graph_states() {
  return lupine_leaked<lupine_tracked_map<
      lupine_capture_id, std::shared_ptr<lupine_htod_graph_state>>>([] {});
}

static std::shared_ptr<lupine_htod_graph_state> lupine_htod_graph_state_for(
    lupine_capture_id capture_id,
    const std::shared_ptr<lupine_htod_side_effect_ring> &ring) {
  auto &reg = lupine_htod_graph_states();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (auto it = reg.entries.find(capture_id); it != reg.entries.end()) {
    return it->second;
  }
  auto state = std::make_shared<lupine_htod_graph_state>(ring);
  reg.entries.emplace(capture_id, state);
  reg.count.store(reg.entries.size(), std::memory_order_release);
  return state;
}

struct lupine_htod_exec_resources {
  ~lupine_htod_exec_resources() {
    if (prepared != nullptr && prepared != original) {
      lupine_with_pushed_context(context,
                                 [&] { (void)cuGraphDestroy(prepared); });
    }
  }

  std::vector<std::shared_ptr<lupine_htod_callback_data>> callbacks;
  // Exec-node APIs require a node from the graph used for instantiation. Keep
  // the private ring-rebound clone so client nodes can be translated to it.
  CUgraph original = nullptr;
  CUgraph prepared = nullptr;
  CUcontext context = nullptr;
};

static auto &lupine_htod_exec_resource_map() {
  return lupine_leaked<lupine_tracked_map<
      CUgraphExec, std::shared_ptr<lupine_htod_exec_resources>>>([] {});
}

static void CUDA_CB lupine_htod_side_effect_callback(void *opaque) {
  auto *data = static_cast<lupine_htod_callback_data *>(opaque);
  if (data->ring->fetch(data->copy, data->fragment) < 0) {
    LUPINE_LOG_ERROR("HtoD side-effect transport failed");
  }
  if (data->graph_execution == nullptr) {
    delete data;
  }
}

template <size_t N>
static CUresult lupine_get_graph_nodes(CUgraph graph,
                                       lupine_inline_buf<CUgraphNode, N> &buf,
                                       size_t *count) {
  *count = 0;
  CUresult result = cuGraphGetNodes(graph, nullptr, count);
  if (result != CUDA_SUCCESS || *count == 0) {
    return result;
  }
  return cuGraphGetNodes(graph, buf.alloc(*count), count);
}

CUresult
lupine_prepare_graph_exec_resources(CUgraph graph,
                                    lupine_htod_graph_binding *binding) {
  lupine_capture_id capture_id = lupine_graph_capture_id(graph);
  *binding = {};
  binding->original = graph;
  binding->prepared = graph;
  std::shared_ptr<lupine_htod_graph_state> captured_state;
  if (capture_id == 0 ||
      !lupine_htod_graph_states().find(capture_id, captured_state)) {
    return CUDA_SUCCESS;
  }
  auto captured_execution = captured_state->execution;

  bool prepared_in_place = false;
  CUresult result = cuGraphClone(&binding->prepared, graph);
  // CUDA forbids cloning graphs that contain allocation or free nodes. Such
  // graphs also permit only one executable at a time, so rebinding the graph
  // itself still gives that executable an independent staging ring.
  if (result == CUDA_ERROR_NOT_SUPPORTED) {
    binding->prepared = graph;
    prepared_in_place = true;
    result = CUDA_SUCCESS;
  }
  if (result != CUDA_SUCCESS) {
    binding->prepared = graph;
    return result;
  }

  auto captured_ring = captured_execution->ring;
  auto ring = std::make_shared<lupine_htod_side_effect_ring>(
      captured_ring->connection(), captured_ring->context());
  auto execution = std::make_shared<lupine_htod_graph_execution>(
      ring, captured_execution->callback_count);
  result = ring->prepare();
  if (result != CUDA_SUCCESS) {
    return result;
  }

  lupine_inline_buf<CUgraphNode, 32> node_buf;
  size_t node_count = 0;
  result = lupine_get_graph_nodes(binding->prepared, node_buf, &node_count);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  CUgraphNode *nodes = node_buf.ptr;

  std::vector<std::shared_ptr<lupine_htod_callback_data>> callbacks;
  std::unordered_map<CUevent, CUevent> events;
  std::unordered_map<const lupine_htod_capture_events *,
                     std::shared_ptr<lupine_htod_capture_events>>
      callback_event_sets;
  size_t expected_copy_nodes = 0;
  size_t rebound_copy_nodes = 0;
  callbacks.reserve(captured_execution->callback_count);
  events.reserve(captured_execution->callback_count * 2);

  // Rebind host-node data first; this also establishes the event mapping used
  // by the record/wait nodes in the second pass.
  for (size_t node_idx = 0; node_idx < node_count; ++node_idx) {
    CUgraphNode node = nodes[node_idx];
    CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
    result = cuGraphNodeGetType(node, &type);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (type != CU_GRAPH_NODE_TYPE_HOST) {
      continue;
    }

    CUDA_HOST_NODE_PARAMS params = {};
    result = cuGraphHostNodeGetParams(node, &params);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (params.fn != lupine_htod_side_effect_callback ||
        params.userData == nullptr) {
      continue;
    }
    auto *captured = static_cast<lupine_htod_callback_data *>(params.userData);
    if (captured->graph_execution != captured_execution ||
        captured->capture_events == nullptr) {
      continue;
    }

    std::shared_ptr<lupine_htod_capture_events> callback_events;
    auto existing_events =
        callback_event_sets.find(captured->capture_events.get());
    if (existing_events != callback_event_sets.end()) {
      callback_events = existing_events->second;
    } else {
      result =
          lupine_make_htod_capture_events(ring->context(), callback_events);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      callback_event_sets.emplace(captured->capture_events.get(),
                                  callback_events);
      events.emplace(captured->capture_events->fork, callback_events->fork);
      events.emplace(captured->capture_events->join, callback_events->join);
    }
    auto callback = std::make_shared<lupine_htod_callback_data>(
        lupine_htod_callback_data{ring, captured->copy, captured->fragment,
                                  execution, callback_events});
    ++expected_copy_nodes;
    callbacks.push_back(callback);
    params.userData = callback.get();
    result = cuGraphHostNodeSetParams(node, &params);
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }

  for (size_t node_idx = 0; node_idx < node_count; ++node_idx) {
    CUgraphNode node = nodes[node_idx];
    CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
    result = cuGraphNodeGetType(node, &type);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
      CUDA_KERNEL_NODE_PARAMS params = {};
      result = cuGraphKernelNodeGetParams(node, &params);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      if (params.func == nullptr ||
          !lupine_smemcpy_cached_contains_function(
              &captured_ring->smemcpy_module, params.func)) {
        continue;
      }
      if (params.kernelParams == nullptr || params.kernelParams[0] == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
      }
      auto copy =
          *static_cast<const lupine_smemcpy_params *>(params.kernelParams[0]);
      size_t offset = 0;
      if (!captured_ring->device_data_offset(copy.source, &offset)) {
        continue;
      }
      copy.source = ring->device_data(offset);
      void *arguments[] = {&copy};
      params.kernelParams = arguments;
      params.extra = nullptr;
      result = cuGraphKernelNodeSetParams(node, &params);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      ++rebound_copy_nodes;
    } else if (type == CU_GRAPH_NODE_TYPE_MEMCPY) {
      CUDA_MEMCPY3D params = {};
      result = cuGraphMemcpyNodeGetParams(node, &params);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      size_t offset = 0;
      if (params.srcMemoryType == CU_MEMORYTYPE_HOST &&
          captured_ring->data_offset(params.srcHost, &offset)) {
        params.srcHost = ring->data(offset);
        result = cuGraphMemcpyNodeSetParams(node, &params);
        if (result != CUDA_SUCCESS) {
          return result;
        }
        ++rebound_copy_nodes;
      }
    } else if (type == CU_GRAPH_NODE_TYPE_EVENT_RECORD ||
               type == CU_GRAPH_NODE_TYPE_WAIT_EVENT) {
      bool is_record = type == CU_GRAPH_NODE_TYPE_EVENT_RECORD;
      CUevent event = nullptr;
      result = is_record ? cuGraphEventRecordNodeGetEvent(node, &event)
                         : cuGraphEventWaitNodeGetEvent(node, &event);
      if (result != CUDA_SUCCESS) {
        return result;
      }
      auto replacement = events.find(event);
      if (replacement != events.end()) {
        result = is_record
                     ? cuGraphEventRecordNodeSetEvent(node, replacement->second)
                     : cuGraphEventWaitNodeSetEvent(node, replacement->second);
        if (result != CUDA_SUCCESS) {
          return result;
        }
      }
    }
  }

  if (callbacks.size() != captured_execution->callback_count ||
      rebound_copy_nodes != expected_copy_nodes) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto resources = std::make_shared<lupine_htod_exec_resources>();
  resources->callbacks = callbacks;
  resources->original = binding->original;
  resources->prepared = binding->prepared;
  resources->context = ring->context();
  binding->resources = std::move(resources);
  if (prepared_in_place) {
    std::lock_guard<std::mutex> lock(captured_state->callbacks_mutex);
    captured_state->execution = execution;
    captured_state->callbacks = std::move(callbacks);
  }
  return CUDA_SUCCESS;
}

CUresult lupine_associate_graph_exec_resources(
    CUgraphExec exec, const lupine_htod_graph_binding &binding) {
  if (binding.resources == nullptr) {
    return CUDA_SUCCESS;
  }
  lupine_htod_exec_resource_map().insert_or_assign(exec, binding.resources);
  return CUDA_SUCCESS;
}

CUgraphNode
lupine_original_htod_graph_node(const lupine_htod_graph_binding &binding,
                                CUgraphNode node) {
  lupine_inline_buf<CUgraphNode, 32> node_buf;
  size_t node_count = 0;
  if (node == nullptr || binding.prepared == binding.original ||
      lupine_get_graph_nodes(binding.original, node_buf, &node_count) !=
          CUDA_SUCCESS) {
    return node;
  }
  for (size_t i = 0; i < node_count; ++i) {
    CUgraphNode clone = nullptr;
    if (cuGraphNodeFindInClone(&clone, node_buf.ptr[i], binding.prepared) ==
            CUDA_SUCCESS &&
        clone == node) {
      return node_buf.ptr[i];
    }
  }
  return node;
}

CUgraphNode lupine_htod_graph_exec_node(CUgraphExec exec, CUgraphNode node) {
  std::shared_ptr<lupine_htod_exec_resources> resources;
  if (node == nullptr ||
      !lupine_htod_exec_resource_map().find(exec, resources) ||
      resources->prepared == resources->original) {
    return node;
  }
  CUgraphNode prepared = nullptr;
  return cuGraphNodeFindInClone(&prepared, node, resources->prepared) ==
                 CUDA_SUCCESS
             ? prepared
             : node;
}

void lupine_release_htod_graph_binding(lupine_htod_graph_binding *binding) {
  if (binding->resources == nullptr && binding->prepared != nullptr &&
      binding->prepared != binding->original) {
    (void)cuGraphDestroy(binding->prepared);
  }
  *binding = {};
}

// cuGraphExecDestroy and cuGraphExecUpdate leave in-flight launches running.
// Keep callback data, events, and the pinned ring alive until no launch can
// still reference them. This synchronization is confined to graph execs that
// contain pageable HtoD side effects.
static CUresult lupine_drain_htod_graph_exec(CUgraphExec exec) {
  std::shared_ptr<lupine_htod_exec_resources> resources;
  if (!lupine_htod_exec_resource_map().find(exec, resources) ||
      resources->callbacks.empty()) {
    return CUDA_SUCCESS;
  }
  CUresult result = cuCtxPushCurrent_v2(resources->context);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = cuCtxSynchronize();
  CUcontext popped = nullptr;
  CUresult pop_result = cuCtxPopCurrent_v2(&popped);
  return result == CUDA_SUCCESS ? pop_result : result;
}

// An update copies the update graph's node parameters into the exec, so that
// graph is rebound to a private ring first, exactly as for instantiation.
CUresult lupine_prepare_graph_exec_update(CUgraphExec exec, CUgraph graph,
                                          lupine_htod_graph_binding *binding) {
  CUresult result = lupine_drain_htod_graph_exec(exec);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  return lupine_prepare_graph_exec_resources(graph, binding);
}

void lupine_finish_graph_exec_update(CUgraphExec exec,
                                     lupine_htod_graph_binding *binding,
                                     CUresult result, CUgraphNode *error_node) {
  if (result != CUDA_SUCCESS) {
    if (error_node != nullptr) {
      *error_node = lupine_original_htod_graph_node(*binding, *error_node);
    }
    lupine_release_htod_graph_binding(binding);
    return;
  }
  // CUDA copied the parameters, so the update clone is released with the
  // binding. Exec-node APIs still take nodes of the instantiation graph, so
  // the instantiation clone stays the translation target.
  auto resources = std::move(binding->resources);
  lupine_release_htod_graph_binding(binding);
  std::shared_ptr<lupine_htod_exec_resources> previous;
  (void)lupine_htod_exec_resource_map().find(exec, previous);
  if (resources == nullptr) {
    if (previous != nullptr) {
      previous->callbacks.clear();
    }
    return;
  }
  resources->original = nullptr;
  resources->prepared = nullptr;
  if (previous != nullptr) {
    std::swap(resources->original, previous->original);
    std::swap(resources->prepared, previous->prepared);
  }
  lupine_htod_exec_resource_map().insert_or_assign(exec, std::move(resources));
}

void lupine_finish_graph_exec_update(CUgraphExec exec,
                                     lupine_htod_graph_binding *binding,
                                     CUresult result,
                                     CUgraphExecUpdateResultInfo *info) {
#if CUDA_VERSION >= 12000
  if (result != CUDA_SUCCESS && info != nullptr) {
    info->errorFromNode =
        lupine_original_htod_graph_node(*binding, info->errorFromNode);
  }
#endif
  lupine_finish_graph_exec_update(exec, binding, result,
                                  info != nullptr ? &info->errorNode : nullptr);
}

CUresult lupine_release_graph_exec_resources(CUgraphExec exec) {
  CUresult result = lupine_drain_htod_graph_exec(exec);
  if (result == CUDA_SUCCESS) {
    lupine_htod_exec_resource_map().erase(exec);
  }
  lupine_dtoh_exec_entries dtoh;
  {
    std::lock_guard<std::mutex> lock(lupine_dtoh_exec_mutex());
    auto it = lupine_dtoh_exec_map().find(exec);
    if (it != lupine_dtoh_exec_map().end()) {
      dtoh = std::move(it->second);
      lupine_dtoh_exec_map().erase(it);
    }
  }
  if (!dtoh.entries.empty()) {
    lupine_dtoh_sync_contexts(dtoh.conn);
    for (lupine_dtoh_push_data *data : dtoh.entries) {
      lupine_release_graph_dtoh(data);
    }
  }
  lupine_free_retired_dtoh_staging();
  return result;
}

static CUresult lupine_enqueue_htod_callback(
    const std::shared_ptr<lupine_htod_graph_state> &graph_state,
    const std::shared_ptr<lupine_htod_side_effect_ring> &ring,
    const lupine_htod_copy &copy, const lupine_htod_fragment &fragment,
    const std::shared_ptr<lupine_htod_capture_events> &capture_events,
    CUstream stream) {
  if (graph_state != nullptr) {
    ++graph_state->execution->callback_count;
    auto callback =
        std::make_shared<lupine_htod_callback_data>(lupine_htod_callback_data{
            ring, copy, fragment, graph_state->execution, capture_events});
    {
      std::lock_guard<std::mutex> lock(graph_state->callbacks_mutex);
      graph_state->callbacks.push_back(callback);
    }
    return cuLaunchHostFunc(stream, lupine_htod_side_effect_callback,
                            callback.get());
  }

  auto *callback =
      new lupine_htod_callback_data{ring, copy, fragment, nullptr, nullptr};
  CUresult result =
      cuLaunchHostFunc(stream, lupine_htod_side_effect_callback, callback);
  if (result != CUDA_SUCCESS) {
    delete callback;
  }
  return result;
}

static CUresult lupine_prepare_fragment_smemcpy(
    const lupine_htod_copy &copy, const lupine_htod_fragment &fragment,
    size_t ring_offset,
    const std::shared_ptr<lupine_htod_side_effect_ring> &ring,
    lupine_smemcpy_launch_descriptor *launch, CUfunction *function) {
  lupine_smemcpy_params params = copy.smemcpy;
  params.source = ring->device_data(ring_offset);
  params.logical_offset = fragment.logical_offset;
  params.bytes = fragment.bytes;
  CUresult result = lupine_smemcpy_prepare_descriptor(
      &params, &ring->smemcpy_module.device, launch);
  if (result == CUDA_SUCCESS && !launch->use_cuda_memcpy) {
    result =
        lupine_smemcpy_cached_function(&ring->smemcpy_module, launch, function);
  }
  return result;
}

static CUresult lupine_enqueue_htod_fragment(
    const lupine_htod_copy &copy, const lupine_htod_fragment &fragment,
    const std::shared_ptr<lupine_htod_side_effect_ring> &ring,
    CUstream stream) {
  size_t ring_offset = ring->ring_offset(copy, fragment.logical_offset);
  void *host_source = ring->data(ring_offset);
  if (copy.use_cuda_memcpy) {
    if (copy.destination_is_htoa) {
      return cuMemcpyHtoAAsync_v2(copy.destination_array,
                                  copy.destination_x + fragment.logical_offset,
                                  host_source, fragment.bytes, stream);
    }
    if (copy.destination_array == nullptr) {
      return cuMemcpyHtoDAsync_v2(copy.destination_at(fragment.logical_offset),
                                  host_source, fragment.bytes, stream);
    }
    CUDA_MEMCPY3D params = {};
    params.srcMemoryType = CU_MEMORYTYPE_HOST;
    params.srcHost = host_source;
    params.srcPitch = fragment.width;
    params.srcHeight = fragment.rows;
    params.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    params.dstArray = copy.destination_array;
    params.dstLOD = copy.destination_lod;
    params.dstXInBytes = copy.destination_x + fragment.x;
    params.dstY = copy.destination_y + fragment.row;
    params.dstZ = copy.destination_z + fragment.slice;
    params.WidthInBytes = fragment.width;
    params.Height = fragment.rows;
    params.Depth = fragment.slices;
    return cuMemcpy3DAsync_v2(&params, stream);
  }

  lupine_smemcpy_launch_descriptor launch = {};
  CUfunction function = nullptr;
  CUresult result = lupine_prepare_fragment_smemcpy(copy, fragment, ring_offset,
                                                    ring, &launch, &function);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (launch.use_cuda_memcpy) {
    return cuMemcpyHtoDAsync_v2(launch.params.destination, host_source,
                                launch.params.bytes, stream);
  }
  void *arguments[] = {&launch.params};
  return cuLaunchKernel(function, launch.blocks, 1, 1, launch.threads, 1, 1, 0,
                        stream, arguments, nullptr);
}

static CUresult lupine_prepare_htod_copy(
    const lupine_htod_copy &copy,
    const std::shared_ptr<lupine_htod_side_effect_ring> &ring) {
  if (copy.use_cuda_memcpy) {
    return CUDA_SUCCESS;
  }
  for (size_t offset = 0; offset < copy.bytes;) {
    auto fragment =
        copy.fragment(offset, lupine_htod_side_effect_ring::fragment_bytes);
    lupine_smemcpy_launch_descriptor launch = {};
    CUfunction function = nullptr;
    CUresult result = lupine_prepare_fragment_smemcpy(
        copy, fragment, ring->ring_offset(copy, fragment.logical_offset), ring,
        &launch, &function);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    offset += fragment.bytes;
  }
  return CUDA_SUCCESS;
}

// A short pull is one round trip, and waking from a blocking wait would add
// tens of microseconds to it; a long one runs at wire speed, so it is waited
// for asleep instead of spinning a core for the whole transfer.
static CUresult lupine_wait_for_pull(CUevent completion) {
  auto spin_until =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
  CUresult result;
  while ((result = cuEventQuery(completion)) == CUDA_ERROR_NOT_READY) {
    if (std::chrono::steady_clock::now() >= spin_until) {
      return cuEventSynchronize(completion);
    }
  }
  return result;
}

// A large linear pull outside capture: a worker fetches fragments into slots
// once the stream reaches the copy, while the transfer stream copies earlier
// slots out, each copy held by a stream wait on its slot's fill count.
class lupine_htod_pipeline
    : public std::enable_shared_from_this<lupine_htod_pipeline> {
public:
  // Covers the chunks every lane has in flight, which clients keep near 32 MiB.
  static constexpr size_t slot_count = 8;
  static constexpr size_t slot_bytes = 8 * 1024 * 1024;

  explicit lupine_htod_pipeline(conn_t *conn, CUcontext context)
      : conn_(conn), context_(context) {}

  ~lupine_htod_pipeline() {
    if (storage_ == nullptr) {
      return;
    }
    // Abandoned fills publish every slot, so the transfer stream drains.
    lupine_with_pushed_context(context_, [&] {
      (void)cuStreamSynchronize(stream_);
      (void)cuStreamDestroy_v2(stream_);
      (void)cuMemHostUnregister(storage_);
    });
    ::operator delete(storage_, std::align_val_t(4096));
    if (quota_charged_ != 0) {
      lupine_quota_release(conn_, LUPINE_QUOTA_HOST_STAGING_BYTES,
                           quota_charged_);
    }
  }

  // Stops a fill waiting on a context that is going away.
  void abandon() { abandoned_ = true; }

  // Called with the context current; false leaves copies to the ring.
  bool prepare() {
    if (storage_ != nullptr || unavailable_) {
      return storage_ != nullptr;
    }
    unavailable_ = true;
    auto staging_guard =
        lupine_acquire_host_staging_guard(conn_, kStorageBytes, false);
    if (!staging_guard) {
      return false;
    }
    void *storage = ::operator new(kStorageBytes, std::align_val_t(4096));
    std::memset(storage, 0, kCounterBytes);
    if (cuMemHostRegister(storage, kStorageBytes, 0) != CUDA_SUCCESS) {
      ::operator delete(storage, std::align_val_t(4096));
      return false;
    }
    CUdeviceptr device = 0;
    CUstream stream = nullptr;
    // Stream memory operations need a driver option before CUDA 12; the probe
    // writes a counter no copy uses.
    if (cuMemHostGetDevicePointer_v2(&device, storage, 0) != CUDA_SUCCESS ||
        cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuStreamWriteValue32(stream,
                             device + kProbeCounter * 16 * sizeof(uint32_t), 0,
                             0) != CUDA_SUCCESS) {
      if (stream != nullptr) {
        (void)cuStreamDestroy_v2(stream);
      }
      (void)cuMemHostUnregister(storage);
      ::operator delete(storage, std::align_val_t(4096));
      return false;
    }
    storage_ = static_cast<unsigned char *>(storage);
    device_ = device;
    stream_ = stream;
    quota_charged_ = staging_guard.amount();
    staging_guard.commit();
    unavailable_ = false;
    return true;
  }

  // Queues the copy behind `stream`'s earlier work; false leaves it to the
  // ring. Called with the context current.
  CUresult enqueue(conn_t *conn, const lupine_htod_copy &copy, CUstream stream,
                   bool blocking, bool wait_for_source, bool *queued) {
    *queued = false;
    // One copy at a time: a second goes through the ring instead.
    if (busy_.exchange(true)) {
      return CUDA_SUCCESS;
    }
    if (failed_ || !prepare()) {
      busy_ = false;
      return CUDA_SUCCESS;
    }
    size_t fragments = (copy.bytes + slot_bytes - 1) / slot_bytes;
    uint32_t first = next_fill_;
    uint32_t ticket = ++copies_;
    // A counter rather than an event: the filler must make no CUDA call while
    // the device waits on it, or a call that waits for the device deadlocks.
    CUresult result = cuStreamWriteValue32(
        stream, counter_device(kReachedCounter), ticket, 0);
    if (result != CUDA_SUCCESS) {
      busy_ = false;
      return result;
    }
    next_fill_ = first + static_cast<uint32_t>(fragments);
    abandoned_ = false;
    owners_ = 2;

    // Started first, so a device queue that fills up drains as fragments land.
    auto finished = std::make_shared<std::promise<CUresult>>();
    std::future<CUresult> source_read = finished->get_future();
    std::thread([this, self = shared_from_this(), conn, copy, ticket, first,
                 fragments, wait_for_source, finished] {
      CUresult fetched = fill(conn, copy, ticket, first, fragments);
      if (!wait_for_source) {
        lupine_keep_async_error(conn, fetched);
      }
      finished->set_value(fetched);
      release();
    }).detach();

    for (size_t i = 0; i < fragments && result == CUDA_SUCCESS; ++i) {
      size_t slot = (first + i) % slot_count;
      size_t offset = i * slot_bytes;
      result =
          cuStreamWaitValue32(stream_, counter_device(slot),
                              fill_for(first + i), CU_STREAM_WAIT_VALUE_GEQ);
      if (result == CUDA_SUCCESS) {
        result = cuMemcpyHtoDAsync_v2(
            copy.destination_at(offset), this->slot(slot),
            std::min(slot_bytes, copy.bytes - offset), stream_);
      }
      if (result == CUDA_SUCCESS) {
        result = cuStreamWriteValue32(
            stream_, counter_device(slot_count + slot), fill_for(first + i), 0);
      }
    }
    if (result == CUDA_SUCCESS) {
      result = cuStreamWriteValue32(stream_, counter_device(kDoneCounter),
                                    ticket, 0);
    }
    // Only now, with every copy queued, may the caller's stream wait.
    if (result == CUDA_SUCCESS) {
      result = cuStreamWaitValue32(stream, counter_device(kDoneCounter), ticket,
                                   CU_STREAM_WAIT_VALUE_GEQ);
    }
    if (result != CUDA_SUCCESS) {
      // Whatever was queued must not wait forever; slots of fragments never
      // queued are never copied out, so later copies take the ring.
      failed_ = true;
      abandoned_ = true;
      for (size_t i = 0; i < fragments; ++i) {
        publish(counter((first + i) % slot_count), fill_for(first + i));
      }
      release();
      return result;
    }
    *queued = true;
    release();
    rpc_async_sequence_end(conn);
    if (!wait_for_source) {
      return CUDA_SUCCESS;
    }
    result = source_read.get();
    // A synchronous copy from page-locked memory returns once on the device.
    if (result == CUDA_SUCCESS && blocking &&
        !wait_counter(kDoneCounter, ticket)) {
      result = CUDA_ERROR_DEVICE_UNAVAILABLE;
    }
    return result;
  }

  // The filler and the queuing each own the pipeline until done.
  void release() {
    if (owners_.fetch_sub(1) == 1) {
      busy_ = false;
    }
  }

  // Waits for a device-written counter to reach copy `ticket`.
  bool wait_counter(size_t index, uint32_t ticket) {
    uint32_t *value = counter(index);
    for (int polls = 0;
         static_cast<int32_t>(__atomic_load_n(value, __ATOMIC_ACQUIRE) -
                              ticket) < 0;
         ++polls) {
      if (abandoned_ || lupine_bulk_lost()) {
        return false;
      }
      std::this_thread::sleep_for(
          std::chrono::microseconds(polls < 1000 ? 20 : 1000));
    }
    return true;
  }

  // Where byte `offset` of the copy filling from `first` lands, once its slot's
  // previous fragment is copied out; null when the bulk connections are gone.
  unsigned char *reserve(uint32_t first, uint64_t offset) {
    uint32_t sequence = first + static_cast<uint32_t>(offset / slot_bytes);
    if (!wait_copied_out(sequence)) {
      return nullptr;
    }
    return slot(sequence % slot_count) + offset % slot_bytes;
  }

  // Publishes a fragment once all of its bytes have landed.
  void landed(uint32_t first, uint64_t total, uint64_t offset, uint64_t bytes) {
    uint64_t start = offset / slot_bytes * slot_bytes;
    uint32_t sequence = first + static_cast<uint32_t>(offset / slot_bytes);
    size_t index = sequence % slot_count;
    if (landed_[index].fetch_add(bytes) + bytes ==
        std::min<uint64_t>(slot_bytes, total - start)) {
      landed_[index] = 0;
      publish(counter(index), fill_for(sequence));
    }
  }

private:
  static constexpr size_t kCounterBytes = 4096;
  static constexpr size_t kProbeCounter = 2 * slot_count;
  static constexpr size_t kDoneCounter = 2 * slot_count + 1;
  static constexpr size_t kReachedCounter = 2 * slot_count + 2;
  static_assert((kReachedCounter + 1) * 16 * sizeof(uint32_t) <= kCounterBytes);
  static constexpr size_t kStorageBytes =
      kCounterBytes + slot_count * slot_bytes;

  // Fill counts are 1-based so a zeroed counter never satisfies a wait.
  static uint32_t fill_for(uint32_t sequence) {
    return sequence / slot_count + 1;
  }

  uint32_t *counter(size_t index) const {
    return reinterpret_cast<uint32_t *>(storage_) + index * 16;
  }
  CUdeviceptr counter_device(size_t index) const {
    return device_ + index * 16 * sizeof(uint32_t);
  }
  unsigned char *slot(size_t index) const {
    return storage_ + kCounterBytes + index * slot_bytes;
  }
  static void publish(uint32_t *counter, uint32_t value) {
    __atomic_store_n(counter, value, __ATOMIC_RELEASE);
  }

  bool wait_copied_out(uint32_t sequence) {
    if (sequence < slot_count) {
      return true;
    }
    uint32_t *copied = counter(slot_count + sequence % slot_count);
    while (static_cast<int32_t>(__atomic_load_n(copied, __ATOMIC_ACQUIRE) -
                                fill_for(sequence - slot_count)) < 0) {
      if (abandoned_ || lupine_bulk_lost()) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
  }

  CUresult fill(conn_t *conn, const lupine_htod_copy &copy, uint32_t ticket,
                uint32_t first, size_t fragments) {
    CUresult result = wait_counter(kReachedCounter, ticket)
                          ? CUDA_SUCCESS
                          : CUDA_ERROR_DEVICE_UNAVAILABLE;
    int streamed = result == CUDA_SUCCESS
                       ? lupine_stream_client_host(conn, copy, this, first)
                       : 0;
    if (streamed != 0) {
      if (streamed < 0) {
        LUPINE_LOG_ERROR("HtoD pull transport failed");
        for (size_t i = 0; i < fragments; ++i) {
          publish(counter((first + i) % slot_count), fill_for(first + i));
        }
        for (auto &bytes : landed_) {
          bytes = 0;
        }
        return CUDA_ERROR_DEVICE_UNAVAILABLE;
      }
      return CUDA_SUCCESS;
    }
    for (size_t i = 0; i < fragments; ++i) {
      uint32_t sequence = first + static_cast<uint32_t>(i);
      size_t index = sequence % slot_count;
      (void)wait_copied_out(sequence);
      size_t offset = i * slot_bytes;
      lupine_htod_fragment fragment = copy.fragment(offset, slot_bytes);
      if (result == CUDA_SUCCESS &&
          lupine_fetch_client_host(conn, copy, fragment, slot(index)) < 0) {
        LUPINE_LOG_ERROR("HtoD pull transport failed");
        result = CUDA_ERROR_DEVICE_UNAVAILABLE;
      }
      publish(counter(index), fill_for(sequence));
    }
    return result;
  }

  conn_t *conn_ = nullptr;
  CUcontext context_ = nullptr;
  std::atomic<bool> busy_{false};
  bool unavailable_ = false;
  bool failed_ = false;
  std::atomic<bool> abandoned_{false};
  std::atomic<int> owners_{0};
  uint32_t copies_ = 0;
  unsigned char *storage_ = nullptr;
  CUdeviceptr device_ = 0;
  CUstream stream_ = nullptr;
  size_t quota_charged_ = 0;
  uint32_t next_fill_ = 0;
  std::array<std::atomic<uint64_t>, slot_count> landed_ = {};
};

static bool lupine_htod_pipeline_fits(const lupine_htod_copy &copy) {
  return copy.use_cuda_memcpy && copy.destination_array == nullptr &&
         copy.smemcpy.rows == 1 && copy.slices == 1 &&
         copy.bytes > lupine_htod_pipeline::slot_bytes;
}

static std::shared_ptr<lupine_htod_pipeline>
lupine_htod_pipeline_for(lupine_staging_state &state, CUcontext context) {
  std::lock_guard<std::mutex> lock(state.mutex);
  auto &pipeline = state.htod_pipelines[context];
  if (pipeline == nullptr) {
    pipeline = std::make_shared<lupine_htod_pipeline>(state.conn, context);
  }
  return pipeline;
}

static CUresult lupine_enqueue_client_htod_copy(
    conn_t *conn, lupine_staging_state &state, const lupine_htod_copy &copy,
    CUcontext context, CUstream stream, bool blocking, bool wait_for_source) {
  if (copy.bytes == 0) {
    return CUDA_SUCCESS;
  }
  if (lupine_htod_pipeline_fits(copy) &&
      lupine_captured_stream_resources(stream) == 0) {
    bool queued = false;
    CUresult result =
        lupine_htod_pipeline_for(state, context)
            ->enqueue(conn, copy, stream, blocking, wait_for_source, &queued);
    if (queued || result != CUDA_SUCCESS) {
      return result;
    }
  }

  CUresult result = CUDA_SUCCESS;
  auto ring = lupine_prepare_htod_side_effect_ring(state, context, result);
  if (ring == nullptr) {
    return result;
  }
  result = lupine_prepare_htod_copy(copy, ring);
  if (result != CUDA_SUCCESS) {
    return result;
  }

  lupine_capture_id capture_id = lupine_captured_stream_resources(stream);
  std::shared_ptr<lupine_htod_graph_state> graph_state;
  std::shared_ptr<lupine_htod_capture_events> capture_events;
  if (capture_id != 0) {
    graph_state = lupine_htod_graph_state_for(capture_id, ring);
    if (graph_state->execution->ring != ring) {
      return CUDA_ERROR_INVALID_CONTEXT;
    }
    result = lupine_make_htod_capture_events(context, capture_events);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    result = cuEventRecord(capture_events->fork, stream);
    if (result == CUDA_SUCCESS) {
      result =
          cuStreamWaitEvent(ring->transfer_stream(), capture_events->fork, 0);
    }
    if (result != CUDA_SUCCESS) {
      return result;
    }
  } else {
    ring->acquire_execution();
    result = cuEventRecord(ring->ordering_event(), stream);
    if (result == CUDA_SUCCESS) {
      result =
          cuStreamWaitEvent(ring->transfer_stream(), ring->ordering_event(), 0);
    }
    if (result != CUDA_SUCCESS) {
      ring->release_execution();
      return result;
    }
  }

  size_t offset = 0;
  while (offset < copy.bytes) {
    auto fragment =
        copy.fragment(offset, lupine_htod_side_effect_ring::fragment_bytes);
    // The callback and its copy share one private stream. The callback only
    // fetches this bounded fragment, so it always returns without waiting for
    // CUDA; stream order then makes the filled slot visible to the copy.
    result =
        lupine_enqueue_htod_callback(graph_state, ring, copy, fragment,
                                     capture_events, ring->transfer_stream());
    if (result == CUDA_SUCCESS) {
      result = lupine_enqueue_htod_fragment(copy, fragment, ring,
                                            ring->transfer_stream());
    }
    if (result != CUDA_SUCCESS) {
      if (capture_id == 0) {
        (void)ring->synchronize();
        ring->release_execution();
      }
      return result;
    }
    offset += fragment.bytes;
  }

  CUevent completion =
      capture_id == 0 ? ring->ordering_event() : capture_events->join;
  result = cuEventRecord(completion, ring->transfer_stream());
  if (result == CUDA_SUCCESS) {
    result = cuStreamWaitEvent(stream, completion, 0);
  }
  if (result != CUDA_SUCCESS) {
    if (capture_id == 0) {
      (void)ring->synchronize();
      ring->release_execution();
    }
    return result;
  }
  // The copy is queued. Tickets order submission, so a ticket the handler
  // claimed ends here rather than once the stream reaches the copy: a later
  // request from another lane must not wait behind work queued ahead of it.
  rpc_async_sequence_end(conn);

  // CUDA may stage pageable HtoD input before an asynchronous API returns.
  // Preserve that source-lifetime guarantee: outside capture, the callback
  // must finish pulling the client buffer before the caller can reuse it. A
  // page-locked source has no such guarantee natively, so its unanswered copy
  // returns once queued: blocking here would hold up every later request on
  // this lane, whose tickets other lanes wait for. The transfer stream keeps
  // the ring's slot in order; a writer from the CPU drains it first.
  if (capture_id == 0) {
    result = wait_for_source ? lupine_wait_for_pull(completion) : CUDA_SUCCESS;
    ring->release_execution();
    return result;
  }
  return blocking ? cuStreamSynchronize(stream) : CUDA_SUCCESS;
}

static CUresult lupine_copy_client_host_to_device(conn_t *conn, CUstream stream,
                                                  bool blocking,
                                                  const lupine_htod_copy &copy,
                                                  bool wait_for_source = true) {
  // CUDA allows the copy stream to belong to a different context from the
  // caller's current one. The staging stream and its ordering events must be
  // created in that stream's context, then leave the caller's binding intact.
  CUcontext stream_context = nullptr;
  CUresult result = cuStreamGetCtx(stream, &stream_context);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = cuCtxPushCurrent_v2(stream_context);
  if (result != CUDA_SUCCESS) {
    return result;
  }

  lupine_staging_operation operation(conn);
  result = operation.result;
  if (result == CUDA_SUCCESS) {
    result = lupine_enqueue_client_htod_copy(conn, *operation.state, copy,
                                             operation.context, stream,
                                             blocking, wait_for_source);
  }
  CUcontext popped = nullptr;
  CUresult restore = cuCtxPopCurrent_v2(&popped);
  return result == CUDA_SUCCESS ? restore : result;
}

// The pageable source travels in the request, so this thread reads it
// straight into the ring and never originates a server-to-client call: it
// may wait for the stream here without holding the call lock that a callback
// queued ahead of the copy could need. Page-locked sources still arrive by
// pull, read when the stream reaches the copy, because queued work may write
// them first.
static CUresult
lupine_copy_pushed_host_to_device(conn_t *conn, CUstream stream, bool blocking,
                                  const lupine_htod_copy &copy) {
  // A captured copy is replayed by the graph without the client, so it keeps
  // pulling at launch and the pushed bytes are dropped.
  if (lupine_captured_stream_resources(stream) != 0) {
    if (rpc_drain(conn, copy.bytes) < 0) {
      return CUDA_ERROR_DEVICE_UNAVAILABLE;
    }
    return lupine_copy_client_host_to_device(conn, stream, blocking, copy);
  }

  CUcontext stream_context = nullptr;
  CUresult result = cuStreamGetCtx(stream, &stream_context);
  if (result == CUDA_SUCCESS) {
    result = cuCtxPushCurrent_v2(stream_context);
  }
  if (result != CUDA_SUCCESS) {
    return rpc_drain(conn, copy.bytes) < 0 ? CUDA_ERROR_DEVICE_UNAVAILABLE
                                           : result;
  }

  // The driver stages a small pageable source before an async copy returns,
  // without waiting for the stream, so a small linear copy goes to it
  // directly and this handler never waits on the stream.
  if (!blocking && copy.bytes <= LUPINE_INLINE_HTOD_BYTES &&
      copy.use_cuda_memcpy && copy.destination_array == nullptr &&
      copy.slices == 1 && copy.smemcpy.rows == 1) {
    unsigned char source[LUPINE_INLINE_HTOD_BYTES];
    result = rpc_read(conn, source, copy.bytes) < 0
                 ? CUDA_ERROR_DEVICE_UNAVAILABLE
                 : cuMemcpyHtoDAsync_v2(copy.smemcpy.destination, source,
                                        copy.bytes, stream);
    CUcontext popped = nullptr;
    CUresult restore = cuCtxPopCurrent_v2(&popped);
    return result == CUDA_SUCCESS ? restore : result;
  }

  lupine_staging_operation operation(conn);
  result = operation.result;
  std::shared_ptr<lupine_htod_side_effect_ring> ring;
  if (result == CUDA_SUCCESS) {
    ring = lupine_prepare_htod_side_effect_ring(*operation.state,
                                                operation.context, result);
  }
  if (result == CUDA_SUCCESS) {
    result = lupine_prepare_htod_copy(copy, ring);
  }
  bool executing = false;
  if (result == CUDA_SUCCESS) {
    ring->acquire_execution();
    executing = true;
    // This copy writes the ring's slot from the CPU, so an unanswered pull
    // still queued on the transfer stream must leave it first.
    result = ring->synchronize();
  }
  if (result == CUDA_SUCCESS) {
    result = cuEventRecord(ring->ordering_event(), stream);
    if (result == CUDA_SUCCESS) {
      result =
          cuStreamWaitEvent(ring->transfer_stream(), ring->ordering_event(), 0);
    }
  }

  // The body is consumed whole even after a failure so the lane stays in
  // sync; fragments past the failure are read and dropped.
  size_t offset = 0;
  while (offset < copy.bytes) {
    auto fragment =
        copy.fragment(offset, lupine_htod_side_effect_ring::fragment_bytes);
    void *slot =
        ring == nullptr
            ? nullptr
            : ring->data(ring->ring_offset(copy, fragment.logical_offset));
    int read = slot == nullptr ? rpc_drain(conn, fragment.bytes)
                               : rpc_read(conn, slot, fragment.bytes);
    if (read < 0) {
      result = CUDA_ERROR_DEVICE_UNAVAILABLE;
      break;
    }
    offset += fragment.bytes;
    if (result == CUDA_SUCCESS) {
      result = lupine_enqueue_htod_fragment(copy, fragment, ring,
                                            ring->transfer_stream());
    }
    // The ring holds one fragment: the copy must leave it before the next one
    // lands.
    if (result == CUDA_SUCCESS) {
      result = ring->synchronize();
    }
  }
  if (executing) {
    (void)ring->synchronize();
    ring->release_execution();
  }
  CUcontext popped = nullptr;
  CUresult restore = cuCtxPopCurrent_v2(&popped);
  return result == CUDA_SUCCESS ? restore : result;
}

static lupine_htod_copy lupine_make_linear_htod_copy(CUdeviceptr destination,
                                                     const void *source,
                                                     size_t bytes) {
  lupine_htod_copy copy = {};
  copy.source = source;
  copy.source_row_stride = bytes;
  copy.source_slice_stride = bytes;
  copy.slices = 1;
  copy.bytes = bytes;
  copy.use_cuda_memcpy = true;
  copy.smemcpy.destination = destination;
  copy.smemcpy.width = bytes;
  copy.smemcpy.rows = 1;
  copy.smemcpy.destination_row_stride = bytes;
  copy.smemcpy.destination_slice_stride = bytes;
  return copy;
}

static lupine_htod_copy lupine_make_htoa_copy(CUarray destination,
                                              size_t destination_offset,
                                              const void *source,
                                              size_t bytes) {
  lupine_htod_copy copy = lupine_make_linear_htod_copy(0, source, bytes);
  copy.destination_is_htoa = true;
  copy.destination_array = destination;
  copy.destination_x = destination_offset;
  return copy;
}

static lupine_htod_copy
lupine_make_3d_htod_copy(const CUDA_MEMCPY3D &original) {
  lupine_htod_copy copy = {};
  copy.bytes = original.WidthInBytes * original.Height * original.Depth;
  if (copy.bytes == 0) {
    return copy;
  }
  const size_t source_slice_stride = original.srcHeight * original.srcPitch;
  copy.source = static_cast<const unsigned char *>(original.srcHost) +
                original.srcZ * source_slice_stride +
                original.srcY * original.srcPitch + original.srcXInBytes;
  copy.source_row_stride = original.srcPitch;
  copy.source_slice_stride = source_slice_stride;
  copy.slices = original.Depth;
  copy.smemcpy.width = original.WidthInBytes;
  copy.smemcpy.rows = original.Height;
  if (original.dstMemoryType == CU_MEMORYTYPE_ARRAY) {
    copy.use_cuda_memcpy = true;
    copy.destination_array = original.dstArray;
    copy.destination_lod = original.dstLOD;
    copy.destination_x = original.dstXInBytes;
    copy.destination_y = original.dstY;
    copy.destination_z = original.dstZ;
    copy.smemcpy.destination_row_stride = original.WidthInBytes;
    copy.smemcpy.destination_slice_stride =
        original.WidthInBytes * original.Height;
  } else {
    copy.smemcpy.destination =
        original.dstDevice +
        original.dstZ * original.dstHeight * original.dstPitch +
        original.dstY * original.dstPitch + original.dstXInBytes;
    copy.smemcpy.destination_row_stride = original.dstPitch;
    copy.smemcpy.destination_slice_stride =
        original.dstPitch * original.dstHeight;
  }
  return copy;
}

static void lupine_server_forget_context_metadata(lupine_staging_state &state,
                                                  CUcontext context) {
  state.created_contexts.erase(context);
  state.htod_rings.erase(context);
  state.fetch_streams.erase(context);
  if (auto it = state.htod_pipelines.find(context);
      it != state.htod_pipelines.end()) {
    it->second->abandon();
    state.htod_pipelines.erase(it);
  }
  for (auto it = state.primary_contexts.begin();
       it != state.primary_contexts.end();) {
    it = it->second == context ? state.primary_contexts.erase(it)
                               : std::next(it);
  }
}

bool lupine_server_initialize_connection(conn_t *conn) {
  if (conn == nullptr) {
    return false;
  }
  auto state = std::make_unique<lupine_staging_state>();
  state->conn = conn;
  auto &reg = lupine_staging_states();
  std::lock_guard<std::mutex> lock(reg.mutex);
  return reg.states.emplace(conn, std::move(state)).second;
}

CUresult lupine_server_prepare_htod_capture(conn_t *conn) {
  auto *state = lupine_staging_state_for(conn);
  if (state == nullptr) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  CUcontext context = nullptr;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS || context == nullptr) {
    return result == CUDA_SUCCESS ? CUDA_ERROR_INVALID_CONTEXT : result;
  }
  auto ring = lupine_prepare_htod_side_effect_ring(*state, context, result);
  return ring == nullptr ? result : ring->synchronize();
}

void lupine_server_begin_lifecycle_transaction(conn_t *conn) {
  auto *state = lupine_staging_state_for(conn);
  if (state != nullptr) {
    state->lifecycle_mutex.lock();
  }
}

void lupine_server_end_lifecycle_transaction(conn_t *conn) {
  auto *state = lupine_staging_state_for(conn);
  if (state != nullptr) {
    state->lifecycle_mutex.unlock();
  }
}

void lupine_server_note_context(conn_t *conn, CUcontext context,
                                CUresult result, CUdevice primary_device) {
  auto *state = (result == CUDA_SUCCESS && context != nullptr)
                    ? lupine_staging_state_for(conn)
                    : nullptr;
  if (state == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(state->mutex);
  if (primary_device < 0) {
    state->created_contexts.insert(context);
  } else {
    state->primary_contexts[primary_device] = context;
  }
}

static void lupine_extract_context_staging_locked(
    lupine_staging_state &state, CUcontext context,
    std::shared_ptr<lupine_htod_side_effect_ring> &ring,
    std::shared_ptr<lupine_fetch_stream> &fetch_stream,
    std::shared_ptr<lupine_htod_pipeline> &pipeline) {
  state.teardown_contexts.insert(context);
  if (auto it = state.htod_pipelines.find(context);
      it != state.htod_pipelines.end()) {
    pipeline = std::move(it->second);
    pipeline->abandon();
    state.htod_pipelines.erase(it);
  }
  if (auto it = state.htod_rings.find(context); it != state.htod_rings.end()) {
    ring = std::move(it->second);
    state.htod_rings.erase(it);
  }
  if (auto it = state.fetch_streams.find(context);
      it != state.fetch_streams.end()) {
    fetch_stream = std::move(it->second);
    state.fetch_streams.erase(it);
  }
}

CUcontext lupine_server_primary_context(conn_t *conn, CUdevice device) {
  auto *state = lupine_staging_state_for(conn);
  if (state == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(state->mutex);
  auto it = state->primary_contexts.find(device);
  return it != state->primary_contexts.end() ? it->second : nullptr;
}

void lupine_server_prepare_primary_context(conn_t *conn, CUdevice device) {
  auto *state = lupine_staging_state_for(conn);
  if (state == nullptr) {
    return;
  }
  std::shared_ptr<lupine_htod_side_effect_ring> ring;
  std::shared_ptr<lupine_fetch_stream> fetch_stream;
  std::shared_ptr<lupine_htod_pipeline> pipeline;
  {
    std::unique_lock<std::mutex> lock(state->mutex);
    state->teardown_devices.insert(device);
    state->condition.wait(lock,
                          [&] { return !state->staging_operation_active; });
    auto it = state->primary_contexts.find(device);
    if (it != state->primary_contexts.end()) {
      lupine_extract_context_staging_locked(*state, it->second, ring,
                                            fetch_stream, pipeline);
    }
  }
}

void lupine_server_finish_primary_context(conn_t *conn, CUdevice device,
                                          bool reset, CUresult result) {
  auto *state = lupine_staging_state_for(conn);
  if (state == nullptr) {
    return;
  }
  CUcontext context = nullptr;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    if (auto it = state->primary_contexts.find(device);
        it != state->primary_contexts.end()) {
      context = it->second;
    }
  }
  unsigned int flags = 0;
  int active = 0;
  CUresult state_result = cuDevicePrimaryCtxGetState(device, &flags, &active);

  std::unique_lock<std::mutex> lock(state->mutex);
  if (context != nullptr && (reset || result != CUDA_SUCCESS ||
                             state_result != CUDA_SUCCESS || active == 0)) {
    state->condition.wait(lock,
                          [&] { return !state->staging_operation_active; });
    lupine_server_forget_context_metadata(*state, context);
  }
  state->teardown_devices.erase(device);
  state->teardown_contexts.erase(context);
}

void lupine_server_prepare_context_destroy(conn_t *conn, CUcontext context) {
  auto *state = lupine_staging_state_for(conn);
  if (state == nullptr) {
    return;
  }
  // Streams, modules, and mapped registrations belong to the live context.
  // Drop the registry's ownership while the caller still has it current.
  std::shared_ptr<lupine_htod_side_effect_ring> ring;
  std::shared_ptr<lupine_fetch_stream> fetch_stream;
  std::shared_ptr<lupine_htod_pipeline> pipeline;
  std::unique_lock<std::mutex> lock(state->mutex);
  state->teardown_contexts.insert(context);
  state->condition.wait(lock, [&] { return !state->staging_operation_active; });
  lupine_extract_context_staging_locked(*state, context, ring, fetch_stream,
                                        pipeline);
}

void lupine_server_finish_context_teardown(conn_t *conn, CUcontext context,
                                           bool forget) {
  auto *state = lupine_staging_state_for(conn);
  if (state == nullptr) {
    return;
  }
  std::unique_lock<std::mutex> lock(state->mutex);
  if (forget) {
    state->condition.wait(lock,
                          [&] { return !state->staging_operation_active; });
    // Destructive APIs can return a deferred error after taking effect. Detach
    // every old handle on any result; leaking is safer than stale-handle reuse.
    lupine_server_forget_context_metadata(*state, context);
  }
  state->teardown_contexts.erase(context);
}

void lupine_server_cleanup_connection(conn_t *conn) {
  lupine_server_cleanup_log_callbacks(conn);
  std::unique_ptr<lupine_staging_state> owned_state;
  {
    auto &reg = lupine_staging_states();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.states.find(conn);
    if (it == reg.states.end()) {
      return;
    }
    owned_state = std::move(it->second);
    reg.states.erase(it);
  }
  std::lock_guard<std::mutex> lock(owned_state->mutex);
  for (auto &entry : owned_state->htod_pipelines) {
    entry.second->abandon();
  }
}

int lupine_write_lifecycle_response(conn_t *conn, int request_id,
                                    CUresult result) {
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

static int lupine_serve_memcpy_htod(conn_t *conn, bool async) {
  CUdeviceptr destination = 0;
  const void *source = nullptr;
  // The client waits for no answer to a copy it sends fire-and-forget.
  bool fire_and_forget = !rpc_request_awaited(conn);
  bool is_server_authoritative = false;
  uint64_t pushed_bytes = 0;
  size_t bytes = 0;
  CUstream stream = CU_STREAM_LEGACY;
  CUresult result = CUDA_SUCCESS;

  if (rpc_read(conn, &is_server_authoritative,
               sizeof(is_server_authoritative)) < 0 ||
      rpc_read(conn, &destination, sizeof(destination)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      (async && rpc_read(conn, &stream, sizeof(stream)) < 0) ||
      rpc_read(conn, &source, sizeof(source)) < 0 ||
      rpc_read(conn, &pushed_bytes, sizeof(pushed_bytes)) < 0) {
    return -1;
  }
  // A fire-and-forget copy holds its ticket until the copy is queued, not
  // until the stream reaches it, and a failure reaches the client from its
  // next synchronize.
  if (pushed_bytes != 0) {
    result = lupine_copy_pushed_host_to_device(
        conn, stream, !async && !fire_and_forget,
        lupine_make_linear_htod_copy(destination, source, bytes));
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  if (bytes != 0 && is_server_authoritative) {
    result =
        (async || fire_and_forget)
            ? cuMemcpyAsync(destination, reinterpret_cast<CUdeviceptr>(source),
                            bytes, stream)
            : cuMemcpy(destination, reinterpret_cast<CUdeviceptr>(source),
                       bytes);
  } else if (bytes != 0 && pushed_bytes == 0) {
    result = lupine_copy_client_host_to_device(
        conn, stream, !async,
        lupine_make_linear_htod_copy(destination, source, bytes),
        !fire_and_forget);
  }
  // An unanswered copy's failure reaches the client from its next
  // synchronize, as a launch's does.
  if (lupine_unanswered(conn, result)) {
    return 0;
  }
  return lupine_write_lifecycle_response(conn, request_id, result);
}

int handle_cuMemcpyHtoD_v2(conn_t *conn) {
  return lupine_serve_memcpy_htod(conn, false);
}

// The copy RPC reaches the caller's lane before any of its chunks and lends
// the copy a few page-locked chunk buffers. Chunks land in them on the bulk
// connections, in any order, and the copy RPC queues each one's device copy as
// it lands, so the copy stays FIFO behind the client's earlier work on that
// lane. A buffer goes back to the chunks once its device copy has run, so the
// network and the device overlap; a chunk waits for a free buffer, which holds
// the bulk connections back while the device falls behind.
struct lupine_bulk_chunk {
  size_t offset = 0;
  size_t bytes = 0;
  lupine_dtoh_staging buffer;
};

enum class bulk_target { waiting, direct, pipeline, buffered, discard };

struct lupine_bulk_staging {
  bulk_target target = bulk_target::waiting;
  // A host destination takes its chunks directly, up to host_bytes, as does a
  // pipeline's slots from fill sequence pipeline_first.
  unsigned char *host = nullptr;
  size_t host_bytes = 0;
  lupine_htod_pipeline *pipeline = nullptr;
  uint32_t pipeline_first = 0;
  size_t capacity = 0;
  std::vector<lupine_dtoh_staging> free;
  std::deque<lupine_bulk_chunk> landed;
  size_t received = 0;
  // Chunks being received; the landing outlives them.
  unsigned int writers = 0;
};

// Each lane holds a buffer for as long as its chunk takes to arrive, so every
// lane needs one, plus as many again for chunks waiting on their device copy.
static size_t lupine_bulk_chunk_buffers() {
  return std::max<size_t>(16, 2 * static_cast<size_t>(std::max(
                                      0, lupine_raw_bulk_connections.load())));
}
static std::mutex lupine_bulk_staging_mutex;
static std::condition_variable lupine_bulk_staging_progress;
static std::unordered_map<uint64_t, lupine_bulk_staging> lupine_bulk_stagings;
static bool lupine_bulk_connection_lost = false;

void lupine_server_bulk_connection_lost() {
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_bulk_connection_lost = true;
  lupine_bulk_staging_progress.notify_all();
}

// Lands one chunk of copy_id: receive(destination, bytes) reads its payload
// into destination, or discards it when destination is null.
template <typename Receive>
static int lupine_land_bulk_chunk(uint64_t copy_id, uint64_t offset,
                                  uint64_t bytes, Receive receive) {
  unsigned char *destination = nullptr;
  lupine_dtoh_staging buffer;
  lupine_htod_pipeline *pipeline = nullptr;
  uint32_t first = 0;
  uint64_t total = 0;
  {
    std::unique_lock<std::mutex> lock(lupine_bulk_staging_mutex);
    lupine_bulk_staging &staging = lupine_bulk_stagings[copy_id];
    lupine_bulk_staging_progress.wait(lock, [&] {
      return lupine_bulk_connection_lost ||
             (staging.target != bulk_target::waiting &&
              (staging.target != bulk_target::buffered ||
               !staging.free.empty()));
    });
    if (lupine_bulk_connection_lost) {
      return -1;
    }
    bool fits =
        offset <= staging.host_bytes && bytes <= staging.host_bytes - offset;
    if (staging.target == bulk_target::pipeline && fits) {
      pipeline = staging.pipeline;
      first = staging.pipeline_first;
      total = staging.host_bytes;
    } else if (staging.target == bulk_target::direct && fits) {
      destination = staging.host + offset;
    } else if (staging.target == bulk_target::buffered &&
               bytes <= staging.capacity) {
      buffer = staging.free.back();
      staging.free.pop_back();
      destination = static_cast<unsigned char *>(buffer.host);
    }
    ++staging.writers;
  }
  bool received = true;
  if (pipeline != nullptr) {
    // A chunk may span two slots.
    for (uint64_t done = 0; done < bytes;) {
      uint64_t at = offset + done;
      uint64_t piece = std::min<uint64_t>(
          bytes - done, lupine_htod_pipeline::slot_bytes -
                            at % lupine_htod_pipeline::slot_bytes);
      if (receive(pipeline->reserve(first, at), piece) < 0) {
        received = false;
        break;
      }
      pipeline->landed(first, total, at, piece);
      done += piece;
    }
  } else {
    received = receive(destination, bytes) >= 0;
  }
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_bulk_staging &staging = lupine_bulk_stagings[copy_id];
  --staging.writers;
  if (received) {
    staging.received += bytes;
  }
  if (buffer.host != nullptr) {
    if (received) {
      staging.landed.push_back({offset, bytes, buffer});
    } else {
      staging.free.push_back(buffer);
    }
  }
  lupine_bulk_staging_progress.notify_all();
  return received ? 0 : -1;
}

int handle_lupineBulkChunk(conn_t *conn) {
  uint64_t copy_id = 0;
  uint64_t total = 0;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  if (rpc_read(conn, &copy_id, sizeof(copy_id)) < 0 ||
      rpc_read(conn, &total, sizeof(total)) < 0 ||
      rpc_read(conn, &offset, sizeof(offset)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0) {
    return -1;
  }
  // One RPC can span two pipeline slots. Keep its read open for both.
  int result = lupine_land_bulk_chunk(
      copy_id, offset, bytes, [conn](unsigned char *destination, size_t size) {
        return destination != nullptr ? rpc_read(conn, destination, size)
                                      : rpc_drain(conn, size);
      });
  return result < 0 || rpc_read_end(conn) < 0 ? -1 : 0;
}

static uint64_t lupine_open_bulk_landing(unsigned char *host, size_t bytes,
                                         lupine_htod_pipeline *pipeline,
                                         uint32_t first) {
  // Above any id a client numbers its own copies with.
  static std::atomic<uint64_t> next_landing{uint64_t{1} << 61};
  if (!lupine_tunnel_ready && lupine_raw_bulk_connections.load() == 0) {
    return 0;
  }
  uint64_t copy_id = next_landing.fetch_add(1);
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  if (lupine_bulk_connection_lost) {
    return 0;
  }
  lupine_bulk_staging &staging = lupine_bulk_stagings[copy_id];
  staging.target = pipeline ? bulk_target::pipeline : bulk_target::direct;
  staging.host = host;
  staging.host_bytes = bytes;
  staging.pipeline = pipeline;
  staging.pipeline_first = first;
  lupine_bulk_staging_progress.notify_all();
  return copy_id;
}

static bool lupine_close_bulk_landing(uint64_t copy_id, bool pushed) {
  std::unique_lock<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_bulk_staging &staging = lupine_bulk_stagings[copy_id];
  if (pushed) {
    lupine_bulk_staging_progress.wait(lock, [&] {
      return lupine_bulk_connection_lost ||
             staging.received == staging.host_bytes;
    });
  }
  lupine_bulk_staging_progress.wait(lock, [&] { return staging.writers == 0; });
  bool complete = !pushed || staging.received == staging.host_bytes;
  lupine_bulk_stagings.erase(copy_id);
  return complete;
}

int handle_lupineMemcpyHtoDBulk(conn_t *conn) {
  uint64_t copy_id = 0;
  uint64_t destination = 0;
  size_t bytes = 0;
  // A host destination is the server's copy of a client host allocation, the
  // same memory lupineManagedHostFlush writes. A raw-lane client sets
  // LUPINE_BULK_EXTENDED and follows with its chunk size and stream.
  uint8_t flags = 0;
  uint64_t chunk_bytes = LUPINE_RPC_TRANSFER_CHUNK_BYTES;
  CUstream stream = CU_STREAM_LEGACY;
  int request_id = -1;
  if (rpc_read(conn, &copy_id, sizeof(copy_id)) < 0 ||
      rpc_read(conn, &destination, sizeof(destination)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      ((flags & LUPINE_BULK_EXTENDED) != 0 &&
       (rpc_read(conn, &chunk_bytes, sizeof(chunk_bytes)) < 0 ||
        rpc_read(conn, &stream, sizeof(stream)) < 0)) ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  bool to_host = (flags & LUPINE_BULK_TO_HOST) != 0;
  chunk_bytes =
      std::clamp<uint64_t>(chunk_bytes, 1, LUPINE_RPC_TRANSFER_CHUNK_BYTES);

  CUresult result = CUDA_SUCCESS;
  std::vector<lupine_dtoh_staging> buffers;
  std::vector<CUevent> events;
  // The stream may belong to a context that is not current; its copies and
  // events live there.
  bool pushed_context = false;
  if (!to_host && stream != nullptr && stream != CU_STREAM_LEGACY &&
      stream != CU_STREAM_PER_THREAD) {
    CUcontext stream_context = nullptr;
    pushed_context = cuStreamGetCtx(stream, &stream_context) == CUDA_SUCCESS &&
                     cuCtxPushCurrent_v2(stream_context) == CUDA_SUCCESS;
  }
  if (!to_host) {
    CUcontext context = nullptr;
    result = cuCtxGetCurrent(&context);
    if (result == CUDA_SUCCESS && context == nullptr) {
      result = CUDA_ERROR_INVALID_CONTEXT;
    }
    size_t chunks = (bytes + chunk_bytes - 1) / chunk_bytes;
    while (result == CUDA_SUCCESS &&
           buffers.size() < std::min(lupine_bulk_chunk_buffers(), chunks)) {
      lupine_dtoh_staging buf =
          lupine_take_dtoh_staging(conn, stream, chunk_bytes);
      if (buf.host == nullptr) {
        if (buffers.empty()) {
          result = CUDA_ERROR_OUT_OF_MEMORY;
        }
        break;
      }
      buffers.push_back(buf);
    }
  }
  // Device copies queued from the chunk buffers, oldest first.
  std::deque<std::pair<lupine_bulk_chunk, CUevent>> queued;
  std::unique_lock<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_bulk_staging &staging = lupine_bulk_stagings[copy_id];
  staging.target = to_host                  ? bulk_target::direct
                   : result == CUDA_SUCCESS ? bulk_target::buffered
                                            : bulk_target::discard;
  staging.host =
      to_host ? reinterpret_cast<unsigned char *>(destination) : nullptr;
  staging.host_bytes = to_host ? bytes : 0;
  staging.capacity = chunk_bytes;
  staging.free = std::move(buffers);
  lupine_bulk_staging_progress.notify_all();
  auto retire = [&](CUresult done) {
    if (done != CUDA_SUCCESS && result == CUDA_SUCCESS) {
      result = done;
    }
    staging.free.push_back(queued.front().first.buffer);
    events.push_back(queued.front().second);
    queued.pop_front();
    lupine_bulk_staging_progress.notify_all();
  };
  for (;;) {
    while (!queued.empty()) {
      CUresult done = cuEventQuery(queued.front().second);
      if (done == CUDA_ERROR_NOT_READY) {
        break;
      }
      retire(done);
    }
    if (!staging.landed.empty()) {
      lupine_bulk_chunk chunk = staging.landed.front();
      staging.landed.pop_front();
      lock.unlock();
      CUevent event = nullptr;
      if (!events.empty()) {
        event = events.back();
        events.pop_back();
      }
      CUresult issued = result;
      if (issued == CUDA_SUCCESS && event == nullptr) {
        issued = cuEventCreate(&event, CU_EVENT_DISABLE_TIMING);
      }
      if (issued == CUDA_SUCCESS) {
        issued = cuMemcpyHtoDAsync_v2(
            static_cast<CUdeviceptr>(destination + chunk.offset),
            chunk.buffer.host, chunk.bytes, stream);
      }
      if (issued == CUDA_SUCCESS) {
        issued = cuEventRecord(event, stream);
        if (issued != CUDA_SUCCESS) {
          // The event does not cover this copy. Wait before recycling its
          // source.
          (void)cuStreamSynchronize(stream);
        }
      }
      lock.lock();
      if (issued != CUDA_SUCCESS) {
        if (result == CUDA_SUCCESS) {
          result = issued;
        }
        if (event != nullptr) {
          events.push_back(event);
        }
        staging.free.push_back(chunk.buffer);
        lupine_bulk_staging_progress.notify_all();
      } else {
        queued.emplace_back(chunk, event);
      }
      continue;
    }
    if (lupine_bulk_connection_lost || staging.received == bytes) {
      break;
    }
    if (!queued.empty()) {
      CUevent oldest = queued.front().second;
      lock.unlock();
      CUresult done = cuEventSynchronize(oldest);
      lock.lock();
      retire(done);
      continue;
    }
    lupine_bulk_staging_progress.wait(lock, [&] {
      return lupine_bulk_connection_lost || !staging.landed.empty() ||
             staging.received == bytes;
    });
  }
  // Without an answer to hold back, copies still running keep their buffers
  // until a host function behind them hands the buffers back.
  if (!queued.empty() && (flags & LUPINE_BULK_UNANSWERED) != 0) {
    auto *held = new std::vector<lupine_dtoh_staging>();
    for (auto &entry : queued) {
      held->push_back(entry.first.buffer);
      events.push_back(entry.second);
    }
    lock.unlock();
    CUresult launched = cuLaunchHostFunc(
        stream,
        [](void *opaque) {
          auto *buffers =
              static_cast<std::vector<lupine_dtoh_staging> *>(opaque);
          for (const lupine_dtoh_staging &buffer : *buffers) {
            lupine_give_back_dtoh_staging(buffer);
          }
          delete buffers;
        },
        held);
    lock.lock();
    if (launched == CUDA_SUCCESS) {
      queued.clear();
    } else {
      delete held;
      events.resize(events.size() - queued.size());
    }
  }
  while (!queued.empty()) {
    CUevent oldest = queued.front().second;
    lock.unlock();
    CUresult done = cuEventSynchronize(oldest);
    lock.lock();
    retire(done);
  }
  if (result == CUDA_SUCCESS && staging.received != bytes) {
    result = CUDA_ERROR_DEVICE_UNAVAILABLE;
  }
  lupine_bulk_staging_progress.wait(lock, [&] { return staging.writers == 0; });
  for (const lupine_bulk_chunk &chunk : staging.landed) {
    staging.free.push_back(chunk.buffer);
  }
  buffers = std::move(staging.free);
  lupine_bulk_stagings.erase(copy_id);
  lock.unlock();
  for (CUevent event : events) {
    (void)cuEventDestroy_v2(event);
  }
  for (const lupine_dtoh_staging &buffer : buffers) {
    lupine_give_back_dtoh_staging(buffer);
  }
  if (pushed_context) {
    CUcontext popped = nullptr;
    (void)cuCtxPopCurrent_v2(&popped);
  }
  if ((flags & LUPINE_BULK_UNANSWERED) != 0) {
    lupine_keep_async_error(conn, result);
    return 0;
  }
  return lupine_write_lifecycle_response(conn, request_id, result);
}

// A striped DtoH holds the caller's lane until every reader it announced has
// finished, so the copy stays FIFO there. Each reader, one per bulk connection,
// claims chunks from the shared counter, copies them on the caller's context
// and stream, and streams them back; a connection whose window has collapsed
// simply claims fewer.
struct lupine_bulk_read {
  bool ready = false;
  CUcontext context = nullptr;
  CUdeviceptr source = 0;
  // A pushed delivery's bytes, already on the host, instead of `source`.
  const unsigned char *host = nullptr;
  size_t total = 0;
  CUstream stream = CU_STREAM_LEGACY;
  size_t next = 0;
  unsigned int arrived = 0;
  unsigned int finished = 0;
  CUresult result = CUDA_SUCCESS;
  // A pushed delivery's push lane, and the staging it releases when retired.
  lupine_dtoh_push *owner = nullptr;
  lupine_dtoh_staging staging;
  size_t reserved = 0;
};

struct lupine_push_bulk_release {
  lupine_dtoh_push *owner = nullptr;
  lupine_dtoh_staging staging;
  size_t reserved = 0;
};

static std::unordered_map<uint64_t, lupine_bulk_read> lupine_bulk_reads;
// Deliveries are published in number order, but may retire out of order.
static uint64_t lupine_published_push_bulk_number = 0;
static bool lupine_push_bulk_closed = false;

// Under lupine_bulk_staging_mutex. A pushed delivery is done once every reader
// that came has finished and at least one did, or no reader will come; a
// reader arriving later finds it retired. Hands back what to release.
static bool lupine_retire_push_bulk_locked(uint64_t copy_id,
                                           lupine_push_bulk_release *release) {
  auto it = lupine_bulk_reads.find(copy_id);
  if (it == lupine_bulk_reads.end()) {
    return false;
  }
  const lupine_bulk_read &read = it->second;
  if (read.owner == nullptr || !read.ready || read.finished != read.arrived ||
      (read.finished == 0 && !read.owner->stopped &&
       !lupine_bulk_connection_lost)) {
    return false;
  }
  *release = {read.owner, read.staging, read.reserved};
  lupine_bulk_reads.erase(it);
  return true;
}

static void lupine_release_push_bulk(const lupine_push_bulk_release &release) {
  lupine_give_back_dtoh_staging(release.staging);
  std::lock_guard<std::mutex> lock(release.owner->mutex);
  release.owner->reserved_bytes -= release.reserved;
  --release.owner->bulk_outstanding;
  release.owner->changed.notify_all();
}

static int lupine_write_bulk_read_frame(conn_t *conn, int request_id,
                                        uint64_t offset, const void *data,
                                        uint64_t bytes) {
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &offset, sizeof(offset)) < 0 ||
                 rpc_write(conn, &bytes, sizeof(bytes)) < 0 ||
                 (bytes > 0 && rpc_write(conn, data, bytes) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Small enough that every lane takes several chunks of a copy, large enough
// that a chunk's fixed cost stays small next to its bytes.
// Two chunks for every connection that may read them.
static size_t lupine_bulk_read_chunk_bytes(size_t total) {
  size_t readers = std::max<size_t>(
      8, static_cast<size_t>(std::max(0, lupine_raw_bulk_connections.load())));
  return std::clamp<size_t>((total / (2 * readers) + 65535) & ~size_t{65535},
                            LUPINE_BULK_CHUNK_MIN_BYTES,
                            LUPINE_BULK_CHUNK_MAX_BYTES);
}

// Serves one reader of copy_id: write(offset, data, bytes) sends a chunk, and
// a final zero-byte frame ends it. Two chunks are in flight per reader, so a
// chunk's device copy runs while the one before it is sent.
template <typename Write>
static int lupine_serve_bulk_read(conn_t *conn, uint64_t copy_id, Write write) {
  bool push_bulk = (copy_id & kPushBulkBit) != 0;
  struct slot {
    lupine_dtoh_staging host;
    CUevent copied = nullptr;
    size_t offset = 0;
    size_t bytes = 0;
    bool busy = false;
  };
  slot slots[2];
  int status = 0;
  std::unique_lock<std::mutex> lock(lupine_bulk_staging_mutex);
  if (push_bulk &&
      (lupine_push_bulk_closed ||
       ((copy_id & ~kPushBulkBit) <= lupine_published_push_bulk_number &&
        lupine_bulk_reads.count(copy_id) == 0))) {
    lock.unlock();
    return write(0, nullptr, 0);
  }
  lupine_bulk_read &read = lupine_bulk_reads[copy_id];
  ++read.arrived;
  lupine_bulk_staging_progress.wait(lock, [&] {
    return read.ready || lupine_bulk_connection_lost ||
           (push_bulk && lupine_push_bulk_closed);
  });
  size_t chunk_bytes = lupine_bulk_read_chunk_bytes(read.total);
  if (read.ready && read.result == CUDA_SUCCESS && read.host == nullptr) {
    CUcontext context = read.context;
    CUstream stream = read.stream;
    lock.unlock();
    CUresult result = cuCtxSetCurrent(context);
    for (slot &s : slots) {
      if (result == CUDA_SUCCESS) {
        s.host = lupine_take_dtoh_staging(conn, stream, chunk_bytes);
        if (s.host.host == nullptr) {
          result = CUDA_ERROR_OUT_OF_MEMORY;
        } else {
          result = cuEventCreate(&s.copied, CU_EVENT_DISABLE_TIMING);
        }
      }
    }
    lock.lock();
    if (result != CUDA_SUCCESS && read.result == CUDA_SUCCESS) {
      read.result = result;
    }
  }
  // Claims the next chunk into s and queues its device copy.
  auto claim = [&](slot &s) {
    if (!read.ready || lupine_bulk_connection_lost ||
        read.result != CUDA_SUCCESS || read.next >= read.total) {
      return false;
    }
    s.offset = read.next;
    s.bytes = std::min(chunk_bytes, read.total - s.offset);
    read.next += s.bytes;
    s.busy = true;
    if (read.host != nullptr) {
      return true;
    }
    CUdeviceptr source = read.source + s.offset;
    CUstream stream = read.stream;
    lock.unlock();
    // Ordered behind whatever was already queued on the caller's stream.
    CUresult result =
        cuMemcpyDtoHAsync_v2(s.host.host, source, s.bytes, stream);
    if (result == CUDA_SUCCESS) {
      result = cuEventRecord(s.copied, stream);
      if (result != CUDA_SUCCESS) {
        (void)cuStreamSynchronize(stream);
      }
    }
    lock.lock();
    if (result != CUDA_SUCCESS) {
      s.busy = false;
      if (read.result == CUDA_SUCCESS) {
        read.result = result;
      }
      return false;
    }
    return true;
  };
  unsigned int head = 0;
  (void)claim(slots[0]);
  while (slots[head].busy) {
    slot &s = slots[head];
    (void)claim(slots[head ^ 1]);
    const unsigned char *pushed = read.host;
    lock.unlock();
    CUresult result =
        pushed != nullptr ? CUDA_SUCCESS : cuEventSynchronize(s.copied);
    if (result == CUDA_SUCCESS) {
      status =
          write(s.offset,
                pushed != nullptr ? pushed + s.offset
                                  : static_cast<unsigned char *>(s.host.host),
                s.bytes);
    }
    lock.lock();
    s.busy = false;
    if (result != CUDA_SUCCESS && read.result == CUDA_SUCCESS) {
      read.result = result;
    }
    if (status < 0 || result != CUDA_SUCCESS) {
      break;
    }
    head ^= 1;
  }
  // A copy the reader gave up on may still be writing into its staging.
  for (slot &s : slots) {
    if (s.busy && s.copied != nullptr) {
      lock.unlock();
      (void)cuEventSynchronize(s.copied);
      lock.lock();
    }
  }
  ++read.finished;
  lupine_bulk_staging_progress.notify_all();
  lupine_push_bulk_release release;
  bool retired = push_bulk && lupine_retire_push_bulk_locked(copy_id, &release);
  lock.unlock();
  if (retired) {
    lupine_release_push_bulk(release);
  }
  for (slot &s : slots) {
    if (s.copied != nullptr) {
      (void)cuEventDestroy_v2(s.copied);
    }
    if (s.host.host != nullptr) {
      lupine_give_back_dtoh_staging(s.host);
    }
  }
  if (status < 0) {
    return -1;
  }
  return write(0, nullptr, 0);
}

int handle_lupineBulkRead(conn_t *conn) {
  uint64_t copy_id = 0;
  if (rpc_read(conn, &copy_id, sizeof(copy_id)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }
  return lupine_serve_bulk_read(
      conn, copy_id,
      [conn, request_id](uint64_t offset, const void *data, uint64_t bytes) {
        return lupine_write_bulk_read_frame(conn, request_id, offset, data,
                                            bytes);
      });
}

#ifndef _WIN32
void lupine_server_serve_raw_bulk(int fd) {
  struct counted {
    counted() { ++lupine_raw_bulk_connections; }
    ~counted() { --lupine_raw_bulk_connections; }
  } count;
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  lupine_raw_bulk_header header;
  while (lupine_raw_recv(fd, &header, sizeof(header)) == 0) {
    int result = -1;
    if (header.op == LUPINE_RAW_BULK_CHUNK) {
      result = lupine_land_bulk_chunk(
          header.copy_id, header.offset, header.bytes,
          [fd](unsigned char *destination, size_t size) {
            if (destination == nullptr) {
              return lupine_raw_drain(fd, size);
            }
            if (lupine_raw_recv(fd, destination, size) < 0) {
              return -1;
            }
            lupine_evict_for_dma(destination, size);
            return 0;
          });
    } else if (header.op == LUPINE_RAW_BULK_READ) {
      result = lupine_serve_bulk_read(
          nullptr, header.copy_id,
          [fd](uint64_t offset, const void *data, uint64_t bytes) {
            lupine_raw_bulk_frame frame = {offset, bytes};
            struct iovec iov[] = {{&frame, sizeof(frame)},
                                  {const_cast<void *>(data), bytes}};
            if (lupine_raw_send(fd, iov, bytes != 0 ? 2 : 1) < 0) {
              return -1;
            }
            lupine_evict_for_dma(data, bytes);
            return 0;
          });
    }
    if (result < 0) {
      break;
    }
  }
}
#endif

// Hands a large delivery's staged bytes to the client's bulk readers, which
// may already be waiting for them.
static void lupine_publish_push_bulk(lupine_dtoh_push *push, uint64_t copy_id,
                                     const lupine_dtoh_delivery &delivery) {
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_published_push_bulk_number =
      std::max(lupine_published_push_bulk_number, copy_id & ~kPushBulkBit);
  lupine_bulk_read &read = lupine_bulk_reads[copy_id];
  read.ready = true;
  read.host = static_cast<const unsigned char *>(delivery.bytes.host);
  read.total = delivery.client.bytes();
  read.owner = push;
  read.staging = delivery.bytes;
  read.reserved = delivery.reserved;
  lupine_bulk_staging_progress.notify_all();
}

// Once the push lane is gone: waits for readers still sending a published
// delivery, and retires the ones no reader will come for.
static void lupine_retire_push_bulk_all(lupine_dtoh_push *push) {
  std::unique_lock<std::mutex> lock(lupine_bulk_staging_mutex);
  push->stopped = true;
  for (;;) {
    std::vector<uint64_t> owned;
    for (const auto &entry : lupine_bulk_reads) {
      if (entry.second.owner == push) {
        owned.push_back(entry.first);
      }
    }
    if (owned.empty()) {
      return;
    }
    std::vector<lupine_push_bulk_release> releases;
    for (uint64_t copy_id : owned) {
      lupine_push_bulk_release release;
      if (lupine_retire_push_bulk_locked(copy_id, &release)) {
        releases.push_back(release);
      }
    }
    if (releases.empty()) {
      lupine_bulk_staging_progress.wait(lock);
      continue;
    }
    lock.unlock();
    for (const auto &release : releases) {
      lupine_release_push_bulk(release);
    }
    lock.lock();
  }
}

static void lupine_open_push_bulk() {
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_push_bulk_closed = false;
  lupine_published_push_bulk_number = 0;
}

static void lupine_close_push_bulk() {
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_push_bulk_closed = true;
  lupine_bulk_staging_progress.notify_all();
}

static bool lupine_bulk_lost() {
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  return lupine_bulk_connection_lost;
}

static void lupine_bulk_wake() {
  std::lock_guard<std::mutex> lock(lupine_bulk_staging_mutex);
  lupine_bulk_staging_progress.notify_all();
}

int handle_lupineMemcpyDtoHBulk(conn_t *conn) {
  uint64_t copy_id = 0;
  CUdeviceptr source = 0;
  size_t bytes = 0;
  CUstream stream = CU_STREAM_LEGACY;
  uint32_t readers = 0;
  int request_id = -1;
  if (rpc_read(conn, &copy_id, sizeof(copy_id)) < 0 ||
      rpc_read(conn, &source, sizeof(source)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      rpc_read(conn, &readers, sizeof(readers)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUcontext context = nullptr;
  CUresult result = cuCtxGetCurrent(&context);
  {
    std::unique_lock<std::mutex> lock(lupine_bulk_staging_mutex);
    lupine_bulk_read &read = lupine_bulk_reads[copy_id];
    read.ready = true;
    read.context = context;
    read.source = source;
    read.total = bytes;
    read.stream = stream;
    read.result = result;
    lupine_bulk_staging_progress.notify_all();
    lupine_bulk_staging_progress.wait(lock, [&] {
      return read.finished == readers ||
             (lupine_bulk_connection_lost && read.finished == read.arrived);
    });
    result = read.result;
    if (result == CUDA_SUCCESS && read.next < read.total) {
      result = CUDA_ERROR_DEVICE_UNAVAILABLE;
    }
    lupine_bulk_reads.erase(copy_id);
  }
  uint64_t delivered = lupine_dtoh_watermark(conn);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &delivered, sizeof(delivered)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Each chunk carries the deliveries numbered once it was copied: a readback
// waited for its stream, so pushed copies that stream ran land first.
static int lupine_write_dtoh_chunk_response(conn_t *conn, int request_id,
                                            CUresult result, const void *data,
                                            size_t bytes) {
  uint64_t delivered = lupine_dtoh_watermark(conn);
  size_t payload_bytes = result == CUDA_SUCCESS ? bytes : 0;
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &delivered, sizeof(delivered)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 (payload_bytes > 0 &&
                  rpc_write(conn, data, payload_bytes) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Sends [offset, bytes) as LUPINE_RPC_TRANSFER_CHUNK_BYTES chunks staged one at
// a time, each led by its CUresult; a failed chunk ends the response.
template <typename CopyChunk>
static int lupine_write_dtoh_chunks(conn_t *conn, int request_id, size_t bytes,
                                    size_t offset, CopyChunk copy_chunk) {
  // One handler runs on a lane thread at a time, so its staging is reused and
  // its host-staging quota charge is released automatically on thread exit.
  struct thread_local_staging {
    std::unique_ptr<unsigned char[]> buf;
    size_t capacity = 0;
    size_t quota_charged = 0;
    conn_t *owner = nullptr;
    ~thread_local_staging() { release_quota(); }
    void release_quota() {
      if (quota_charged != 0) {
        lupine_quota_release(owner, LUPINE_QUOTA_HOST_STAGING_BYTES,
                             quota_charged);
        quota_charged = 0;
      }
      owner = nullptr;
    }
  };
  static thread_local thread_local_staging staging;
  size_t staging_size =
      std::min(bytes - offset, (size_t)LUPINE_RPC_TRANSFER_CHUNK_BYTES);
  if (staging.owner != conn && staging.quota_charged != 0) {
    staging.release_quota();
  }
  if (staging_size > staging.capacity ||
      (lupine_quota_enabled() && staging_size > staging.quota_charged)) {
    size_t target = std::max(staging.capacity, staging_size);
    size_t delta =
        target > staging.quota_charged ? target - staging.quota_charged : 0;
    auto guard = lupine_acquire_host_staging_guard(conn, delta, true);
    if (!guard) {
      return lupine_write_dtoh_chunk_response(
                 conn, request_id, CUDA_ERROR_OUT_OF_MEMORY, nullptr, 0) < 0
                 ? -1
                 : 0;
    }
    if (target > staging.capacity) {
      staging.buf.reset(new unsigned char[target]);
      staging.capacity = target;
    }
    staging.quota_charged += guard.amount();
    staging.owner = conn;
    guard.commit();
  }
  unsigned char *host = staging.buf.get();

  do {
    size_t chunk = std::min(bytes - offset, staging_size);
    CUresult result = copy_chunk(chunk == 0 ? nullptr : host, offset, chunk);
    if (lupine_write_dtoh_chunk_response(conn, request_id, result, host,
                                         chunk) < 0) {
      return -1;
    }
    if (result != CUDA_SUCCESS) {
      return 0;
    }
    offset += chunk;
  } while (offset < bytes);
  return 0;
}

static constexpr size_t LUPINE_DTOH_PIPELINE_SLOT_BYTES =
    LUPINE_RPC_TRANSFER_CHUNK_BYTES;
static constexpr size_t LUPINE_DTOH_PIPELINE_SLOT_COUNT = 2;
// Setup costs dominate small transfers, so reserve the pipeline for copies
// large enough to amortize page-locking two slots and creating their events.
static constexpr size_t LUPINE_DTOH_PIPELINE_MIN_BYTES =
    8 * LUPINE_DTOH_PIPELINE_SLOT_BYTES;

struct lupine_dtoh_pipeline_slot {
  unsigned char *data = nullptr;
  CUevent completion = nullptr;
  size_t offset = 0;
  size_t bytes = 0;
  bool in_flight = false;
  bool event_recorded = false;
};

struct lupine_dtoh_pipeline {
  conn_t *conn = nullptr;
  void *storage = nullptr;
  size_t quota_charged = 0;
  std::array<lupine_dtoh_pipeline_slot, LUPINE_DTOH_PIPELINE_SLOT_COUNT> slots;
};

static CUresult lupine_cleanup_dtoh_pipeline(lupine_dtoh_pipeline &pipeline,
                                             CUstream stream,
                                             bool synchronize_stream) {
  CUresult completion_result = CUDA_SUCCESS;
  bool completion_confirmed = true;
  for (const auto &slot : pipeline.slots) {
    if (slot.in_flight && !slot.event_recorded) {
      synchronize_stream = true;
    }
  }
  if (synchronize_stream) {
    completion_result = cuStreamSynchronize(stream);
    completion_confirmed = completion_result == CUDA_SUCCESS;
  } else {
    for (const auto &slot : pipeline.slots) {
      if (!slot.in_flight || !slot.event_recorded) {
        continue;
      }
      CUresult result = cuEventSynchronize(slot.completion);
      if (result != CUDA_SUCCESS) {
        completion_result = result;
        CUresult stream_result = cuStreamSynchronize(stream);
        completion_confirmed = stream_result == CUDA_SUCCESS;
        break;
      }
    }
  }
  for (auto &slot : pipeline.slots) {
    if (slot.completion != nullptr) {
      (void)cuEventDestroy(slot.completion);
      slot.completion = nullptr;
    }
  }
  if (pipeline.storage != nullptr && completion_confirmed) {
    (void)cuMemFreeHost(pipeline.storage);
    if (pipeline.quota_charged != 0) {
      lupine_quota_release(pipeline.conn, LUPINE_QUOTA_HOST_STAGING_BYTES,
                           pipeline.quota_charged);
      pipeline.quota_charged = 0;
    }
  }
  // If completion cannot be established, quarantine the pinned allocation
  // until CUDA tears down the context rather than risk a DMA use-after-free.
  pipeline.storage = nullptr;
  return completion_result;
}

// Returns 0 after writing the complete response, -1 on a transport error, and
// 1 when setup failed before consuming fallback_offset and serial should
// resume.
static int lupine_copy_dtoh_pipelined(conn_t *conn, int request_id,
                                      CUdeviceptr source, size_t bytes,
                                      size_t *fallback_offset,
                                      CUstream stream) {
  lupine_dtoh_pipeline pipeline;
  pipeline.conn = conn;
  constexpr size_t kPipelineBytes =
      LUPINE_DTOH_PIPELINE_SLOT_COUNT * LUPINE_DTOH_PIPELINE_SLOT_BYTES;
  auto staging_guard =
      lupine_acquire_host_staging_guard(conn, kPipelineBytes, false);
  if (!staging_guard ||
      cuMemAllocHost(&pipeline.storage, kPipelineBytes) != CUDA_SUCCESS) {
    *fallback_offset = 0;
    return 1;
  }
  pipeline.quota_charged = staging_guard.amount();
  staging_guard.commit();

  auto *storage = static_cast<unsigned char *>(pipeline.storage);
  for (size_t index = 0; index < pipeline.slots.size(); ++index) {
    auto &slot = pipeline.slots[index];
    slot.data = storage + index * LUPINE_DTOH_PIPELINE_SLOT_BYTES;
    if (cuEventCreate(&slot.completion, CU_EVENT_DISABLE_TIMING) !=
        CUDA_SUCCESS) {
      (void)lupine_cleanup_dtoh_pipeline(pipeline, stream, false);
      *fallback_offset = 0;
      return 1;
    }
  }

  bool event_record_failed = false;
  auto submit = [&](lupine_dtoh_pipeline_slot &slot,
                    size_t offset) -> CUresult {
    slot.offset = offset;
    slot.bytes = std::min(LUPINE_DTOH_PIPELINE_SLOT_BYTES, bytes - offset);
    // CUDA may report an error from earlier asynchronous work without proving
    // that this DMA was rejected. Treat every attempted submission as
    // unproven until an event or stream synchronization establishes completion.
    slot.in_flight = true;
    slot.event_recorded = false;
    CUresult result =
        cuMemcpyDtoHAsync_v2(slot.data, source + offset, slot.bytes, stream);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (cuEventRecord(slot.completion, stream) != CUDA_SUCCESS) {
      event_record_failed = true;
    } else {
      slot.event_recorded = true;
    }
    return CUDA_SUCCESS;
  };

  size_t sent_offset = 0;
  size_t submitted_offset = 0;
  bool terminal_error_pending = false;
  size_t terminal_error_offset = 0;
  CUresult terminal_error = CUDA_SUCCESS;
  auto fallback = [&]() -> int {
    CUresult cleanup = lupine_cleanup_dtoh_pipeline(pipeline, stream, true);
    if (cleanup != CUDA_SUCCESS) {
      return lupine_write_dtoh_chunk_response(conn, request_id, cleanup,
                                              nullptr, 0);
    }
    *fallback_offset = sent_offset;
    return 1;
  };

  for (auto &slot : pipeline.slots) {
    if (submitted_offset == bytes) {
      break;
    }
    CUresult result = submit(slot, submitted_offset);
    if (event_record_failed) {
      return fallback();
    }
    if (result != CUDA_SUCCESS) {
      terminal_error_pending = true;
      terminal_error_offset = submitted_offset;
      terminal_error = result;
      break;
    }
    submitted_offset += slot.bytes;
  }

  while (sent_offset < bytes) {
    if (terminal_error_pending && terminal_error_offset == sent_offset) {
      int write_result = lupine_write_dtoh_chunk_response(
          conn, request_id, terminal_error, nullptr, 0);
      (void)lupine_cleanup_dtoh_pipeline(pipeline, stream, false);
      return write_result;
    }

    size_t index = (sent_offset / LUPINE_DTOH_PIPELINE_SLOT_BYTES) %
                   LUPINE_DTOH_PIPELINE_SLOT_COUNT;
    auto &slot = pipeline.slots[index];
    if (!slot.in_flight || !slot.event_recorded || slot.offset != sent_offset) {
      return fallback();
    }

    CUresult result = cuEventSynchronize(slot.completion);
    if (result != CUDA_SUCCESS) {
      int write_result = lupine_write_dtoh_chunk_response(conn, request_id,
                                                          result, nullptr, 0);
      (void)lupine_cleanup_dtoh_pipeline(pipeline, stream, true);
      return write_result;
    }
    if (lupine_write_dtoh_chunk_response(conn, request_id, CUDA_SUCCESS,
                                         slot.data, slot.bytes) < 0) {
      (void)lupine_cleanup_dtoh_pipeline(pipeline, stream, false);
      return -1;
    }

    sent_offset += slot.bytes;
    slot.in_flight = false;
    slot.event_recorded = false;
    if (submitted_offset < bytes && !terminal_error_pending) {
      result = submit(slot, submitted_offset);
      if (event_record_failed) {
        return fallback();
      }
      if (result != CUDA_SUCCESS) {
        terminal_error_pending = true;
        terminal_error_offset = submitted_offset;
        terminal_error = result;
      } else {
        submitted_offset += slot.bytes;
      }
    }
  }

  (void)lupine_cleanup_dtoh_pipeline(pipeline, stream, false);
  return 0;
}

static std::shared_ptr<lupine_fetch_stream>
lupine_prepare_fetch_stream(conn_t *conn, CUresult *out_result) {
  lupine_staging_state *state = nullptr;
  CUcontext context = nullptr;
  CUdevice device = 0;
  CUresult result =
      lupine_current_htod_context(conn, &state, &context, &device);
  if (result != CUDA_SUCCESS) {
    *out_result = result;
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->teardown_contexts.count(context) != 0 ||
        state->teardown_devices.count(device) != 0) {
      *out_result = CUDA_ERROR_INVALID_CONTEXT;
      return nullptr;
    }
    lupine_note_inferred_primary_context(*state, context, device);
    auto existing = state->fetch_streams.find(context);
    if (existing != state->fetch_streams.end()) {
      *out_result = CUDA_SUCCESS;
      return existing->second;
    }
  }

  CUstream raw_stream = nullptr;
  result = cuStreamCreate(&raw_stream, CU_STREAM_NON_BLOCKING);
  if (result != CUDA_SUCCESS) {
    *out_result = result;
    return nullptr;
  }
  std::shared_ptr<lupine_fetch_stream> created(
      new lupine_fetch_stream{context, raw_stream});

  std::lock_guard<std::mutex> lock(state->mutex);
  if (state->teardown_contexts.count(context) != 0 ||
      state->teardown_devices.count(device) != 0) {
    *out_result = CUDA_ERROR_INVALID_CONTEXT;
    return nullptr;
  }
  auto &slot = state->fetch_streams[context];
  if (slot == nullptr) {
    slot = created;
  }
  *out_result = CUDA_SUCCESS;
  return slot;
}

int handle_cuMemcpyDtoH_v2(conn_t *conn) {
  CUdeviceptr source = 0;
  size_t bytes = 0;
  // The stream the caller's copy was queued on. A synchronous cuMemcpyDtoH
  // sends the legacy stream; an async copy into pageable memory sends its own,
  // so the chunks stay ordered behind that stream's prior work.
  CUstream stream = CU_STREAM_LEGACY;
  int request_id = -1;
  if (rpc_read(conn, &source, sizeof(source)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  uintptr_t stream_bits = reinterpret_cast<uintptr_t>(stream);
  bool fetch_sentinel = stream_bits == LUPINE_STREAM_FETCH_READY_BITS ||
                        stream_bits == LUPINE_STREAM_FETCH_SYNC_ALL_BITS;
  struct relaxed_capture_guard {
    bool active = false;
    CUstreamCaptureMode previous = CU_STREAM_CAPTURE_MODE_RELAXED;
    explicit relaxed_capture_guard(bool enable) : active(enable) {
      if (active) {
        (void)cuThreadExchangeStreamCaptureMode(&previous);
      }
    }
    ~relaxed_capture_guard() {
      if (active) {
        (void)cuThreadExchangeStreamCaptureMode(&previous);
      }
    }
  } capture_guard(fetch_sentinel);

  std::shared_ptr<lupine_fetch_stream> fetch_stream;
  if (fetch_sentinel) {
    if (stream_bits == LUPINE_STREAM_FETCH_SYNC_ALL_BITS) {
      CUresult sync_result = cuCtxSynchronize();
      if (sync_result != CUDA_SUCCESS) {
        return lupine_write_dtoh_chunk_response(conn, request_id, sync_result,
                                                nullptr, 0);
      }
    }
    CUresult stream_result = CUDA_SUCCESS;
    fetch_stream = lupine_prepare_fetch_stream(conn, &stream_result);
    if (fetch_stream == nullptr) {
      return lupine_write_dtoh_chunk_response(conn, request_id, stream_result,
                                              nullptr, 0);
    }
    stream = fetch_stream->stream;
  }

  size_t fallback_offset = 0;
  if (bytes >= LUPINE_DTOH_PIPELINE_MIN_BYTES) {
    int result = lupine_copy_dtoh_pipelined(conn, request_id, source, bytes,
                                            &fallback_offset, stream);
    if (result <= 0) {
      return result;
    }
  }
  return lupine_write_dtoh_chunks(
      conn, request_id, bytes, fallback_offset,
      [&](void *destination, size_t chunk_offset, size_t chunk) {
        // host is pageable, so this returns only once the chunk has landed,
        // ordered behind whatever was already queued on the caller's stream.
        return cuMemcpyDtoHAsync_v2(destination, source + chunk_offset, chunk,
                                    stream);
      });
}

using lupine_native_memcpy3d = CUresult (*)(const CUDA_MEMCPY3D &copy,
                                            CUstream stream);
static int lupine_push_pitched_dtoh(conn_t *conn,
                                    lupine_native_memcpy3d native);

// Every 2D and 3D copy arrives promoted to the 3D descriptor. Host-to-host
// requests read completed pinned backing; other host sides are staged densely.
static int lupine_handle_memcpy3d(conn_t *conn, bool async, bool peer,
                                  lupine_native_memcpy3d native) {
  uint8_t direction = LUPINE_COPY_DIRECTION_DTOD;
  if (rpc_read(conn, &direction, sizeof(direction)) < 0) {
    return -1;
  }
  if (direction == LUPINE_COPY_DIRECTION_DTOH && async && !peer) {
    return lupine_push_pitched_dtoh(conn, native);
  }
  bool is_server_authoritative = false;
  CUDA_MEMCPY3D copy = {};
  CUstream stream = CU_STREAM_LEGACY;
  lupine_inline_buf<unsigned char, 64 * 1024> host_buf;
  unsigned char *host_data = nullptr;
  size_t host_size = 0;
  if ((direction == LUPINE_COPY_DIRECTION_HTOD && !peer &&
       rpc_read(conn, &is_server_authoritative,
                sizeof(is_server_authoritative)) < 0) ||
      rpc_read(conn, &copy, sizeof(copy)) < 0) {
    return -1;
  }
  if (direction == LUPINE_COPY_DIRECTION_HTOD && peer) {
    host_size = lupine_pack_host_source(copy);
    host_data = host_buf.alloc(host_size);
    if (host_size != 0 && rpc_read(conn, host_data, host_size) < 0) {
      return -1;
    }
    copy.srcHost = host_data;
  }
  if (direction == LUPINE_COPY_DIRECTION_DTOH) {
    host_size = lupine_pack_host_destination(copy);
    copy.dstHost = host_data = host_buf.alloc(host_size);
  }
  int request_id = -1;
  if ((async && rpc_read(conn, &stream, sizeof(stream)) < 0) ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  // Read completed CPU backing without entering CUDA, which may be locked by
  // cuMemFree while it waits for the host callback requesting these bytes.
  if (direction == LUPINE_COPY_DIRECTION_HTOH) {
    const auto *source = static_cast<const char *>(copy.srcHost) +
                         copy.srcZ * copy.srcHeight * copy.srcPitch +
                         copy.srcY * copy.srcPitch + copy.srcXInBytes;
    CUresult result = CUDA_SUCCESS;
    return rpc_write_start_response(conn, request_id) < 0 ||
                   rpc_write(conn, &result, sizeof(result)) < 0 ||
                   rpc_write_pitched(conn, source, copy.WidthInBytes,
                                     copy.Height, copy.srcPitch, copy.Depth,
                                     copy.srcHeight * copy.srcPitch) < 0 ||
                   rpc_write_end(conn) < 0
               ? -1
               : 0;
  }

  CUresult result =
      direction == LUPINE_COPY_DIRECTION_HTOD && !peer &&
              !is_server_authoritative
          ? lupine_copy_client_host_to_device(conn, stream, !async,
                                              lupine_make_3d_htod_copy(copy))
          : native(copy, stream);
  // A readback waited for its stream: pushed copies that stream ran land
  // first.
  uint64_t delivered = lupine_dtoh_watermark(conn);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 (direction == LUPINE_COPY_DIRECTION_DTOH &&
                  rpc_write(conn, &delivered, sizeof(delivered)) < 0) ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 (direction == LUPINE_COPY_DIRECTION_DTOH &&
                  result == CUDA_SUCCESS &&
                  rpc_write(conn, host_data, host_size) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

template <CUresult (*Fn)(const CUDA_MEMCPY2D *)>
static CUresult lupine_call_memcpy2d(const CUDA_MEMCPY3D &copy, CUstream) {
  CUDA_MEMCPY2D flat = lupine_memcpy2d_of(copy);
  return Fn(&flat);
}

int handle_cuMemcpy2D_v2(conn_t *conn) {
  return lupine_handle_memcpy3d(conn, false, false,
                                lupine_call_memcpy2d<cuMemcpy2D_v2>);
}

int handle_cuMemcpy2DUnaligned_v2(conn_t *conn) {
  return lupine_handle_memcpy3d(conn, false, false,
                                lupine_call_memcpy2d<cuMemcpy2DUnaligned_v2>);
}

int handle_cuMemcpy2DAsync_v2(conn_t *conn) {
  return lupine_handle_memcpy3d(conn, true, false,
                                [](const CUDA_MEMCPY3D &c, CUstream s) {
                                  CUDA_MEMCPY2D flat = lupine_memcpy2d_of(c);
                                  return cuMemcpy2DAsync_v2(&flat, s);
                                });
}

int handle_cuMemcpy3D_v2(conn_t *conn) {
  return lupine_handle_memcpy3d(
      conn, false, false,
      [](const CUDA_MEMCPY3D &c, CUstream) { return cuMemcpy3D_v2(&c); });
}

int handle_cuMemcpy3DAsync_v2(conn_t *conn) {
  return lupine_handle_memcpy3d(conn, true, false,
                                [](const CUDA_MEMCPY3D &c, CUstream s) {
                                  return cuMemcpy3DAsync_v2(&c, s);
                                });
}

int handle_cuMemcpy3DPeer(conn_t *conn) {
  return lupine_handle_memcpy3d(conn, false, true,
                                [](const CUDA_MEMCPY3D &c, CUstream) {
                                  auto p = lupine_memcpy3d_peer_of(c);
                                  return cuMemcpy3DPeer(&p);
                                });
}

int handle_cuMemcpy3DPeerAsync(conn_t *conn) {
  return lupine_handle_memcpy3d(conn, true, true,
                                [](const CUDA_MEMCPY3D &c, CUstream s) {
                                  auto p = lupine_memcpy3d_peer_of(c);
                                  return cuMemcpy3DPeerAsync(&p, s);
                                });
}

int handle_cuMemcpyHtoDAsync_v2(conn_t *conn) {
  return lupine_serve_memcpy_htod(conn, true);
}

static int lupine_serve_memcpy_htoa(conn_t *conn, bool async) {
  CUarray dstArray = nullptr;
  size_t dstOffset = 0;
  const void *srcHost = nullptr;
  bool is_server_authoritative = false;
  uint64_t pushed_bytes = 0;
  size_t byteCount = 0;
  CUstream stream = CU_STREAM_LEGACY;
  CUresult result = CUDA_SUCCESS;

  if (rpc_read(conn, &is_server_authoritative,
               sizeof(is_server_authoritative)) < 0 ||
      rpc_read(conn, &dstArray, sizeof(dstArray)) < 0 ||
      rpc_read(conn, &dstOffset, sizeof(dstOffset)) < 0 ||
      rpc_read(conn, &byteCount, sizeof(byteCount)) < 0 ||
      (async && rpc_read(conn, &stream, sizeof(stream)) < 0) ||
      rpc_read(conn, &srcHost, sizeof(srcHost)) < 0 ||
      rpc_read(conn, &pushed_bytes, sizeof(pushed_bytes)) < 0) {
    return -1;
  }
  if (pushed_bytes != 0) {
    result = lupine_copy_pushed_host_to_device(
        conn, stream, !async,
        lupine_make_htoa_copy(dstArray, dstOffset, srcHost, byteCount));
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  if (byteCount == 0 || dstArray == nullptr || is_server_authoritative) {
    result = async ? cuMemcpyHtoAAsync_v2(dstArray, dstOffset, srcHost,
                                          byteCount, stream)
                   : cuMemcpyHtoA_v2(dstArray, dstOffset, srcHost, byteCount);
  } else if (pushed_bytes == 0) {
    result = lupine_copy_client_host_to_device(
        conn, stream, !async,
        lupine_make_htoa_copy(dstArray, dstOffset, srcHost, byteCount));
  }
  return lupine_write_lifecycle_response(conn, request_id, result);
}

int handle_cuMemcpyHtoA_v2(conn_t *conn) {
  return lupine_serve_memcpy_htoa(conn, false);
}

int handle_cuMemcpyHtoAAsync_v2(conn_t *conn) {
  return lupine_serve_memcpy_htoa(conn, true);
}

static int lupine_serve_memcpy_atoh(conn_t *conn, bool async) {
  CUarray srcArray = nullptr;
  size_t srcOffset = 0;
  size_t byteCount = 0;
  CUstream stream = nullptr;
  if (rpc_read(conn, &srcArray, sizeof(srcArray)) < 0 ||
      rpc_read(conn, &srcOffset, sizeof(srcOffset)) < 0 ||
      rpc_read(conn, &byteCount, sizeof(byteCount)) < 0 ||
      (async && rpc_read(conn, &stream, sizeof(stream)) < 0)) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }
  return lupine_write_dtoh_chunks(
      conn, request_id, byteCount, 0,
      [&](void *destination, size_t offset, size_t chunk) {
        if (!async) {
          return cuMemcpyAtoH_v2(destination, srcArray, srcOffset + offset,
                                 chunk);
        }
        CUresult result = cuMemcpyAtoHAsync_v2(
            destination, srcArray, srcOffset + offset, chunk, stream);
        return result == CUDA_SUCCESS ? cuStreamSynchronize(stream) : result;
      });
}

int handle_cuMemcpyAtoH_v2(conn_t *conn) {
  return lupine_serve_memcpy_atoh(conn, false);
}

int handle_cuMemcpyAtoHAsync_v2(conn_t *conn) {
  return lupine_serve_memcpy_atoh(conn, true);
}

int handle_cuMemcpyDtoHAsync_v2(conn_t *conn) {
  void *dstHost = nullptr;
  void *server_host = nullptr;
  uint8_t refresh = 0;
  CUdeviceptr srcDevice = 0;
  size_t byteCount = 0;
  CUstream stream = nullptr;

  if (rpc_read(conn, &dstHost, sizeof(dstHost)) < 0 ||
      rpc_read(conn, &server_host, sizeof(server_host)) < 0 ||
      rpc_read(conn, &refresh, sizeof(refresh)) < 0 ||
      rpc_read(conn, &srcDevice, sizeof(srcDevice)) < 0 ||
      rpc_read(conn, &byteCount, sizeof(byteCount)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  // Unanswered: a failure reaches the client from its next synchronize.
  // Memory the client refreshes on access sets `refresh`, writing only the
  // server's copy and telling the client to mark `dstHost` stale; other
  // page-locked memory pushes to its writable alias, updating `server_host` on
  // the stream when device code can read it.
  // Memory shared with the client sets 2 and needs nothing delivered.
  if (refresh == 2 && server_host != nullptr) {
    lupine_keep_async_error(
        conn, cuMemcpyDtoHAsync_v2(server_host, srcDevice, byteCount, stream));
    return 0;
  }
  // A large copy leaves in pieces, so pooled staging carries it and the push
  // of one piece overlaps the copy of the next.
  size_t piece = refresh != 0 ? byteCount : kLupineDtohPieceBytes;
  CUresult result = CUDA_SUCCESS;
  for (size_t offset = 0; offset < byteCount && result == CUDA_SUCCESS;
       offset += piece) {
    size_t bytes = std::min(piece, byteCount - offset);
    CUdeviceptr source = srcDevice + offset;
    result = lupine_push_dtoh_with(
        conn, stream, {static_cast<unsigned char *>(dstHost) + offset, bytes},
        [&](void *dst, CUstream s) {
          return refresh != 0
                     ? cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(dst), source,
                                     bytes, s)
                     : cuMemcpyDtoHAsync_v2(dst, source, bytes, s);
        },
        server_host != nullptr
            ? static_cast<unsigned char *>(server_host) + offset
            : nullptr,
        refresh != 0);
  }
  lupine_keep_async_error(conn, result);
  return 0;
}

// A pitched device-to-host copy packs its rows directly into dense pinned host
// staging and leaves as a pushed linear copy; the client scatters the rows
// back to its own pitch.
static int lupine_push_pitched_dtoh(conn_t *conn,
                                    lupine_native_memcpy3d native) {
  CUDA_MEMCPY3D copy = {};
  CUstream stream = nullptr;
  if (rpc_read(conn, &copy, sizeof(copy)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  lupine_host_rows client = lupine_host_destination_rows(copy);
  lupine_pack_host_destination(copy);
  copy.dstMemoryType = CU_MEMORYTYPE_HOST;
  copy.dstHost = nullptr;
  if (client.bytes() == 0) {
    return 0;
  }
  CUresult result = lupine_push_dtoh_with(
      conn, stream, client,
      [&](void *dst, CUstream s) {
        copy.dstHost = dst;
        return native(copy, s);
      },
      nullptr, false);
  lupine_keep_async_error(conn, result);
  return 0;
}

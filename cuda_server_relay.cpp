// Copies between GPUs behind two servers on one host. The servers map one ring
// of page-locked memory: the source GPU fills its slots while the
// destination GPU empties them, each waiting on counters the other writes. The
// client names the ring and each copy to both, and tells one if the other dies.

#include "cuda_compat.h"
#include "cuda_server.h"
#include "cuda_server_memcpy.h"
#include "ipc.h"
#include "relay.h"
#include "rpc.h"
#include "shared_host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

constexpr uint32_t kSlots = 4;
constexpr size_t kSlotBytes = size_t{4} << 20;
// More pieces overlap the two GPUs more, but each costs them a wait.
constexpr size_t kPieces = 8;
constexpr size_t kMinPiece = size_t{256} << 10;
constexpr size_t kRingBytes = kSlots * kSlotBytes;
constexpr size_t kBytes = kRingBytes + 4096;

// Pieces are numbered across copies. Each counter holds the number of pieces
// the destination has opened, the source has written, or the destination read.
enum counter : size_t { opened, landed, drained, probe };

// Set by the source or the destination when it fails a copy, for the other to
// report too, and by either when it stops using the ring.
enum flag : size_t { source_failed = 4, destination_failed, abandoned };

size_t word_offset(size_t which) { return kRingBytes + which * 64; }

struct relay {
  conn_t *conn = nullptr;
  CUcontext context = nullptr;
  unsigned char *base = nullptr;
  CUdeviceptr device = 0;
  bool registered = false;
  CUstream stream = nullptr;
  CUevent tail = nullptr;
  bool source = false;
  std::atomic<uint32_t> pieces{0};
  std::atomic<bool> copying{false};
  std::atomic<bool> lost{false};
  std::thread releaser;

  uint32_t *value(size_t which) const {
    return reinterpret_cast<uint32_t *>(base + word_offset(which));
  }

  CUresult write(CUstream on, counter which, uint32_t count) const {
    return cuStreamWriteValue32(on, device + word_offset(which), count, 0);
  }

  bool reached(counter which, uint32_t count) const {
    return static_cast<int32_t>(
               __atomic_load_n(value(which), __ATOMIC_ACQUIRE) - count) >= 0;
  }

  // Counters only rise, so what has been reached need not cost the GPU a wait.
  CUresult wait(CUstream on, counter which, uint32_t count) const {
    return reached(which, count)
               ? CUDA_SUCCESS
               : cuStreamWaitValue32(on, device + word_offset(which), count,
                                     CU_STREAM_WAIT_VALUE_GEQ);
  }

  void raise(flag which) const {
    __atomic_store_n(value(which), 1, __ATOMIC_RELEASE);
  }

  // Before the peer's GPU gets past what failed, so that whoever waits for the
  // copy there finds it.
  void fail(CUresult result) const {
    lupine_keep_async_error(conn, result);
    raise(source ? source_failed : destination_failed);
  }

  bool peer_failed() const {
    uint32_t *word = value(source ? destination_failed : source_failed);
    return __atomic_load_n(word, __ATOMIC_ACQUIRE) != 0 &&
           __atomic_exchange_n(word, 0, __ATOMIC_ACQ_REL) != 0;
  }

  // Ends the ring's use, with the relays locked. Either GPU may be waiting for
  // one that will not come, so fails what is queued and lets go.
  void abandon() {
    if (!lost.exchange(true)) {
      raise(abandoned);
      releaser = std::thread(&relay::release, this);
    }
  }

  void release() {
    (void)cuCtxPushCurrent(context);
    // Repeated until this GPU is through, since the peer's queued writes can
    // still lower a counter.
    while (copying || cuEventQuery(tail) == CUDA_ERROR_NOT_READY) {
      let_go();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    let_go();
    CUcontext popped = nullptr;
    (void)cuCtxPopCurrent(&popped);
  }

  void let_go() {
    uint32_t end = pieces;
    auto behind = [&](counter which) { return !reached(which, end); };
    if (behind(landed) || behind(drained)) {
      fail(CUDA_ERROR_DEVICE_UNAVAILABLE);
    }
    for (counter which : {opened, landed, drained}) {
      __atomic_store_n(value(which), end + (1u << 29), __ATOMIC_RELEASE);
    }
  }

  // Maps the ring for this server's GPU, with the context current.
  CUresult map(int fd) {
    void *mapped = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, fd, 0);
    if (mapped == MAP_FAILED) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    base = static_cast<unsigned char *>(mapped);
    CUresult result = cuMemHostRegister(base, kBytes,
                                        CU_MEMHOSTREGISTER_PORTABLE |
                                            CU_MEMHOSTREGISTER_DEVICEMAP);
    registered = result == CUDA_SUCCESS;
    if (registered) {
      result = cuMemHostGetDevicePointer(&device, base, 0);
    }
    if (result == CUDA_SUCCESS) {
      result = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
    }
    if (result == CUDA_SUCCESS) {
      result = cuEventCreate(&tail,
                             CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC);
    }
    // Stream memory operations need a driver option before CUDA 12.
    return result == CUDA_SUCCESS ? write(stream, probe, 0) : result;
  }

  // Queues this server's half of a copy. Both halves cut it the same way. The
  // source leads when the caller's stream is its own.
  CUresult copy(bool leads, CUdeviceptr pointer, size_t bytes, CUstream on) {
    copying = true;
    CUresult result =
        lost || __atomic_load_n(value(abandoned), __ATOMIC_ACQUIRE) != 0
            ? CUDA_ERROR_DEVICE_UNAVAILABLE
            : queue(leads, pointer, bytes, on);
    copying = false;
    return result;
  }

  CUresult queue(bool leads, CUdeviceptr pointer, size_t bytes, CUstream on) {
    if (on == nullptr) {
      on = stream;
    }
    const size_t piece = std::clamp((bytes / kPieces + 65535) & ~size_t{65535},
                                    kMinPiece, kSlotBytes);
    const uint32_t first = pieces;
    const uint32_t end =
        first + static_cast<uint32_t>((bytes + piece - 1) / piece);
    pieces = end;
    // The copy before may have run on a stream since destroyed. Unless the
    // source leads, it is not read before the destination's stream gets here.
    CUresult result = cuStreamWaitEvent(on, tail, 0);
    if (result == CUDA_SUCCESS && !leads) {
      result = source ? wait(on, opened, end) : write(on, opened, end);
    }
    CUresult copied = CUDA_SUCCESS;
    for (uint32_t i = first; i != end && result == CUDA_SUCCESS; ++i) {
      const size_t offset = (i - first) * piece;
      const size_t count = std::min(piece, bytes - offset);
      unsigned char *slot = base + (i % kSlots) * kSlotBytes;
      if (!source) {
        result = wait(on, landed, i + 1);
      } else if (i - first >= kSlots) {
        result = wait(on, drained, i + 1 - kSlots);
      }
      if (result == CUDA_SUCCESS && copied == CUDA_SUCCESS) {
        copied = source ? cuMemcpyDtoHAsync(slot, pointer + offset, count, on)
                        : cuMemcpyHtoDAsync(pointer + offset, slot, count, on);
        if (copied != CUDA_SUCCESS) {
          // The rest is only counted, which leaves the ring good to use.
          fail(copied);
        }
      }
      if (result == CUDA_SUCCESS) {
        result = write(on, source ? landed : drained, i + 1);
      }
    }
    // Finished on the caller's stream means finished on both servers.
    if (result == CUDA_SUCCESS && source) {
      result = wait(on, drained, end);
    }
    CUresult recorded = cuEventRecord(tail, on);
    return result == CUDA_SUCCESS ? recorded : result;
  }

  // With the context current.
  ~relay() {
    if (tail != nullptr) {
      (void)cuEventDestroy(tail);
    }
    if (stream != nullptr) {
      (void)cuStreamDestroy(stream);
    }
    if (base != nullptr) {
      if (registered) {
        (void)cuMemHostUnregister(base);
      }
      (void)munmap(base, kBytes);
    }
  }
};

// Where the destination receives the source's memory: a name only servers in
// one network namespace see, or a socket in the directory they share.
struct meeting {
  sockaddr_un address = {};
  socklen_t length = 0;
  int fd = -1;

  explicit meeting(const char *name) {
    const char *directory = getenv("LUPINE_RELAY_DIR");
    bool shared = directory != nullptr && directory[0] != '\0';
    std::string path = (shared ? std::string(directory) + "/" : std::string()) +
                       "lupine-relay-" + name;
    // An abstract name starts with a zero byte.
    size_t skip = shared ? 0 : 1;
    if (skip + path.size() < sizeof(address.sun_path)) {
      address.sun_family = AF_UNIX;
      path.copy(address.sun_path + skip, path.size());
      length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + skip +
                                      path.size() + shared);
      fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    }
  }

  ~meeting() {
    if (fd >= 0) {
      close(fd);
    }
  }

  void forget() const {
    if (address.sun_path[0] != '\0') {
      (void)unlink(address.sun_path);
    }
  }

  bool listen() const {
    return fd >= 0 &&
           bind(fd, reinterpret_cast<const sockaddr *>(&address), length) ==
               0 &&
           ::listen(fd, 8) == 0;
  }

  bool offer(int memory) const {
    return fd >= 0 &&
           connect(fd, reinterpret_cast<const sockaddr *>(&address), length) ==
               0 &&
           lupine_ipc_send_fd(fd, memory) == 0;
  }

  // The memory a server of this user sent, or -1. Others can see the name.
  int take() const {
    int memory = -1;
    int peer;
    while (memory < 0 && (peer = accept4(fd, nullptr, nullptr,
                                         SOCK_CLOEXEC | SOCK_NONBLOCK)) >= 0) {
      ucred sender = {};
      socklen_t size = sizeof(sender);
      if (getsockopt(peer, SOL_SOCKET, SO_PEERCRED, &sender, &size) == 0 &&
          sender.uid == geteuid()) {
        memory = lupine_ipc_recv_fd(peer);
      }
      close(peer);
    }
    return memory;
  }
};

struct relays {
  // Never held while a driver call can wait for a GPU.
  std::mutex mutex;
  std::unordered_map<uint64_t, std::unique_ptr<relay>> open;
  std::unordered_map<std::string, std::unique_ptr<meeting>> meetings;
  uint64_t last = 0;
  std::atomic<size_t> count{0};

  relay *find(uint64_t handle) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = open.find(handle);
    return it != open.end() ? it->second.get() : nullptr;
  }

  void abandon(uint64_t handle) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = open.find(handle);
    if (it != open.end()) {
      it->second->abandon();
    }
  }

  bool listen(const std::string &name) {
    auto meet = std::make_unique<meeting>(name.c_str());
    if (!meet->listen()) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex);
    meetings[name] = std::move(meet);
    return true;
  }

  // The memory the source has sent, or -1.
  int take(const std::string &name) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = meetings.find(name);
    if (it == meetings.end()) {
      return -1;
    }
    int memory = it->second->take();
    it->second->forget();
    meetings.erase(it);
    return memory;
  }
};

relays &all_relays() {
  return lupine_leaked<relays>([] {});
}

template <typename Run> CUresult with_context(CUcontext context, Run run) {
  CUresult result = cuCtxPushCurrent(context);
  if (result == CUDA_SUCCESS) {
    result = run();
    CUcontext popped = nullptr;
    (void)cuCtxPopCurrent(&popped);
  }
  return result;
}

int answer(conn_t *conn, int request_id, const void *data, size_t bytes) {
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, data, bytes) < 0 || rpc_write_end(conn) < 0
             ? -1
             : 0;
}

} // namespace

void lupine_check_relays(conn_t *conn) {
  relays &all = all_relays();
  if (all.count == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(all.mutex);
  for (auto &[handle, ring] : all.open) {
    if (ring->peer_failed()) {
      lupine_keep_async_error(conn, CUDA_ERROR_UNKNOWN);
    }
  }
}

void lupine_abandon_relays() {
  relays &all = all_relays();
  std::lock_guard<std::mutex> lock(all.mutex);
  for (auto &[handle, ring] : all.open) {
    ring->abandon();
  }
  for (auto &[name, meet] : all.meetings) {
    meet->forget();
  }
}

int handle_lupineRelayOpen(conn_t *conn) {
  lupine_relay_open_request request = {};
  int request_id = -1;
  if (rpc_read(conn, &request, sizeof(request)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  // The client names a socket here, so nothing but digits will do.
  request.name[LUPINE_RELAY_NAME_BYTES] = '\0';
  relays &all = all_relays();
  lupine_relay_open_response response = {};
  response.result = CUDA_ERROR_NOT_SUPPORTED;
  int memory = -1;
  if (strspn(request.name, "0123456789abcdef") != LUPINE_RELAY_NAME_BYTES) {
    response.result = CUDA_ERROR_INVALID_VALUE;
  } else if (request.step == LUPINE_RELAY_LISTEN) {
    response.result =
        all.listen(request.name) ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
  } else if (request.step == LUPINE_RELAY_JOIN) {
    memory = all.take(request.name);
  } else {
    memory = lupine_shared_host_create(kBytes);
    if (memory >= 0 && !meeting(request.name).offer(memory)) {
      close(memory);
      memory = -1;
    }
  }
  if (memory >= 0) {
    auto context = static_cast<CUcontext>(request.context);
    response.result = with_context(context, [&] {
      auto ring = std::make_unique<relay>();
      ring->conn = conn;
      ring->context = context;
      ring->source = request.step == LUPINE_RELAY_OFFER;
      CUresult result = ring->map(memory);
      if (result == CUDA_SUCCESS) {
        std::lock_guard<std::mutex> lock(all.mutex);
        response.handle = ++all.last;
        all.open.emplace(response.handle, std::move(ring));
        ++all.count;
      }
      return result;
    });
    close(memory);
  }
  return answer(conn, request_id, &response, sizeof(response));
}

int handle_lupineRelayCopy(conn_t *conn) {
  lupine_relay_copy_request request = {};
  if (rpc_read(conn, &request, sizeof(request)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  relay *ring = all_relays().find(request.handle);
  if (ring == nullptr) {
    lupine_keep_async_error(conn, CUDA_ERROR_INVALID_HANDLE);
    return 0;
  }
  CUresult result = with_context(ring->context, [&] {
    return ring->copy(request.source_leads != 0, request.pointer, request.bytes,
                      static_cast<CUstream>(request.stream));
  });
  if (result != CUDA_SUCCESS) {
    // The other half is waiting for this one.
    ring->fail(result);
    all_relays().abandon(request.handle);
  }
  return 0;
}

template <typename Run> int answer_for_handle(conn_t *conn, Run run) {
  uint64_t handle = 0;
  int request_id = -1;
  if (rpc_read(conn, &handle, sizeof(handle)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  run(handle);
  CUresult result = CUDA_SUCCESS;
  return answer(conn, request_id, &result, sizeof(result));
}

// Ordered behind nothing, since what is sent before may be stuck on the peer.
int handle_lupineRelayAbandon(conn_t *conn) {
  return answer_for_handle(
      conn, [](uint64_t handle) { all_relays().abandon(handle); });
}

int handle_lupineRelayClose(conn_t *conn) {
  return answer_for_handle(conn, [&](uint64_t handle) {
    relays &all = all_relays();
    relay *ring = all.find(handle);
    if (ring == nullptr) {
      return;
    }
    (void)with_context(ring->context, [&] {
      // Findable meanwhile, so that it can still be abandoned.
      (void)cuEventSynchronize(ring->tail);
      lupine_check_relays(conn);
      std::unique_lock<std::mutex> lock(all.mutex);
      auto closing = all.open.extract(handle);
      --all.count;
      lock.unlock();
      if (ring->releaser.joinable()) {
        ring->releaser.join();
      }
      return CUDA_SUCCESS;
    });
  });
}

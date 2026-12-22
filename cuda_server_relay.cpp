// Copies between GPUs behind two servers on one host. The servers share a ring
// of page-locked memory: the source GPU fills its slots while the destination
// GPU empties them, each waiting on counters the other writes. The client only
// introduces the servers and names each copy to both of them.

#include "cuda_compat.h"
#include "cuda_server.h"
#include "cuda_server_memcpy.h"
#include "rpc.h"
#include "shared_host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

#include <cerrno>
#include <sys/mman.h>
#include <sys/socket.h>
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

// What servers tell each other over the lifeline.
constexpr char kJoined = 'j', kFailed = 'f', kTold = 't';

size_t counter_offset(counter which) { return kRingBytes + which * 64; }

struct relay {
  conn_t *conn = nullptr;
  CUcontext context = nullptr;
  unsigned char *base = nullptr;
  CUdeviceptr device = 0;
  bool registered = false;
  CUstream stream = nullptr;
  CUevent tail = nullptr;
  int lifeline = -1;
  std::thread watcher;
  std::atomic<uint32_t> pieces{0};
  std::atomic<bool> is_source{false};
  std::atomic<bool> lost{false};
  std::atomic<bool> told{false};
  std::atomic<bool> closing{false};

  uintptr_t address() const { return reinterpret_cast<uintptr_t>(base); }

  uint32_t *value(counter which) const {
    return reinterpret_cast<uint32_t *>(base + counter_offset(which));
  }

  void withdraw() const {
    lupine_shared_host_forget(address());
    lupine_shared_host_forget(address() + 1);
  }

  CUresult write(CUstream on, counter which, uint32_t count) const {
    return cuStreamWriteValue32(on, device + counter_offset(which), count, 0);
  }

  bool reached(counter which, uint32_t count) const {
    return static_cast<int32_t>(
               __atomic_load_n(value(which), __ATOMIC_ACQUIRE) - count) >= 0;
  }

  // Counters only rise, so what has been reached need not cost the GPU a wait.
  CUresult wait(CUstream on, counter which, uint32_t count) const {
    return reached(which, count)
               ? CUDA_SUCCESS
               : cuStreamWaitValue32(on, device + counter_offset(which), count,
                                     CU_STREAM_WAIT_VALUE_GEQ);
  }

  bool say(char message) const {
    return send(lifeline, &message, 1, MSG_NOSIGNAL) == 1;
  }

  // Returns once the peer will report the failure too, which has to be before
  // its GPU gets past the piece that failed.
  void tell_peer() {
    told = false;
    for (bool sent = say(kFailed); sent && !told && !lost;) {
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
  }

  // The peer holds the other end of the lifeline, so its death ends the read.
  // This GPU may be waiting for it: fail the copy, then let go.
  void watch() {
    char message;
    ssize_t got;
    while ((got = recv(lifeline, &message, 1, 0)) > 0 ||
           (got < 0 && errno == EINTR)) {
      if (got < 0) {
        continue;
      }
      if (message == kJoined) {
        withdraw();
      } else if (message == kFailed) {
        lupine_keep_async_error(conn, CUDA_ERROR_UNKNOWN);
        (void)say(kTold);
      } else {
        told = true;
      }
    }
    lost = true;
    (void)shutdown(lifeline, SHUT_RDWR);
    // Repeated, since the peer's queued writes can still lower a counter.
    for (; !closing;
         std::this_thread::sleep_for(std::chrono::milliseconds(1))) {
      uint32_t end = pieces;
      auto behind = [&](counter which) { return !reached(which, end); };
      if (is_source ? behind(opened) || behind(drained) : behind(landed)) {
        lupine_keep_async_error(conn, CUDA_ERROR_DEVICE_UNAVAILABLE);
        for (counter which : {opened, landed, drained}) {
          __atomic_store_n(value(which), end + (1u << 29), __ATOMIC_RELEASE);
        }
      }
    }
  }

  // Maps the ring at `fd` for this server's GPU, with the context current.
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

  CUresult create() {
    int memory = lupine_shared_host_create(kBytes);
    if (memory < 0) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult result = map(memory);
    int ends[2];
    if (result != CUDA_SUCCESS ||
        socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, ends) != 0) {
      close(memory);
      return result != CUDA_SUCCESS ? result : CUDA_ERROR_OPERATING_SYSTEM;
    }
    lifeline = ends[0];
    lupine_shared_host_publish(address(), kBytes, memory);
    lupine_shared_host_publish(address() + 1, 1, ends[1]);
    return CUDA_SUCCESS;
  }

  CUresult join(const char *name, const char *token, uint64_t peer) {
    int channel = lupine_shared_host_join(name, token);
    if (channel < 0) {
      return CUDA_ERROR_NOT_SUPPORTED;
    }
    int memory = lupine_shared_host_fetch(channel, peer, kBytes);
    lifeline = lupine_shared_host_fetch(channel, peer + 1, 1);
    close(channel);
    CUresult result =
        memory >= 0 && lifeline >= 0 ? map(memory) : CUDA_ERROR_NOT_SUPPORTED;
    if (memory >= 0) {
      close(memory);
    }
    if (result == CUDA_SUCCESS && !say(kJoined)) {
      result = CUDA_ERROR_NOT_SUPPORTED;
    }
    return result;
  }

  // Queues this server's half of a copy. Both halves cut it the same way. The
  // source leads when the caller's stream is its own.
  CUresult copy(bool source, bool leads, CUdeviceptr pointer, size_t bytes,
                CUstream on) {
    if (lost) {
      return CUDA_ERROR_DEVICE_UNAVAILABLE;
    }
    if (on == nullptr) {
      on = stream;
    }
    const size_t piece = std::clamp((bytes / kPieces + 65535) & ~size_t{65535},
                                    kMinPiece, kSlotBytes);
    const uint32_t first = pieces;
    const uint32_t end =
        first + static_cast<uint32_t>((bytes + piece - 1) / piece);
    is_source = source;
    pieces = end;
    // The copy before may have run on other streams. Unless the source leads,
    // it is not read before the destination's stream gets here.
    CUresult result =
        source ? wait(on, drained, first) : write(on, opened, end);
    if (result == CUDA_SUCCESS && source && !leads) {
      result = wait(on, opened, end);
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
          lupine_keep_async_error(conn, copied);
          tell_peer();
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
      (void)cuEventSynchronize(tail);
      (void)cuEventDestroy(tail);
    }
    closing = true;
    if (lifeline >= 0) {
      (void)shutdown(lifeline, SHUT_RDWR);
    }
    if (watcher.joinable()) {
      watcher.join();
    }
    if (lifeline >= 0) {
      close(lifeline);
    }
    if (stream != nullptr) {
      (void)cuStreamDestroy(stream);
    }
    if (base != nullptr) {
      withdraw();
      if (registered) {
        (void)cuMemHostUnregister(base);
      }
      (void)munmap(base, kBytes);
    }
  }
};

template <typename Run> CUresult with_context(CUcontext context, Run run) {
  CUresult result = cuCtxPushCurrent(context);
  if (result == CUDA_SUCCESS) {
    result = run();
    CUcontext popped = nullptr;
    (void)cuCtxPopCurrent(&popped);
  }
  return result;
}

} // namespace

// Creates a ring, or joins the one `peer` names on the server at `name`.
int handle_lupineRelayOpen(conn_t *conn) {
  CUcontext context = nullptr;
  char name[LUPINE_SHARED_HOST_NAME_BYTES] = {};
  char token[LUPINE_SHARED_HOST_TOKEN_BYTES + 1] = {};
  uint64_t peer = 0;
  int request_id = -1;
  if (rpc_read(conn, &context, sizeof(context)) < 0 ||
      rpc_read(conn, name, sizeof(name)) < 0 ||
      rpc_read(conn, token, sizeof(token)) < 0 ||
      rpc_read(conn, &peer, sizeof(peer)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  name[sizeof(name) - 1] = token[sizeof(token) - 1] = '\0';
  uint64_t handle = 0;
  uint64_t address = 0;
  CUresult result = with_context(context, [&] {
    auto opened = std::make_unique<relay>();
    opened->conn = conn;
    opened->context = context;
    CUresult status =
        peer == 0 ? opened->create() : opened->join(name, token, peer);
    if (status == CUDA_SUCCESS) {
      opened->watcher = std::thread(&relay::watch, opened.get());
      address = opened->address();
      handle = reinterpret_cast<uintptr_t>(opened.release());
    }
    return status;
  });
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &handle, sizeof(handle)) < 0 ||
                 rpc_write(conn, &address, sizeof(address)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_lupineRelayCopy(conn_t *conn) {
  uint64_t handle = 0;
  uint64_t order = 0;
  uint8_t source = 0;
  uint8_t leads = 0;
  CUdeviceptr pointer = 0;
  uint64_t bytes = 0;
  CUstream stream = nullptr;
  if (rpc_read(conn, &handle, sizeof(handle)) < 0 ||
      rpc_read(conn, &order, sizeof(order)) < 0 ||
      rpc_read(conn, &source, sizeof(source)) < 0 ||
      rpc_read(conn, &leads, sizeof(leads)) < 0 ||
      rpc_read(conn, &pointer, sizeof(pointer)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  CUresult result;
  // Streams share hardware queues, so two GPUs that queued waiting copies in
  // different orders could each hold up the copy the other waits for.
  static std::mutex mutex;
  static std::condition_variable turn;
  static uint64_t next = 0;
  std::unique_lock<std::mutex> lock(mutex);
  while (next != order) {
    if (conn->closed) {
      return -1;
    }
    turn.wait_for(lock, std::chrono::milliseconds(100));
  }
  auto *ring = reinterpret_cast<relay *>(handle);
  result = with_context(ring->context, [&] {
    return ring->copy(source != 0, leads != 0, pointer, bytes, stream);
  });
  if (result != CUDA_SUCCESS) {
    // The other half is waiting for this one.
    (void)shutdown(ring->lifeline, SHUT_RDWR);
  }
  ++next;
  turn.notify_all();
  lupine_keep_async_error(conn, result);
  return 0;
}

int handle_lupineRelayClose(conn_t *conn) {
  uint64_t handle = 0;
  int request_id = -1;
  if (rpc_read(conn, &handle, sizeof(handle)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult result;
  auto *ring = reinterpret_cast<relay *>(handle);
  result = with_context(ring->context, [&] {
    delete ring;
    return CUDA_SUCCESS;
  });
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

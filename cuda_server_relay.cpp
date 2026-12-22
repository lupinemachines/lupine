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
#include <cstdint>
#include <memory>
#include <string>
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
constexpr char kFailed = 'f', kTold = 't';

size_t counter_offset(counter which) { return kRingBytes + which * 64; }

struct relay {
  conn_t *conn = nullptr;
  CUcontext context = nullptr;
  unsigned char *base = nullptr;
  CUdeviceptr device = 0;
  bool registered = false;
  CUstream stream = nullptr;
  CUevent tail = nullptr;
  // What the peer joins with, and then the connection to it.
  std::string token;
  int lifeline = -1;
  std::thread watcher;
  std::atomic<uint32_t> pieces{0};
  bool source = false;
  std::atomic<bool> lost{false};
  std::atomic<bool> told{false};
  std::atomic<bool> closing{false};

  uint32_t *value(counter which) const {
    return reinterpret_cast<uint32_t *>(base + counter_offset(which));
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
      if (message == kFailed) {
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
      if (source ? behind(opened) || behind(drained) : behind(landed)) {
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

  void attach(int peer) {
    lifeline = peer;
    watcher = std::thread(&relay::watch, this);
  }

  CUresult create() {
    int memory = lupine_shared_host_create(kBytes);
    if (memory < 0) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUresult result = map(memory);
    if (result != CUDA_SUCCESS) {
      close(memory);
      return result;
    }
    token =
        lupine_shared_host_offer(memory, [this](int peer) { attach(peer); });
    return token.empty() ? CUDA_ERROR_OPERATING_SYSTEM : CUDA_SUCCESS;
  }

  CUresult join(const char *name, const char *offered) {
    int memory = -1;
    int peer = lupine_shared_host_join(name, offered, &memory);
    CUresult result = memory >= 0 ? map(memory) : CUDA_ERROR_NOT_SUPPORTED;
    if (memory >= 0) {
      close(memory);
    }
    if (result == CUDA_SUCCESS) {
      attach(peer);
    } else if (peer >= 0) {
      close(peer);
    }
    return result;
  }

  // Queues this server's half of a copy. Both halves cut it the same way. The
  // source leads when the caller's stream is its own.
  CUresult copy(bool leads, CUdeviceptr pointer, size_t bytes, CUstream on) {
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
    pieces = end;
    // The copy before may have run on a stream since destroyed, or on another
    // thread's default one. Unless the source leads, it is not read before the
    // destination's stream gets here.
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
    lupine_shared_host_withdraw(token);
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

// Creates a ring and offers it, or joins the one the client names.
int handle_lupineRelayOpen(conn_t *conn) {
  lupine_relay_open_request request = {};
  int request_id = -1;
  if (rpc_read(conn, &request, sizeof(request)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  request.name[sizeof(request.name) - 1] = '\0';
  request.token[sizeof(request.token) - 1] = '\0';
  auto context = static_cast<CUcontext>(request.context);
  lupine_relay_open_response response = {};
  response.result = with_context(context, [&] {
    auto ring = std::make_unique<relay>();
    ring->conn = conn;
    ring->context = context;
    ring->source = request.token[0] == '\0';
    CUresult status =
        ring->source ? ring->create() : ring->join(request.name, request.token);
    if (status == CUDA_SUCCESS) {
      ring->token.copy(response.token, sizeof(response.token) - 1);
      response.handle = reinterpret_cast<uintptr_t>(ring.release());
    }
    return status;
  });
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &response, sizeof(response)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_lupineRelayCopy(conn_t *conn) {
  lupine_relay_copy_request request = {};
  if (rpc_read(conn, &request, sizeof(request)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  auto *ring = reinterpret_cast<relay *>(request.handle);
  CUresult result = with_context(ring->context, [&] {
    return ring->copy(request.source_leads != 0, request.pointer, request.bytes,
                      static_cast<CUstream>(request.stream));
  });
  if (result != CUDA_SUCCESS) {
    // The other half is waiting for this one.
    (void)shutdown(ring->lifeline, SHUT_RDWR);
  }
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

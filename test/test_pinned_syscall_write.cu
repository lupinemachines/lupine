// System calls must be able to write a pinned buffer that device code can
// reach. The client write-protects such a buffer to track the host's writes,
// and the kernel writing it for read(2), recv(2) or fread() can't take that
// fault the way a store can: the call failed with EFAULT. Covers each call,
// a buffer the device wrote last, and threads reading and copying their own
// buffers at once, as a checkpoint loader does.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/socket.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

static constexpr size_t kBytes = 1 << 20;

static void check(cudaError_t result, const char *what) {
  if (result != cudaSuccess) {
    fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(result));
    exit(1);
  }
}

static void check_driver(CUresult result, const char *what) {
  if (result != CUDA_SUCCESS) {
    fprintf(stderr, "FAIL: %s: driver error %d\n", what,
            static_cast<int>(result));
    exit(1);
  }
}

static void expect(bool condition, const char *what) {
  if (!condition) {
    fprintf(stderr, "FAIL: %s (errno %d: %s)\n", what, errno, strerror(errno));
    exit(1);
  }
}

__global__ void increment(unsigned char *bytes, size_t count) {
  size_t index = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (index < count) {
    ++bytes[index];
  }
}

static std::vector<unsigned char> pattern(unsigned seed, size_t bytes) {
  std::vector<unsigned char> data(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    data[i] = static_cast<unsigned char>(i * 31 + seed * 17 + 5);
  }
  return data;
}

static int fixture(const std::vector<unsigned char> &data) {
  FILE *file = tmpfile();
  expect(file != nullptr, "tmpfile");
  int fd = dup(fileno(file));
  fclose(file);
  expect(fd >= 0, "dup fixture");
  expect(pwrite(fd, data.data(), data.size(), 0) ==
             static_cast<ssize_t>(data.size()),
         "write fixture");
  return fd;
}

static unsigned char *allocate(int kind) {
  unsigned char *host = nullptr;
  if (kind == 0) {
    check(cudaMallocHost(&host, kBytes), "cudaMallocHost");
  } else if (kind == 1) {
    check(cudaHostAlloc(&host, kBytes,
                        cudaHostAllocPortable | cudaHostAllocMapped),
          "cudaHostAlloc");
  } else if (kind == 2) {
    check_driver(cuMemAllocHost(reinterpret_cast<void **>(&host), kBytes),
                 "cuMemAllocHost");
  } else {
    check_driver(cuMemHostAlloc(reinterpret_cast<void **>(&host), kBytes,
                                CU_MEMHOSTALLOC_PORTABLE |
                                    CU_MEMHOSTALLOC_DEVICEMAP),
                 "cuMemHostAlloc");
  }
  return host;
}

static void release(int kind, unsigned char *host) {
  if (kind < 2) {
    check(cudaFreeHost(host), "cudaFreeHost");
  } else {
    check_driver(cuMemFreeHost(host), "cuMemFreeHost");
  }
}

// Device code reaching the buffer is what makes the client protect it.
static unsigned char *expose(unsigned char *host, cudaStream_t stream) {
  unsigned char *mapped = nullptr;
  check(cudaHostGetDevicePointer(&mapped, host, 0), "cudaHostGetDevicePointer");
  increment<<<(kBytes + 255) / 256, 256, 0, stream>>>(mapped, kBytes);
  check(cudaGetLastError(), "expose launch");
  check(cudaStreamSynchronize(stream), "expose sync");
  return mapped;
}

// The device's view of the buffer must hold expected too.
static void expect_device_sees(unsigned char *host, unsigned char *device,
                               const std::vector<unsigned char> &expected,
                               cudaStream_t stream, const char *what) {
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemsetAsync(device, 0, expected.size(), stream), "clear device");
  check(cudaMemcpyAsync(device, host, expected.size(), cudaMemcpyHostToDevice,
                        stream),
        "HtoD");
  check(cudaMemcpyAsync(actual.data(), device, expected.size(),
                        cudaMemcpyDeviceToHost, stream),
        "DtoH");
  check(cudaStreamSynchronize(stream), "copy sync");
  if (actual != expected) {
    fprintf(stderr, "FAIL: %s: device copy differs from what the call read\n",
            what);
    exit(1);
  }
}

static void exercise(int kind) {
  printf("allocation kind %d\n", kind);
  fflush(stdout);
  cudaStream_t stream = nullptr;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  unsigned char *device = nullptr;
  check(cudaMalloc(&device, kBytes), "cudaMalloc");
  unsigned char *host = allocate(kind);
  unsigned char *mapped = expose(host, stream);

  enum { kRead, kPread, kReadv, kPreadv, kRecv, kRecvmsg, kFread, kCalls };
  const char *names[kCalls] = {"read",  "pread",   "readv", "preadv",
                               "recv",  "recvmsg", "fread"};
  for (int call = 0; call < kCalls; ++call) {
    auto expected = pattern(static_cast<unsigned>(kind * kCalls + call), kBytes);
    if (call == kRecv || call == kRecvmsg) {
      int sockets[2];
      expect(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "socketpair");
      std::thread sender([&] {
        size_t sent = 0;
        while (sent < kBytes) {
          ssize_t n = send(sockets[1], expected.data() + sent, kBytes - sent, 0);
          expect(n > 0, "send");
          sent += static_cast<size_t>(n);
        }
      });
      size_t received = 0;
      while (received < kBytes) {
        ssize_t n = 0;
        if (call == kRecv) {
          n = recv(sockets[0], host + received, kBytes - received, 0);
        } else {
          struct iovec iov = {host + received, kBytes - received};
          struct msghdr message = {};
          message.msg_iov = &iov;
          message.msg_iovlen = 1;
          n = recvmsg(sockets[0], &message, 0);
        }
        expect(n > 0, names[call]);
        received += static_cast<size_t>(n);
      }
      sender.join();
      close(sockets[0]);
      close(sockets[1]);
    } else if (call == kFread) {
      int fd = fixture(expected);
      FILE *file = fdopen(fd, "rb");
      expect(file != nullptr, "fdopen");
      // Unbuffered, so the libc reads straight into the buffer.
      expect(setvbuf(file, nullptr, _IONBF, 0) == 0, "setvbuf");
      expect(fread(host, 1, kBytes, file) == kBytes, names[call]);
      fclose(file);
    } else {
      int fd = fixture(expected);
      ssize_t n = -1;
      // Two halves for the vector calls, so each buffer is accounted for.
      struct iovec iov[2] = {{host, kBytes / 2},
                             {host + kBytes / 2, kBytes - kBytes / 2}};
      if (call == kRead) {
        n = read(fd, host, kBytes);
      } else if (call == kPread) {
        n = pread(fd, host, kBytes, 0);
      } else if (call == kReadv) {
        n = readv(fd, iov, 2);
      } else {
        n = preadv(fd, iov, 2, 0);
      }
      expect(n == static_cast<ssize_t>(kBytes), names[call]);
      close(fd);
    }
    expect(memcmp(host, expected.data(), kBytes) == 0, names[call]);
    expect_device_sees(host, device, expected, stream, names[call]);
    // Device code reading the buffer through its mapping sees the bytes too.
    increment<<<(kBytes + 255) / 256, 256, 0, stream>>>(mapped, kBytes);
    check(cudaGetLastError(), "mapped launch");
    check(cudaStreamSynchronize(stream), "mapped sync");
    for (size_t i = 0; i < kBytes; ++i) {
      if (host[i] != static_cast<unsigned char>(expected[i] + 1)) {
        fprintf(stderr, "FAIL: %s: mapped kernel saw byte %zu as %u, not %u\n",
                names[call], i, host[i] - 1u, expected[i]);
        exit(1);
      }
    }
  }

  // The device wrote last: a read into the first half keeps the second
  // half's device bytes.
  auto before = pattern(97, kBytes);
  memcpy(host, before.data(), kBytes);
  increment<<<(kBytes + 255) / 256, 256, 0, stream>>>(mapped, kBytes);
  check(cudaGetLastError(), "stale launch");
  check(cudaStreamSynchronize(stream), "stale sync");
  auto half = pattern(98, kBytes / 2);
  int fd = fixture(half);
  expect(pread(fd, host, kBytes / 2, 0) == static_cast<ssize_t>(kBytes / 2),
         "pread into the stale buffer");
  close(fd);
  std::vector<unsigned char> expected(kBytes);
  memcpy(expected.data(), half.data(), kBytes / 2);
  for (size_t i = kBytes / 2; i < kBytes; ++i) {
    expected[i] = static_cast<unsigned char>(before[i] + 1);
  }
  expect(memcmp(host, expected.data(), kBytes) == 0,
         "stale buffer: read half and device half");
  expect_device_sees(host, device, expected, stream, "stale buffer");

  release(kind, host);
  check(cudaFree(device), "cudaFree");
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

// Each thread reads a file through its own exposed buffer and copies every
// piece to the device on its own stream, while the others' copies flush and
// re-protect the dirty pages of every buffer.
static void concurrent_loaders() {
  constexpr int kThreads = 8;
  constexpr int kPieces = 16;
  printf("%d concurrent loaders\n", kThreads);
  fflush(stdout);
  auto expected = pattern(7, kBytes * kPieces);
  int fd = fixture(expected);
  unsigned char *device = nullptr;
  check(cudaMalloc(&device, kBytes * kPieces * kThreads), "cudaMalloc");
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      check(cudaSetDevice(0), "cudaSetDevice");
      cudaStream_t stream = nullptr;
      check(cudaStreamCreate(&stream), "cudaStreamCreate");
      unsigned char *host = allocate(0);
      expose(host, stream);
      unsigned char *base = device + static_cast<size_t>(t) * kBytes * kPieces;
      for (int piece = 0; piece < kPieces; ++piece) {
        size_t offset = static_cast<size_t>(piece) * kBytes;
        expect(pread(fd, host, kBytes, static_cast<off_t>(offset)) ==
                   static_cast<ssize_t>(kBytes),
               "concurrent pread");
        check(cudaMemcpyAsync(base + offset, host, kBytes,
                              cudaMemcpyHostToDevice, stream),
              "concurrent HtoD");
        // The next read reuses the buffer.
        check(cudaStreamSynchronize(stream), "concurrent sync");
      }
      release(0, host);
      check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }
  close(fd);
  std::vector<unsigned char> actual(kBytes * kPieces);
  for (int t = 0; t < kThreads; ++t) {
    check(cudaMemcpy(actual.data(),
                     device + static_cast<size_t>(t) * kBytes * kPieces,
                     actual.size(), cudaMemcpyDeviceToHost),
          "verify DtoH");
    if (actual != expected) {
      fprintf(stderr, "FAIL: loader %d's device copy differs from the file\n",
              t);
      exit(1);
    }
  }
  check(cudaFree(device), "cudaFree");
}

int main() {
  check(cudaSetDevice(0), "cudaSetDevice");
  for (int kind = 0; kind < 4; ++kind) {
    exercise(kind);
  }
  concurrent_loaders();
  puts("PASS: system calls write exposed pinned buffers");
}

// System calls that write a caller's buffer, aimed at a pinned allocation's
// writable alias when the buffer is one the client write-protects to track
// dirty pages. The kernel can't take that fault the way a store can: the call
// would fail with EFAULT. See lupine_host_write_target().
//
// The fortified variants are entered directly by programs built with
// _FORTIFY_SOURCE, and the libc reaches read(2) from inside fread() without
// coming back through these, so both are wrapped too.
#undef _FORTIFY_SOURCE

#include "cuda_client_memcpy.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

static_assert(sizeof(off_t) == sizeof(off64_t),
              "pread64 and friends alias their off_t versions");

namespace {
template <typename Function> Function native_symbol(const char *name) {
  return reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
}

// One buffer: the redirected target, and the bytes the call wrote into it.
struct host_write {
  void *host;
  void *target;
  host_write(void *buffer, size_t size)
      : host(buffer), target(lupine_host_write_target(buffer, size)) {}
  void done(size_t written) const {
    if (target != host && written != 0) {
      int saved = errno;
      lupine_host_write_done(host, target, written);
      errno = saved;
    }
  }
};

// A vector of buffers, copied only when one of them is redirected.
struct host_write_vector {
  const struct iovec *original;
  int count;
  std::vector<struct iovec> redirected;
  host_write_vector(const struct iovec *iov, int iovcnt)
      : original(iov), count(iovcnt) {
    if (iov == nullptr || iovcnt <= 0) {
      return;
    }
    for (int i = 0; i < iovcnt; ++i) {
      void *target = lupine_host_write_target(iov[i].iov_base, iov[i].iov_len);
      if (target != iov[i].iov_base) {
        if (redirected.empty()) {
          redirected.assign(iov, iov + iovcnt);
        }
        redirected[i].iov_base = target;
      }
    }
  }
  const struct iovec *vector() const {
    return redirected.empty() ? original : redirected.data();
  }
  // The call fills the buffers in order.
  void done(ssize_t written) const {
    if (redirected.empty() || written <= 0) {
      return;
    }
    int saved = errno;
    size_t left = static_cast<size_t>(written);
    for (int i = 0; i < count && left != 0; ++i) {
      size_t bytes = std::min(left, original[i].iov_len);
      lupine_host_write_done(original[i].iov_base, redirected[i].iov_base,
                             bytes);
      left -= bytes;
    }
    errno = saved;
  }
};

ssize_t missing_symbol() {
  errno = ENOSYS;
  return -1;
}
} // namespace

extern "C" {

ssize_t read(int fd, void *buffer, size_t size) {
  static auto native = native_symbol<ssize_t (*)(int, void *, size_t)>("read");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}

ssize_t pread(int fd, void *buffer, size_t size, off_t offset) {
  static auto native =
      native_symbol<ssize_t (*)(int, void *, size_t, off_t)>("pread");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size, offset);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}
ssize_t pread64(int, void *, size_t, off_t) __attribute__((alias("pread")));

ssize_t readv(int fd, const struct iovec *iov, int iovcnt) {
  static auto native =
      native_symbol<ssize_t (*)(int, const struct iovec *, int)>("readv");
  host_write_vector write(iov, iovcnt);
  ssize_t result = native(fd, write.vector(), iovcnt);
  write.done(result);
  return result;
}

ssize_t preadv(int fd, const struct iovec *iov, int iovcnt, off_t offset) {
  static auto native =
      native_symbol<ssize_t (*)(int, const struct iovec *, int, off_t)>(
          "preadv");
  host_write_vector write(iov, iovcnt);
  ssize_t result = native(fd, write.vector(), iovcnt, offset);
  write.done(result);
  return result;
}
ssize_t preadv64(int, const struct iovec *, int, off_t)
    __attribute__((alias("preadv")));

ssize_t preadv2(int fd, const struct iovec *iov, int iovcnt, off_t offset,
                int flags) {
  static auto native =
      native_symbol<ssize_t (*)(int, const struct iovec *, int, off_t, int)>(
          "preadv2");
  if (native == nullptr) {
    return missing_symbol();
  }
  host_write_vector write(iov, iovcnt);
  ssize_t result = native(fd, write.vector(), iovcnt, offset, flags);
  write.done(result);
  return result;
}
ssize_t preadv64v2(int, const struct iovec *, int, off_t, int)
    __attribute__((alias("preadv2")));

ssize_t recv(int fd, void *buffer, size_t size, int flags) {
  static auto native =
      native_symbol<ssize_t (*)(int, void *, size_t, int)>("recv");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size, flags);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}

ssize_t recvfrom(int fd, void *buffer, size_t size, int flags,
                 struct sockaddr *address, socklen_t *address_size) {
  static auto native = native_symbol<ssize_t (*)(
      int, void *, size_t, int, struct sockaddr *, socklen_t *)>("recvfrom");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size, flags, address, address_size);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}

ssize_t recvmsg(int fd, struct msghdr *message, int flags) {
  static auto native =
      native_symbol<ssize_t (*)(int, struct msghdr *, int)>("recvmsg");
  if (message == nullptr) {
    return native(fd, message, flags);
  }
  host_write_vector write(message->msg_iov,
                          static_cast<int>(message->msg_iovlen));
  struct iovec *original = message->msg_iov;
  message->msg_iov = const_cast<struct iovec *>(write.vector());
  ssize_t result = native(fd, message, flags);
  message->msg_iov = original;
  write.done(result);
  return result;
}

size_t fread(void *buffer, size_t size, size_t count, FILE *stream) {
  static auto native =
      native_symbol<size_t (*)(void *, size_t, size_t, FILE *)>("fread");
  size_t bytes = 0;
  if (__builtin_mul_overflow(size, count, &bytes)) {
    return native(buffer, size, count, stream);
  }
  host_write write(buffer, bytes);
  size_t result = native(write.target, size, count, stream);
  write.done(result * size);
  return result;
}

size_t fread_unlocked(void *buffer, size_t size, size_t count, FILE *stream) {
  static auto native =
      native_symbol<size_t (*)(void *, size_t, size_t, FILE *)>(
          "fread_unlocked");
  size_t bytes = 0;
  if (__builtin_mul_overflow(size, count, &bytes)) {
    return native(buffer, size, count, stream);
  }
  host_write write(buffer, bytes);
  size_t result = native(write.target, size, count, stream);
  write.done(result * size);
  return result;
}

// The fortified entries check the buffer's size and then read; the native
// one still does the check, on the same sizes.
ssize_t __read_chk(int fd, void *buffer, size_t size, size_t buffer_size) {
  static auto native =
      native_symbol<ssize_t (*)(int, void *, size_t, size_t)>("__read_chk");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size, buffer_size);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}

ssize_t __pread_chk(int fd, void *buffer, size_t size, off_t offset,
                    size_t buffer_size) {
  static auto native =
      native_symbol<ssize_t (*)(int, void *, size_t, off_t, size_t)>(
          "__pread_chk");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size, offset, buffer_size);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}
ssize_t __pread64_chk(int, void *, size_t, off_t, size_t)
    __attribute__((alias("__pread_chk")));

ssize_t __recv_chk(int fd, void *buffer, size_t size, size_t buffer_size,
                   int flags) {
  static auto native =
      native_symbol<ssize_t (*)(int, void *, size_t, size_t, int)>(
          "__recv_chk");
  host_write write(buffer, size);
  ssize_t result = native(fd, write.target, size, buffer_size, flags);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}

ssize_t __recvfrom_chk(int fd, void *buffer, size_t size, size_t buffer_size,
                       int flags, struct sockaddr *address,
                       socklen_t *address_size) {
  static auto native = native_symbol<ssize_t (*)(
      int, void *, size_t, size_t, int, struct sockaddr *, socklen_t *)>(
      "__recvfrom_chk");
  host_write write(buffer, size);
  ssize_t result =
      native(fd, write.target, size, buffer_size, flags, address, address_size);
  write.done(result > 0 ? static_cast<size_t>(result) : 0);
  return result;
}

size_t __fread_chk(void *buffer, size_t buffer_size, size_t size, size_t count,
                   FILE *stream) {
  static auto native =
      native_symbol<size_t (*)(void *, size_t, size_t, size_t, FILE *)>(
          "__fread_chk");
  size_t bytes = 0;
  if (__builtin_mul_overflow(size, count, &bytes)) {
    return native(buffer, buffer_size, size, count, stream);
  }
  host_write write(buffer, bytes);
  size_t result = native(write.target, buffer_size, size, count, stream);
  write.done(result * size);
  return result;
}

size_t __fread_unlocked_chk(void *buffer, size_t buffer_size, size_t size,
                            size_t count, FILE *stream) {
  static auto native =
      native_symbol<size_t (*)(void *, size_t, size_t, size_t, FILE *)>(
          "__fread_unlocked_chk");
  size_t bytes = 0;
  if (__builtin_mul_overflow(size, count, &bytes)) {
    return native(buffer, buffer_size, size, count, stream);
  }
  host_write write(buffer, bytes);
  size_t result = native(write.target, buffer_size, size, count, stream);
  write.done(result * size);
  return result;
}

} // extern "C"

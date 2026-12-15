#pragma once

// Exact-length socket I/O for raw bulk connections, shared by client and
// server.
#ifndef _WIN32
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

inline int lupine_raw_send(int fd, struct iovec *iov, int count) {
  while (count > 0) {
    struct msghdr message = {};
    message.msg_iov = iov;
    message.msg_iovlen = static_cast<size_t>(count);
    ssize_t n = sendmsg(fd, &message, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return -1;
    }
    size_t sent = static_cast<size_t>(n);
    while (count > 0 && sent >= iov->iov_len) {
      sent -= iov->iov_len;
      ++iov;
      --count;
    }
    if (count > 0) {
      iov->iov_base = static_cast<unsigned char *>(iov->iov_base) + sent;
      iov->iov_len -= sent;
    }
  }
  return 0;
}

inline int lupine_raw_recv(int fd, void *data, size_t size) {
  auto *out = static_cast<unsigned char *>(data);
  while (size != 0) {
    ssize_t n = recv(fd, out, size, MSG_WAITALL);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return -1;
    }
    out += n;
    size -= static_cast<size_t>(n);
  }
  return 0;
}

inline int lupine_raw_drain(int fd, size_t size) {
  unsigned char scratch[64 * 1024];
  while (size != 0) {
    size_t chunk = std::min(size, sizeof(scratch));
    if (lupine_raw_recv(fd, scratch, chunk) < 0) {
      return -1;
    }
    size -= chunk;
  }
  return 0;
}
#endif

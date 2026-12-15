#pragma once

#include <cerrno>
#include <cstring>
#include <sys/socket.h>
#include <unistd.h>

// One fixed-size SOCK_SEQPACKET message with an optional file descriptor.
namespace lupine_ipc {
template <class T> bool send_message(int sock, const T &data, int fd = -1) {
  iovec iov = {const_cast<T *>(&data), sizeof(data)};
  msghdr message = {};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  if (fd >= 0) {
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    cmsghdr *header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(header), &fd, sizeof(int));
  }
  ssize_t sent;
  do {
#ifdef MSG_NOSIGNAL
    sent = sendmsg(sock, &message, MSG_NOSIGNAL);
#else
    sent = sendmsg(sock, &message, 0);
#endif
  } while (sent < 0 && errno == EINTR);
  return sent == static_cast<ssize_t>(sizeof(data));
}

template <class T>
bool receive_message(int sock, T &data, int *out = nullptr, int flags = 0) {
  iovec iov = {&data, sizeof(data)};
  msghdr message = {};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  ssize_t received;
  do {
    received = recvmsg(sock, &message, flags);
  } while (received < 0 && errno == EINTR);
  bool ok = received == static_cast<ssize_t>(sizeof(data)) &&
            !(message.msg_flags & (MSG_TRUNC | MSG_CTRUNC));
  if (out) {
    *out = -1;
  }
  if (received >= 0) {
    for (auto *h = CMSG_FIRSTHDR(&message); h; h = CMSG_NXTHDR(&message, h)) {
      if (h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS) {
        continue;
      }
      auto *fds = reinterpret_cast<int *>(CMSG_DATA(h));
      size_t count = (h->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      for (size_t i = 0; i < count; ++i) {
        if (ok && out && *out < 0) {
          *out = fds[i];
        } else {
          close(fds[i]);
        }
      }
    }
  }
  return ok;
}

} // namespace lupine_ipc

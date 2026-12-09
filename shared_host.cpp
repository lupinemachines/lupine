#include "shared_host.h"

#if !defined(__linux__)

std::string lupine_shared_host_listen(const std::string &) { return {}; }
bool lupine_shared_host_active() { return false; }
int lupine_shared_host_create(size_t) { return -1; }
void lupine_shared_host_publish(uintptr_t, size_t, int) {}
void lupine_shared_host_forget(uintptr_t) {}
int lupine_shared_host_connect(const char *, const char *) { return -1; }
int lupine_shared_host_fetch(int, uintptr_t, size_t) { return -1; }

#else

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <sys/random.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

constexpr char kMagic[8] = {'L', 'U', 'P', 'S', 'H', 'M', '1', '\n'};
constexpr size_t kTokenBytes = 32;

struct hello {
  char magic[sizeof(kMagic)];
  char token[kTokenBytes];
};

struct request {
  uint64_t address;
  uint64_t bytes;
};

struct reply {
  int32_t status;
};

struct published {
  size_t bytes;
  int fd;
};

std::mutex published_mutex;
std::unordered_map<uintptr_t, published> published_fds;
std::atomic<bool> channel_active{false};

bool disabled() {
  const char *value = getenv("LUPINE_SHARED_HOST_MEMORY");
  return value != nullptr && strcmp(value, "0") == 0;
}

socklen_t abstract_address(const char *name, sockaddr_un *address) {
  memset(address, 0, sizeof(*address));
  address->sun_family = AF_UNIX;
  size_t length = name == nullptr ? 0 : strlen(name);
  if (length == 0 || length + 1 > sizeof(address->sun_path)) {
    return 0;
  }
  // A leading NUL puts the name in the abstract namespace.
  memcpy(address->sun_path + 1, name, length);
  return static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + length);
}

void set_receive_timeout(int fd, time_t seconds) {
  timeval wait = {seconds, 0};
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
}

bool tokens_equal(const char *a, const char *b) {
  unsigned char difference = 0;
  for (size_t i = 0; i < kTokenBytes; ++i) {
    difference |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return difference == 0;
}

bool send_message(int sock, const void *data, size_t size, int fd) {
  iovec iov = {const_cast<void *>(data), size};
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
    sent = sendmsg(sock, &message, MSG_NOSIGNAL);
  } while (sent < 0 && errno == EINTR);
  return sent == static_cast<ssize_t>(size);
}

bool receive_message(int sock, void *data, size_t size, int *fd) {
  *fd = -1;
  iovec iov = {data, size};
  msghdr message = {};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  ssize_t received;
  do {
    received = recvmsg(sock, &message, MSG_CMSG_CLOEXEC);
  } while (received < 0 && errno == EINTR);
  if (received > 0) {
    for (cmsghdr *header = CMSG_FIRSTHDR(&message); header != nullptr;
         header = CMSG_NXTHDR(&message, header)) {
      if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS &&
          header->cmsg_len >= CMSG_LEN(sizeof(int))) {
        memcpy(fd, CMSG_DATA(header), sizeof(int));
      }
    }
  }
  if (received != static_cast<ssize_t>(size)) {
    if (*fd >= 0) {
      close(*fd);
      *fd = -1;
    }
    return false;
  }
  return true;
}

void serve_channel(int channel) {
  for (;;) {
    request asked = {};
    int ignored = -1;
    if (!receive_message(channel, &asked, sizeof(asked), &ignored)) {
      break;
    }
    if (ignored >= 0) {
      close(ignored);
    }
    // Held while sending, so a free cannot close the fd mid-send.
    std::lock_guard<std::mutex> lock(published_mutex);
    auto it = published_fds.find(static_cast<uintptr_t>(asked.address));
    bool found = it != published_fds.end() && it->second.bytes >= asked.bytes;
    reply answer = {found ? 0 : -1};
    if (!send_message(channel, &answer, sizeof(answer),
                      found ? it->second.fd : -1)) {
      break;
    }
  }
  close(channel);
}

void serve(int listener, std::string token) {
  for (;;) {
    int fd = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED) {
        continue;
      }
      break;
    }
    // Anyone in the namespace can connect, so a silent peer must not hold it.
    set_receive_timeout(fd, 1);
    hello greeting = {};
    int ignored = -1;
    if (!receive_message(fd, &greeting, sizeof(greeting), &ignored) ||
        memcmp(greeting.magic, kMagic, sizeof(kMagic)) != 0 ||
        !tokens_equal(greeting.token, token.data())) {
      if (ignored >= 0) {
        close(ignored);
      }
      close(fd);
      continue;
    }
    if (ignored >= 0) {
      close(ignored);
    }
    close(listener);
    set_receive_timeout(fd, 0);
    // Set before answering, so every allocation asked for after it is shared.
    channel_active.store(true, std::memory_order_release);
    reply answer = {0};
    if (send_message(fd, &answer, sizeof(answer), -1)) {
      serve_channel(fd);
    } else {
      close(fd);
    }
    return;
  }
  close(listener);
}

} // namespace

std::string lupine_shared_host_listen(const std::string &bulk_token) {
  if (disabled() || bulk_token.size() != kTokenBytes) {
    return {};
  }
  unsigned char random[16];
  if (getrandom(random, sizeof(random), 0) !=
      static_cast<ssize_t>(sizeof(random))) {
    return {};
  }
  static const char digits[] = "0123456789abcdef";
  std::string name = "lupine-shared-host-";
  for (unsigned char byte : random) {
    name += digits[byte >> 4];
    name += digits[byte & 15];
  }
  sockaddr_un address;
  socklen_t length = abstract_address(name.c_str(), &address);
  int listener = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (listener < 0) {
    return {};
  }
  if (length == 0 ||
      bind(listener, reinterpret_cast<sockaddr *>(&address), length) != 0 ||
      listen(listener, 8) != 0) {
    close(listener);
    return {};
  }
  try {
    std::thread(serve, listener, bulk_token).detach();
  } catch (...) {
    close(listener);
    return {};
  }
  return name;
}

bool lupine_shared_host_active() {
  return channel_active.load(std::memory_order_acquire);
}

int lupine_shared_host_create(size_t bytes) {
  constexpr unsigned int kMemfdCloseOnExec = 0x0001U;
  int fd = static_cast<int>(
      syscall(SYS_memfd_create, "lupine-shared-host", kMemfdCloseOnExec));
  if (fd < 0) {
    return -1;
  }
  if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

void lupine_shared_host_publish(uintptr_t address, size_t bytes, int fd) {
  std::lock_guard<std::mutex> lock(published_mutex);
  auto inserted = published_fds.emplace(address, published{bytes, fd});
  if (!inserted.second) {
    close(inserted.first->second.fd);
    inserted.first->second = {bytes, fd};
  }
}

void lupine_shared_host_forget(uintptr_t address) {
  std::lock_guard<std::mutex> lock(published_mutex);
  auto it = published_fds.find(address);
  if (it != published_fds.end()) {
    close(it->second.fd);
    published_fds.erase(it);
  }
}

int lupine_shared_host_connect(const char *name, const char *bulk_token) {
  if (disabled() || bulk_token == nullptr ||
      strlen(bulk_token) != kTokenBytes) {
    return -1;
  }
  sockaddr_un address;
  socklen_t length = abstract_address(name, &address);
  if (length == 0) {
    return -1;
  }
  int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    return -1;
  }
  hello greeting = {};
  memcpy(greeting.magic, kMagic, sizeof(kMagic));
  memcpy(greeting.token, bulk_token, kTokenBytes);
  // Bounds a wedged server; a timed-out fetch drops the channel.
  set_receive_timeout(fd, 5);
  reply answer = {-1};
  int ignored = -1;
  int connected;
  do {
    connected = connect(fd, reinterpret_cast<sockaddr *>(&address), length);
  } while (connected != 0 && errno == EINTR);
  if (connected != 0 || !send_message(fd, &greeting, sizeof(greeting), -1) ||
      !receive_message(fd, &answer, sizeof(answer), &ignored) ||
      answer.status != 0) {
    if (ignored >= 0) {
      close(ignored);
    }
    close(fd);
    return -1;
  }
  if (ignored >= 0) {
    close(ignored);
  }
  return fd;
}

int lupine_shared_host_fetch(int channel, uintptr_t address, size_t bytes) {
  request asked = {static_cast<uint64_t>(address),
                   static_cast<uint64_t>(bytes)};
  reply answer = {-1};
  int fd = -1;
  if (!send_message(channel, &asked, sizeof(asked), -1) ||
      !receive_message(channel, &answer, sizeof(answer), &fd)) {
    return -2;
  }
  if (answer.status != 0 || fd < 0) {
    if (fd >= 0) {
      close(fd);
    }
    return -1;
  }
  return fd;
}

#endif

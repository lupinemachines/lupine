#include "shared_host.h"

#if !defined(__linux__)

std::string lupine_shared_host_listen(const std::string &) { return {}; }
std::string lupine_shared_host_adopt(int, const std::string &) { return {}; }
bool lupine_shared_host_active() { return false; }
int lupine_shared_host_create(size_t) { return -1; }
void lupine_shared_host_publish(uintptr_t, size_t, int) {}
void lupine_shared_host_forget(uintptr_t) {}
int lupine_shared_host_take_offer(uintptr_t, size_t) { return -1; }
int lupine_shared_host_connect(const char *, const char *, const char *) {
  return -1;
}
int lupine_shared_host_fetch(int, uintptr_t, size_t) { return -1; }
int lupine_shared_host_offer(int, uintptr_t, size_t, int) { return -1; }

#else

#include "ipc_message.h"
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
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
std::unordered_map<uintptr_t, published> offered_fds;
std::atomic<bool> channel_active{false};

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

void serve_channel(int channel) {
  for (;;) {
    request asked = {};
    int offered = -1;
    if (!lupine_ipc::receive_message(channel, asked, &offered,
                                     MSG_CMSG_CLOEXEC)) {
      break;
    }
    // A request that carries a descriptor is an offer. Servers without offers
    // close it and answer that they published nothing at the address.
    if (offered >= 0) {
      {
        std::lock_guard<std::mutex> lock(published_mutex);
        auto &slot = offered_fds.try_emplace(asked.address, published{0, -1})
                         .first->second;
        if (slot.fd >= 0) {
          close(slot.fd);
        }
        slot = {static_cast<size_t>(asked.bytes), offered};
      }
      if (!lupine_ipc::send_message(channel, reply{0})) {
        break;
      }
      continue;
    }
    // Held while sending, so a free cannot close the fd mid-send.
    std::lock_guard<std::mutex> lock(published_mutex);
    auto it = published_fds.find(static_cast<uintptr_t>(asked.address));
    bool found = it != published_fds.end() && it->second.bytes >= asked.bytes;
    reply answer = {found ? 0 : -1};
    if (!lupine_ipc::send_message(channel, answer,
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
    if (!lupine_ipc::receive_message(fd, greeting) ||
        memcmp(greeting.magic, kMagic, sizeof(kMagic)) != 0 ||
        !tokens_equal(greeting.token, token.data())) {
      close(fd);
      continue;
    }
    close(listener);
    set_receive_timeout(fd, 0);
    // Set before answering, so every allocation asked for after it is shared.
    channel_active.store(true, std::memory_order_release);
    reply answer = {0};
    if (lupine_ipc::send_message(fd, answer)) {
      serve_channel(fd);
    } else {
      close(fd);
    }
    return;
  }
  close(listener);
}

// Never let a remote peer supply an arbitrary local socket path.
bool socket_name(const char *name) {
  return name && strncmp(name, "shm-", 4) == 0 && strlen(name) == 36 &&
         strspn(name + 4, "0123456789abcdef") == 32;
}

std::string start_listener(int listener, const std::string &token,
                           const std::string &name) {
  try {
    std::thread(serve, listener, token).detach();
  } catch (...) {
    close(listener);
    return {};
  }
  return name;
}

} // namespace

std::string lupine_shared_host_adopt(int listener, const std::string &token) {
  sockaddr_un address{};
  socklen_t size = sizeof(address);
  if (token.size() == kTokenBytes &&
      getsockname(listener, reinterpret_cast<sockaddr *>(&address), &size) ==
          0 &&
      address.sun_family == AF_UNIX && size <= sizeof(address) &&
      address.sun_path[0] == '/') {
    const char *slash = strrchr(address.sun_path, '/');
    if (socket_name(slash + 1))
      return start_listener(listener, token, slash + 1);
  }
  close(listener);
  return {};
}

std::string lupine_shared_host_listen(const std::string &bulk_token) {
  if (bulk_token.size() != kTokenBytes) {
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
  return start_listener(listener, bulk_token, name);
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

int lupine_shared_host_take_offer(uintptr_t address, size_t bytes) {
  std::lock_guard<std::mutex> lock(published_mutex);
  auto it = offered_fds.find(address);
  if (it == offered_fds.end()) {
    return -1;
  }
  published offer = it->second;
  offered_fds.erase(it);
  struct stat info = {};
  if (offer.bytes != bytes || fstat(offer.fd, &info) != 0 ||
      static_cast<size_t>(info.st_size) < bytes) {
    close(offer.fd);
    return -2;
  }
  return offer.fd;
}

int lupine_shared_host_connect(const char *name, const char *bulk_token,
                               const char *directory) {
  if (bulk_token == nullptr || strlen(bulk_token) != kTokenBytes) {
    return -1;
  }
  sockaddr_un address;
  socklen_t length;
  if (directory) {
    if (!socket_name(name))
      return -1;
    std::string path = std::string(directory) + "/" + name;
    if (path.size() >= sizeof(address.sun_path))
      return -1;
    address = {};
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, path.c_str(), path.size() + 1);
    length = sizeof(address);
  } else {
    length = abstract_address(name, &address);
  }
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
  int connected;
  do {
    connected = connect(fd, reinterpret_cast<sockaddr *>(&address), length);
  } while (connected != 0 && errno == EINTR);
  if (connected != 0 || !lupine_ipc::send_message(fd, greeting) ||
      !lupine_ipc::receive_message(fd, answer) || answer.status != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

int lupine_shared_host_fetch(int channel, uintptr_t address, size_t bytes) {
  request asked = {static_cast<uint64_t>(address),
                   static_cast<uint64_t>(bytes)};
  reply answer = {-1};
  int fd = -1;
  if (!lupine_ipc::send_message(channel, asked) ||
      !lupine_ipc::receive_message(channel, answer, &fd, MSG_CMSG_CLOEXEC)) {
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

int lupine_shared_host_offer(int channel, uintptr_t address, size_t bytes,
                             int fd) {
  request offer = {static_cast<uint64_t>(address),
                   static_cast<uint64_t>(bytes)};
  reply answer = {-1};
  if (!lupine_ipc::send_message(channel, offer, fd) ||
      !lupine_ipc::receive_message(channel, answer)) {
    return -2;
  }
  return answer.status == 0 ? 0 : -1;
}

#endif

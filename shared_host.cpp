#include "shared_host.h"

#if !defined(__linux__)

std::string lupine_shared_host_listen(const std::string &) { return {}; }
std::string lupine_shared_host_adopt(int, const std::string &) { return {}; }
bool lupine_shared_host_active() { return false; }
int lupine_shared_host_create(size_t) { return -1; }
void lupine_shared_host_publish(uintptr_t, size_t, int) {}
void lupine_shared_host_forget(uintptr_t) {}
int lupine_shared_host_connect(const char *, const char *, const char *,
                               int *) {
  return -1;
}
std::string lupine_shared_host_offer(int, std::function<void(int)>) {
  return {};
}
void lupine_shared_host_withdraw(const std::string &) {}
int lupine_shared_host_join(const char *, const char *, int *) { return -1; }
int lupine_shared_host_fetch(int, uintptr_t, size_t) { return -1; }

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
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

constexpr char kMagic[8] = {'L', 'U', 'P', 'S', 'H', 'M', '1', '\n'};
constexpr size_t kTokenBytes = LUPINE_SHARED_HOST_TOKEN_BYTES;
constexpr char kNamePrefix[] = "lupine-shared-host-";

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

struct offer {
  int fd;
  std::function<void(int)> joined;
};
std::mutex offers_mutex;
std::unordered_map<std::string, offer> offers;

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

std::string random_hex() {
  unsigned char random[16];
  if (getrandom(random, sizeof(random), 0) !=
      static_cast<ssize_t>(sizeof(random))) {
    return {};
  }
  static const char digits[] = "0123456789abcdef";
  std::string hex;
  for (unsigned char byte : random) {
    hex += digits[byte >> 4];
    hex += digits[byte & 15];
  }
  return hex;
}

// Each token admits one server, to that offer alone.
bool accept_offer(int fd, const std::string &token) {
  std::lock_guard<std::mutex> lock(offers_mutex);
  auto it = offers.find(token);
  if (it == offers.end()) {
    return false;
  }
  offer taken = std::move(it->second);
  offers.erase(it);
  set_receive_timeout(fd, 0);
  // Before answering, so the offer is taken once the other server knows.
  taken.joined(fd);
  (void)lupine_ipc::send_message(fd, reply{0}, taken.fd);
  close(taken.fd);
  return true;
}

void serve_channel(int channel, const std::string &token) {
  // Anyone in the namespace can connect, so drop a peer that says nothing.
  set_receive_timeout(channel, 1);
  hello greeting = {};
  if (!lupine_ipc::receive_message(channel, greeting) ||
      memcmp(greeting.magic, kMagic, sizeof(kMagic)) != 0) {
    close(channel);
    return;
  }
  if (!tokens_equal(greeting.token, token.data())) {
    if (!accept_offer(channel, std::string(greeting.token, kTokenBytes))) {
      close(channel);
    }
    return;
  }
  set_receive_timeout(channel, 0);
  // Set before answering, so every allocation asked for after it is shared.
  channel_active.store(true, std::memory_order_release);
  bool open = lupine_ipc::send_message(channel, reply{0});
  request asked = {};
  while (open && lupine_ipc::receive_message(channel, asked)) {
    // Held while sending, so a free cannot close the fd mid-send.
    std::lock_guard<std::mutex> lock(published_mutex);
    auto it = published_fds.find(static_cast<uintptr_t>(asked.address));
    bool found = it != published_fds.end() && it->second.bytes >= asked.bytes;
    open = lupine_ipc::send_message(channel, reply{found ? 0 : -1},
                                    found ? it->second.fd : -1);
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
    try {
      std::thread(serve_channel, fd, token).detach();
    } catch (...) {
      close(fd);
    }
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
  std::string suffix = random_hex();
  if (suffix.empty()) {
    return {};
  }
  std::string name = kNamePrefix + suffix;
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

int lupine_shared_host_connect(const char *name, const char *bulk_token,
                               const char *directory, int *offered) {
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
      !lupine_ipc::receive_message(fd, answer, offered, MSG_CMSG_CLOEXEC) ||
      answer.status != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

std::string lupine_shared_host_offer(int fd, std::function<void(int)> joined) {
  std::string token = random_hex();
  if (token.empty()) {
    close(fd);
    return {};
  }
  std::lock_guard<std::mutex> lock(offers_mutex);
  offers.emplace(token, offer{fd, std::move(joined)});
  return token;
}

void lupine_shared_host_withdraw(const std::string &token) {
  std::lock_guard<std::mutex> lock(offers_mutex);
  auto it = offers.find(token);
  if (it != offers.end()) {
    close(it->second.fd);
    offers.erase(it);
  }
}

int lupine_shared_host_join(const char *name, const char *token, int *fd) {
  // The client names the socket, so only a server's own will do.
  *fd = -1;
  int peer = -1;
  if (socket_name(name)) {
    peer = lupine_shared_host_connect(name, token, "/var/lib/lupine-shm", fd);
  } else if (strncmp(name, kNamePrefix, sizeof(kNamePrefix) - 1) == 0) {
    peer = lupine_shared_host_connect(name, token, nullptr, fd);
  }
  if (peer >= 0) {
    set_receive_timeout(peer, 0);
  }
  return peer;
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

#endif

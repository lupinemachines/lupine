#include "transport.h"
#include "process_handoff.h"

#include "lupine_log.h"
#include "monitoring.h"
#include "shared_host.h"
#include "shm_lanes.h"

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef LUPINE_TLS_OPENSSL
#include <openssl/ssl.h>
#endif
#ifndef _WIN32
#include <dlfcn.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

struct lupine_bulk_crew {
  std::mutex mutex;
  // One per thread, so a run wakes only the lanes it uses.
  std::vector<std::unique_ptr<std::condition_variable>> start;
  std::condition_variable done;
  void (*work)(void *, unsigned) = nullptr;
  void *context = nullptr;
  uint64_t generation = 0;
  unsigned int active = 0;
  unsigned int pending = 0;
  bool stop = false;
  std::vector<std::thread> threads;
};

static void lupine_bulk_crew_main(lupine_bulk_crew *crew, unsigned lane) {
  uint64_t seen = 0;
  std::unique_lock<std::mutex> lock(crew->mutex);
  for (;;) {
    crew->start[lane - 1]->wait(lock, [&] {
      return crew->stop || (crew->generation != seen && lane < crew->active);
    });
    if (crew->stop) {
      return;
    }
    seen = crew->generation;
    auto work = crew->work;
    void *context = crew->context;
    lock.unlock();
    work(context, lane);
    lock.lock();
    if (--crew->pending == 0) {
      crew->done.notify_all();
    }
  }
}

void lupine_bulk_lanes_run(lupine_bulk_lanes *lanes, unsigned used,
                           void (*work)(void *, unsigned), void *context) {
  used = std::clamp(used, 1u, std::max(1u, lanes->count));
  if (lanes->count > 1 && lanes->crew == nullptr) {
    auto *crew = new lupine_bulk_crew();
    for (unsigned lane = 1; lane < lanes->count; ++lane) {
      crew->start.push_back(std::make_unique<std::condition_variable>());
    }
    for (unsigned lane = 1; lane < lanes->count; ++lane) {
      crew->threads.emplace_back(lupine_bulk_crew_main, crew, lane);
    }
    lanes->crew = crew;
  }
  if (lanes->crew != nullptr) {
    std::lock_guard<std::mutex> lock(lanes->crew->mutex);
    lanes->crew->work = work;
    lanes->crew->context = context;
    lanes->crew->active = used;
    lanes->crew->pending = used - 1;
    ++lanes->crew->generation;
    for (unsigned lane = 1; lane < used; ++lane) {
      lanes->crew->start[lane - 1]->notify_one();
    }
  }
  work(context, 0);
  if (lanes->crew != nullptr) {
    std::unique_lock<std::mutex> lock(lanes->crew->mutex);
    lanes->crew->done.wait(lock, [&] { return lanes->crew->pending == 0; });
  }
}

namespace {

void stop_bulk_crew(lupine_bulk_lanes &lanes) {
  lupine_bulk_crew *crew = lanes.crew;
  if (crew == nullptr) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(crew->mutex);
    crew->stop = true;
    for (auto &start : crew->start) {
      start->notify_all();
    }
  }
  for (auto &thread : crew->threads) {
    thread.join();
  }
  delete crew;
  lanes.crew = nullptr;
}

#ifndef _WIN32
// One raw bulk connection: the preamble names the session, then raw messages.
lupine_socket_t dial_raw_bulk_connection(const lupine_client_endpoint &endpoint,
                                         const std::string &preamble) {
  lupine_socket_t connfd =
      lupine_tcp_connect(endpoint.host.c_str(), endpoint.port.c_str(), 0);
  if (connfd == LUPINE_INVALID_SOCKET) {
    return LUPINE_INVALID_SOCKET;
  }
  size_t sent = 0;
  while (sent < preamble.size()) {
    struct iovec buffer = {const_cast<char *>(preamble.data()) + sent,
                           preamble.size() - sent};
    ssize_t n = lupine_socket_sendv(connfd, &buffer, 1);
    if (n < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (n <= 0) {
      lupine_socket_close(connfd);
      return LUPINE_INVALID_SOCKET;
    }
    sent += static_cast<size_t>(n);
  }
  int one = 1;
  (void)setsockopt(connfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  return connfd;
}
#endif

constexpr unsigned int kTransportCapacity = 16;
constexpr unsigned int kBoundedRetryCount = 5;
constexpr const char *kDefaultPort = "14833";

struct client_transport_state {
  lupine_client_transport_config config;
  pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t teardown_cv = PTHREAD_COND_INITIALIZER;
  std::array<conn_t, kTransportCapacity> connections = {};
  std::array<lupine_client_endpoint, kTransportCapacity> endpoints;
  std::array<lupine_bulk_lanes, kTransportCapacity> bulk = {};
  std::array<bool, kTransportCapacity> bulk_dialed = {};
  std::array<bool, kTransportCapacity> shared_dialed = {};
  std::array<std::thread, kTransportCapacity> checkpoint_threads;
  std::atomic<unsigned int> count{0};
  std::atomic<bool> shutting_down{false};
};

client_transport_state &transport() {
  static auto *state = new client_transport_state;
  return *state;
}

bool endpoint_has_invalid_scheme(const std::string &endpoint) {
  return endpoint.find("://") != std::string::npos ||
         endpoint.compare(0, 5, "http:") == 0 ||
         endpoint.compare(0, 6, "https:") == 0;
}

int parse_endpoints(const char *servers, bool strict,
                    std::vector<lupine_client_endpoint> *endpoints) {
  endpoints->clear();
  const std::string value(servers);
  size_t begin = 0;
  while (begin <= value.size()) {
    size_t comma = value.find(',', begin);
    std::string token = value.substr(begin, comma - begin);
    begin = comma == std::string::npos ? value.size() + 1 : comma + 1;
    if (strict && token.empty()) {
      continue;
    }

    lupine_client_endpoint endpoint;
    endpoint.entry = token;
    endpoint.port = kDefaultPort;
    // "<server>#<workload ID>": this server's connections name their own
    // workload instead of LUPINE_WORKLOAD_ID's, so one process can hold
    // several workloads (one GPU lease each) on the same gateway.
    size_t hash = token.find('#');
    if (hash != std::string::npos) {
      endpoint.workload_id = token.substr(hash + 1);
      token.erase(hash);
    }
    if (token.compare(0, 8, "https://") == 0) {
      endpoint.tls = true;
      endpoint.port = "443";
      token.erase(0, 8);
    } else if (token.compare(0, 7, "http://") == 0) {
      token.erase(0, 7);
    } else if (strict && endpoint_has_invalid_scheme(token)) {
      LUPINE_LOG_ERROR("Invalid LUPINE_SERVER URL scheme: " << token);
      continue;
    }

    // An IPv6 literal carries a port only in brackets: "[::1]:14833". A bare
    // one has too many colons for any of them to be the port separator.
    size_t colon;
    if (token.compare(0, 1, "[") == 0) {
      size_t close = token.find(']');
      endpoint.host = token.substr(1, close - 1);
      colon = token.find(':', close);
    } else {
      colon = token.find(':');
      if (colon != token.rfind(':')) {
        colon = std::string::npos;
      }
      endpoint.host = token.substr(0, colon);
    }
    if (colon != std::string::npos) {
      endpoint.port = token.substr(colon + 1);
    }
    if (strict && (endpoint.host.empty() || endpoint.port.empty())) {
      LUPINE_LOG_ERROR("Invalid LUPINE_SERVER endpoint");
      continue;
    }
    endpoint.label = endpoint.host;
    if (endpoint.port != kDefaultPort) {
      if (endpoint.host.find(':') != std::string::npos) {
        endpoint.label = "[" + endpoint.host + "]";
      }
      endpoint.label += ":" + endpoint.port;
    }
    endpoints->push_back(std::move(endpoint));
  }
  return endpoints->empty() ? -1 : 0;
}

#ifdef LUPINE_TLS_OPENSSL
SSL_CTX *client_tls_context() {
  static SSL_CTX *context = [] {
    SSL_CTX *created = SSL_CTX_new(TLS_client_method());
    if (created != nullptr) {
      SSL_CTX_set_min_proto_version(created, TLS1_2_VERSION);
      SSL_CTX_set_default_verify_paths(created);
#ifdef __APPLE__
      // Static OpenSSL's default CA path points into Homebrew. Use the OS
      // trust bundle unless the caller explicitly selected other CA paths.
      if (std::getenv("SSL_CERT_FILE") == nullptr &&
          std::getenv("SSL_CERT_DIR") == nullptr) {
        SSL_CTX_load_verify_locations(created, "/etc/ssl/cert.pem", nullptr);
      }
#endif
      SSL_CTX_set_verify(created, SSL_VERIFY_PEER, nullptr);
    }
    return created;
  }();
  return context;
}
#endif

using connect_headers_fn = int (*)(const char *,
                                   void (*)(void *, const char *, const char *),
                                   void *);

// Resolves LUPINE_CONNECTION_LIBRARY into *connect_headers. False when it
// names a library that cannot be loaded, so the client fails rather than
// connecting without it.
using servers_fn = const char *(*)();

bool load_connection_library(connect_headers_fn *connect_headers,
                             servers_fn *servers) {
  *connect_headers = nullptr;
  *servers = nullptr;
  const char *path = getenv("LUPINE_CONNECTION_LIBRARY");
  if (path == nullptr || path[0] == '\0') {
    return true;
  }
#ifdef _WIN32
  LUPINE_LOG_ERROR("LUPINE_CONNECTION_LIBRARY is not supported on Windows");
#else
  // Never unloaded: the library may still own state behind its connections.
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (library != nullptr) {
    // Optional: looked up first, so dlerror() describes the required hook.
    *servers = reinterpret_cast<servers_fn>(
        dlsym(library, "lupine_client_servers_v1"));
    *connect_headers = reinterpret_cast<connect_headers_fn>(
        dlsym(library, "lupine_client_connect_headers_v1"));
  }
  if (*connect_headers != nullptr) {
    return true;
  }
  const char *error = dlerror();
  LUPINE_LOG_ERROR("Cannot load LUPINE_CONNECTION_LIBRARY "
                   << path << ": " << (error != nullptr ? error : "unknown"));
#endif
  return false;
}

// The machine's boot session ID, which every process on it shares, in its
// containers too. Empty where there is none.
std::string boot_session_id() {
  char id[64] = {};
#ifdef __linux__
  if (FILE *file = fopen("/proc/sys/kernel/random/boot_id", "r")) {
    if (fgets(id, sizeof(id), file) == nullptr) {
      id[0] = '\0';
    }
    fclose(file);
  }
#elif defined(__APPLE__)
  size_t size = sizeof(id) - 1;
  if (sysctlbyname("kern.bootsessionuuid", id, &size, nullptr, 0) != 0) {
    id[0] = '\0';
  }
#endif
  id[strcspn(id, "\r\n")] = '\0';
  return id;
}

// id as a workload ID, or empty when it isn't one. It is sent as a header
// too, so beyond the metadata's rules it has no control characters and no
// surrounding blanks; source names it in the error.
std::string checked_workload_id(const char *id, const char *source) {
  if (id == nullptr || id[0] == '\0') {
    return {};
  }
  size_t size = strnlen(id, LUPINE_WORKLOAD_ID_MAX_BYTES + 1);
  bool valid =
      lupine_valid_workload_id(id, size) &&
      std::none_of(id, id + size,
                   [](unsigned char c) { return c < 0x20 || c == 0x7f; }) &&
      (size == 0 || (id[0] != ' ' && id[size - 1] != ' '));
  if (!valid) {
    LUPINE_LOG_ERROR("Ignoring invalid " << source
                                         << " (UTF-8, max 256 bytes)");
    return {};
  }
  return std::string(id, size);
}

int initialize_tls(conn_t *conn, const lupine_client_endpoint &endpoint) {
  if (!endpoint.tls) {
    return 0;
  }
#ifdef LUPINE_TLS_OPENSSL
  SSL_CTX *context = client_tls_context();
  SSL *session = context != nullptr ? SSL_new(context) : nullptr;
  if (session != nullptr &&
      SSL_set_tlsext_host_name(session, endpoint.host.c_str()) == 1 &&
      SSL_set1_host(session, endpoint.host.c_str()) == 1 &&
      SSL_set_fd(session, static_cast<int>(conn->connfd)) == 1 &&
      SSL_connect(session) == 1) {
    conn->tls_session = session;
    return 0;
  }
  if (session != nullptr) {
    SSL_free(session);
  }
  LUPINE_LOG_ERROR("TLS handshake with " << endpoint.host << " failed");
#else
  LUPINE_LOG_ERROR("LUPINE_SERVER entry "
                   << endpoint.host << ":" << endpoint.port
                   << " uses https:// but this client was built without TLS "
                      "support");
#endif
  return -1;
}

void free_tls(conn_t *conn) {
#ifdef LUPINE_TLS_OPENSSL
  if (conn->tls_session != nullptr) {
    SSL_free(static_cast<SSL *>(conn->tls_session));
    conn->tls_session = nullptr;
  }
#else
  (void)conn;
#endif
}

// Writes all of data to the connection, through its TLS session if any.
bool send_all(conn_t *conn, std::string data) {
  size_t offset = 0;
  while (offset < data.size()) {
    ssize_t written;
#ifdef LUPINE_TLS_OPENSSL
    if (conn->tls_session != nullptr) {
      written = SSL_write(static_cast<SSL *>(conn->tls_session),
                          data.data() + offset, data.size() - offset);
    } else
#endif
    {
      struct iovec chunk = {data.data() + offset, data.size() - offset};
      written = lupine_socket_sendv(conn->connfd, &chunk, 1);
    }
    if (written <= 0) {
      return false;
    }
    offset += static_cast<size_t>(written);
  }
  return true;
}

ssize_t receive_some(conn_t *conn, char *buffer, size_t size) {
#ifdef LUPINE_TLS_OPENSSL
  if (conn->tls_session != nullptr) {
    return SSL_read(static_cast<SSL *>(conn->tls_session), buffer,
                    static_cast<int>(size));
  }
#endif
  return lupine_socket_recv(conn->connfd, buffer, size);
}

// Reads an HTTP/1 response head a byte at a time, so that nothing after it is
// consumed: the HTTP/2 session follows on the same connection.
bool receive_head(conn_t *conn, std::string *head) {
  head->clear();
  while (head->size() < 4096) {
    char byte;
    if (receive_some(conn, &byte, 1) != 1) {
      return false;
    }
    head->push_back(byte);
    if (head->size() >= 4 &&
        head->compare(head->size() - 4, 4, "\r\n\r\n") == 0) {
      return true;
    }
  }
  return false;
}

// The value of a response head's field (name in lowercase), or empty.
std::string head_field(const std::string &head, const char *name) {
  std::string lower = head;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  const std::string key = std::string("\r\n") + name + ":";
  size_t begin = lower.find(key);
  if (begin == std::string::npos) {
    return {};
  }
  begin = head.find_first_not_of(" \t", begin + key.size());
  size_t end = head.find_last_not_of(" \t", head.find("\r\n", begin) - 1);
  return begin > end ? std::string() : head.substr(begin, end - begin + 1);
}

void add_connect_header(void *request, const char *name, const char *value) {
  // A header is one line: one that would break the request is left out.
  if (name != nullptr && value != nullptr && name[0] != '\0' &&
      strpbrk(name, ":\r\n") == nullptr && strpbrk(value, "\r\n") == nullptr) {
    *static_cast<std::string *>(request) +=
        std::string(name) + ": " + value + "\r\n";
  }
}

constexpr int kTunnelRedirect = 1;
constexpr unsigned int kMaxRedirects = 4;

// Sends the connection's CONNECT request, with its workload ID and the
// connection library's headers. 0 once the server accepts it, kTunnelRedirect
// with where the server sends it in *location, else -1.
int open_tunnel(conn_t *conn, const lupine_client_endpoint &endpoint,
                const std::string &headers, std::string *location) {
  const std::string authority = (endpoint.host.find(':') == std::string::npos
                                     ? endpoint.host
                                     : "[" + endpoint.host + "]") +
                                ":" + endpoint.port;
  std::string request =
      "CONNECT " + authority + " HTTP/1.1\r\nHost: " + authority + "\r\n";
  if (!endpoint.workload_id.empty()) {
    request += "x-lupine-workload-id: " + endpoint.workload_id + "\r\n";
  }
  std::string head;
  if (!send_all(conn, request + headers + "\r\n") ||
      !receive_head(conn, &head)) {
    return -1;
  }
  int status = head.compare(0, 7, "HTTP/1.") == 0 ? atoi(head.c_str() + 9) : 0;
  if (status >= 200 && status < 300) {
    return 0;
  }
  if (status == 307 || status == 308) {
    *location = head_field(head, "location");
    return kTunnelRedirect;
  }
  // A refusal's body says why.
  std::string reason(
      std::min<size_t>(
          strtoul(head_field(head, "content-length").c_str(), nullptr, 10),
          1024),
      '\0');
  size_t received = 0;
  for (ssize_t n = 1; received < reason.size() && n > 0; received += n) {
    n = std::max<ssize_t>(
        receive_some(conn, &reason[received], reason.size() - received), 0);
  }
  reason.resize(received);
  while (!reason.empty() && (reason.back() == '\n' || reason.back() == '\r')) {
    reason.pop_back();
  }
  LUPINE_LOG_ERROR(endpoint.label << " refused the connection: "
                                  << head.substr(0, head.find("\r\n"))
                                  << (reason.empty() ? "" : ": " + reason));
  return -1;
}

// Dials endpoint and secures the connection, then with a connection library
// opens its tunnel, following redirects. conn gets only the socket and TLS
// session, or neither if this fails. dialing is lupine_tcp_connect's.
bool open_connection(conn_t *conn, lupine_client_endpoint endpoint,
                     unsigned int retries,
                     const std::function<bool(lupine_socket_t)> &dialing) {
  for (unsigned int hop = 0;; ++hop) {
    std::string headers;
    if (endpoint.connect_headers != nullptr &&
        endpoint.connect_headers(endpoint.entry.c_str(), add_connect_header,
                                 &headers) != 0) {
      LUPINE_LOG_ERROR("LUPINE_CONNECTION_LIBRARY declined to connect to "
                       << endpoint.entry);
      return false;
    }
    conn->connfd = lupine_tcp_connect(endpoint.host.c_str(),
                                      endpoint.port.c_str(), retries, dialing);
    std::string location;
    int tunnel = -1;
    if (conn->connfd != LUPINE_INVALID_SOCKET &&
        initialize_tls(conn, endpoint) == 0) {
      tunnel = endpoint.connect_headers == nullptr
                   ? 0
                   : open_tunnel(conn, endpoint, headers, &location);
      if (tunnel == 0) {
        return true;
      }
    }
    free_tls(conn);
    if (conn->connfd != LUPINE_INVALID_SOCKET) {
      if (dialing) {
        dialing(LUPINE_INVALID_SOCKET);
      }
      lupine_socket_close(conn->connfd);
      conn->connfd = LUPINE_INVALID_SOCKET;
    }
    if (tunnel != kTunnelRedirect) {
      return false;
    }
    std::vector<lupine_client_endpoint> next;
    // Never from TLS to plaintext: the headers go wherever it leads.
    if (hop == kMaxRedirects ||
        parse_endpoints(location.c_str(), true, &next) < 0 ||
        next.size() != 1 || (endpoint.tls && !next[0].tls)) {
      LUPINE_LOG_ERROR(endpoint.label << " redirected the connection to \""
                                      << location
                                      << "\", which the client won't follow");
      return false;
    }
    LUPINE_LOG_DEBUG(endpoint.label << " redirected the connection to "
                                    << next[0].label);
    // The same connection, elsewhere: it keeps its workload and library.
    next[0].workload_id = endpoint.workload_id;
    next[0].connect_headers = endpoint.connect_headers;
    endpoint = std::move(next[0]);
  }
}

char receive_checkpoint_control(conn_t *conn, const std::string &checkpoint) {
  char command;
  std::string received;
  if (lupine_handoff_receive_control(conn, &command, &received) < 0 ||
      received != checkpoint) {
    return '\0';
  }
  return command;
}

bool checkpoint_handoff(conn_t *conn, const std::string &checkpoint) {
  if (lupine_handoff_pause_requests(conn) < 0 ||
      rpc_write_start_request(conn, LUPINE_HANDOFF_DRAIN_REQUEST) < 0 ||
      rpc_wait_for_response(conn) < 0) {
    return false;
  }
  int result = -1;
  if (rpc_read(conn, &result, sizeof(result)) < 0 || rpc_read_end(conn) < 0 ||
      result != 0 || lupine_handoff_send_control(conn, 'D', checkpoint) < 0) {
    return false;
  }

  return receive_checkpoint_control(conn, checkpoint) == 'X';
}

void checkpoint_connection(conn_t *conn) {
  auto &config = transport().config;
  char command;
  std::string checkpoint;
  while (lupine_handoff_receive_control(conn, &command, &checkpoint) == 0) {
    if (command != 'P' || checkpoint.empty()) {
      break;
    }
    if (config.checkpoint_begin != nullptr) {
      config.checkpoint_begin();
    }
    bool resumed = checkpoint_handoff(conn, checkpoint);
    if (resumed) {
      lupine_handoff_resume_requests(conn);
    } else {
      rpc_shutdown_transport_socket(conn);
    }
    if (config.checkpoint_end != nullptr) {
      config.checkpoint_end();
    }
    if (!resumed) {
      return;
    }
  }
  if (!conn->closed) {
    rpc_shutdown_transport_socket(conn);
  }
}

void reset_connection(conn_t *conn) {
  rpc_conn_destroy(conn);
  free_tls(conn);
  *conn = {};
  conn->connfd = LUPINE_INVALID_SOCKET;
}

// Dialed up front so a same-host server's lanes use shared memory throughout.
void attach_shm_lanes(client_transport_state &state, unsigned int index,
                      conn_t *conn) {
#ifdef __linux__
  if (state.shared_dialed[index]) {
    return;
  }
  state.shared_dialed[index] = true;
  int channel = lupine_shared_host_connect(rpc_http2_peer_shared_host(conn),
                                           rpc_http2_peer_bulk_token(conn));
  if (channel < 0) {
    return;
  }
  lupine_bulk_lanes &lanes = state.bulk[index];
  size_t bytes = lupine_shm_lanes_region_bytes();
  pthread_mutex_lock(&lanes.shared_mutex);
  lanes.shared_fd = channel;
  int fd = lupine_shared_host_fetch(channel, LUPINE_SHM_LANES_ADDRESS, bytes);
  if (fd == -2) {
    close(channel);
    lanes.shared_fd = LUPINE_INVALID_SOCKET;
  }
  pthread_mutex_unlock(&lanes.shared_mutex);
  if (fd >= 0) {
    if (lupine_shm_lanes_client_attach(conn, fd, bytes)) {
      LUPINE_TRACE_LOG("LUPINE RPC lanes to " << state.endpoints[index].label
                                              << " run in shared memory");
    }
    close(fd);
  }
#else
  (void)state, (void)index, (void)conn;
#endif
}

void drop_shared_host(client_transport_state &state, unsigned int index) {
#ifdef __linux__
  lupine_bulk_lanes &lanes = state.bulk[index];
  pthread_mutex_lock(&lanes.shared_mutex);
  if (lanes.shared_fd != LUPINE_INVALID_SOCKET) {
    close(lanes.shared_fd);
    lanes.shared_fd = LUPINE_INVALID_SOCKET;
  }
  pthread_mutex_unlock(&lanes.shared_mutex);
#endif
  state.shared_dialed[index] = false;
}

void *dispatch_connection(void *argument) {
  auto *conn = static_cast<conn_t *>(argument);
  auto &state = transport();
  if (state.config.dispatch != nullptr) {
    state.config.dispatch(conn);
  } else {
    while (!conn->closed && rpc_dispatch(conn, 1) >= 0 &&
           rpc_read_end(conn) >= 0) {
    }
  }
  lupine_client_transport_close_connection(conn);
  return nullptr;
}

int connect_endpoint(client_transport_state &state,
                     const lupine_client_endpoint &endpoint,
                     unsigned int index) {
  conn_t *conn = &state.connections[index];
  unsigned int min_slot = 0;
  // Start optimistic with this host's window. A peer that hosts a different one
  // says so in its response, and the retry below adopts it, so a matching pair
  // never spends an extra dial to learn what it already assumed.
  lupine_va_window window = lupine_va_local_window();
  *conn = {};
  unsigned int retries =
      state.config.dial_policy == lupine_client_dial_policy::bounded_retry
          ? kBoundedRetryCount
          : 0;
  conn_t dialed = {};
  if (!open_connection(&dialed, endpoint, retries, nullptr)) {
    LUPINE_LOG_ERROR("Connecting to " << endpoint.host << " port "
                                      << endpoint.port << " failed");
    return -1;
  }
  rpc_conn_init(conn, dialed.connfd, 0);
  conn->tls_session = dialed.tls_session;
  conn->workload_id = endpoint.workload_id;
  conn->logical_index = static_cast<int>(index);
  conn->w_offset = state.config.w_offset;
  bool first_handshake = true;
  for (;;) {
    unsigned int slot = min_slot;
    // A server that stated no window hosts no arena at all; the refusal below
    // reports that rather than spending a dial to be told the same thing.
    if (conn->w_offset != 0 && window.size != 0) {
      int reserve_result =
          lupine_va_reserve_client(conn, window, min_slot, &slot);
      if (reserve_result < 0) {
        LUPINE_LOG_ERROR("Reserving a virtual-address arena for "
                         << endpoint.host << " port " << endpoint.port
                         << " failed starting at slot " << min_slot);
        reset_connection(conn);
        return -1;
      }
    }
    int http2_result = first_handshake ? rpc_http2_client_init(conn)
                                       : rpc_http2_client_retry_handshake(conn);
    first_handshake = false;
    // No arena was requested, so client_init returned without waiting. Settle
    // the build check on this same connection rather than spending a dial.
    if (http2_result == 0 && conn->va_size == 0) {
      http2_result = rpc_http2_client_await_ready(conn);
    }
    if (http2_result == LUPINE_RPC_HTTP2_VA_CONFLICT && conn->va_size != 0) {
      // A refusal means either this slot is taken or the whole window was
      // wrong. The response carries the peer's window, so adopt it and start
      // over from its first slot; otherwise step to the next slot in the window
      // both ends already agree on.
      lupine_va_window stated = {};
      bool adopt = rpc_http2_peer_va_window(conn, &stated) &&
                   (stated.base != window.base || stated.size != window.size);
      lupine_va_release(conn);
      if (adopt) {
        LUPINE_LOG_DEBUG("LUPINE server at " << endpoint.host << " port "
                                             << endpoint.port
                                             << " hosts arenas elsewhere; "
                                                "retrying in its window");
        window = stated;
        min_slot = 0;
        continue;
      }
      if (slot + 1 < LUPINE_VA_ARENA_COUNT) {
        min_slot = slot + 1;
        continue;
      }
    }
    if (http2_result < 0) {
      LUPINE_LOG_ERROR("Completing the HTTP/2 handshake with "
                       << endpoint.host << " port " << endpoint.port
                       << " failed (result " << http2_result << ")");
      reset_connection(conn);
      return -1;
    }
    break;
  }

  state.endpoints[index] = endpoint;
  attach_shm_lanes(state, index, conn);
  if (state.config.connection_kind != nullptr &&
      lupine_report_client_metadata(conn, state.config.connection_kind) < 0) {
    LUPINE_LOG_ERROR("Reporting client metadata to "
                     << endpoint.host << " port " << endpoint.port
                     << " failed");
    drop_shared_host(state, index);
    reset_connection(conn);
    return -1;
  }
  if (state.config.connection_opened != nullptr) {
    state.config.connection_opened(conn);
  }
  if (pthread_create(&conn->read_thread, nullptr, dispatch_connection, conn) !=
      0) {
    LUPINE_LOG_ERROR("Starting the RPC dispatch thread for "
                     << endpoint.host << " port " << endpoint.port
                     << " failed");
    drop_shared_host(state, index);
    reset_connection(conn);
    return -1;
  }
  rpc_http2_client_start_heartbeat(conn);
  state.checkpoint_threads[index] = std::thread(checkpoint_connection, conn);
  return 0;
}

// One bulk connection: the preamble names the session, then an ordinary
// HTTP/2 handshake without an arena. No dispatch thread or heartbeat: the
// server never originates requests here and nothing waits for a response.
bool dial_bulk_connection(const lupine_client_endpoint &endpoint,
                          const std::string &preamble, unsigned int index,
                          conn_t **out, int32_t *stream) {
  lupine_socket_t connfd =
      lupine_tcp_connect(endpoint.host.c_str(), endpoint.port.c_str(), 0);
  if (connfd == LUPINE_INVALID_SOCKET) {
    return false;
  }
  size_t sent = 0;
  while (sent < preamble.size()) {
    struct iovec buffer = {const_cast<char *>(preamble.data()) + sent,
                           preamble.size() - sent};
    ssize_t n = lupine_socket_sendv(connfd, &buffer, 1);
    if (n < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (n <= 0) {
      lupine_socket_close(connfd);
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  auto *conn = new conn_t();
  rpc_conn_init(conn, connfd, 0);
  conn->logical_index = static_cast<int>(index);
  if (rpc_http2_client_init(conn) < 0 ||
      rpc_http2_client_await_ready(conn) != 0 ||
      (*stream = rpc_http2_lane_stream(conn, 0)) < 0) {
    rpc_conn_destroy(conn);
    delete conn;
    return false;
  }
  *out = conn;
  return true;
}

// One connection's window caps it at about window / RTT, and an unprivileged
// process cannot raise the system's limit on it, so a longer round trip takes
// more connections: the default 16 up to a 4 ms RTT, then one per 250 us.
long default_bulk_connections(const conn_t *conn) {
  long count = 16;
#ifdef __linux__
  struct tcp_info info = {};
  socklen_t size = sizeof(info);
  if (getsockopt(conn->connfd, IPPROTO_TCP, TCP_INFO, &info, &size) == 0) {
    count = std::max<long>(count, (info.tcpi_rtt + 249) / 250);
  }
#else
  (void)conn;
#endif
  return count;
}

void dial_bulk_lanes(client_transport_state &state, conn_t *conn,
                     unsigned int index) {
  const char *token = rpc_http2_peer_bulk_token(conn);
  const char *configured = getenv("LUPINE_BULK_CONNECTIONS");
  char *end = nullptr;
  long parsed =
      configured ? strtol(configured, &end, 10) : default_bulk_connections(conn);
  unsigned int count =
      configured && (end == configured || *end != '\0') ? 0
      : parsed <= 0
          ? 0
          : static_cast<unsigned int>(std::min(
                parsed, static_cast<long>(LUPINE_BULK_CONNECTIONS_MAX)));
  // Lanes dial the server directly, past any TLS front or connection library.
  if (token == nullptr || state.endpoints[index].tls ||
      state.endpoints[index].connect_headers != nullptr || count == 0) {
    return;
  }
  lupine_bulk_lanes &lanes = state.bulk[index];
#ifndef _WIN32
  if (rpc_http2_peer_bulk_raw(conn)) {
    std::string raw_preamble(LUPINE_BULK_RAW_PREAMBLE_MAGIC,
                             LUPINE_BULK_PREAMBLE_MAGIC_BYTES);
    raw_preamble += token;
    // The push receiver's connection is dialed with the lanes.
    std::array<std::thread, LUPINE_BULK_CONNECTIONS_MAX + 1> raw_dialers;
    std::array<lupine_socket_t, LUPINE_BULK_CONNECTIONS_MAX + 1> raw_fds;
    raw_fds.fill(LUPINE_INVALID_SOCKET);
    for (unsigned int i = 0; i <= count; ++i) {
      raw_dialers[i] = std::thread([&, i]() {
        raw_fds[i] =
            dial_raw_bulk_connection(state.endpoints[index], raw_preamble);
      });
    }
    for (unsigned int i = 0; i <= count; ++i) {
      raw_dialers[i].join();
    }
    pthread_mutex_lock(&lanes.mutex);
    lanes.raw = true;
    lanes.push_fd = raw_fds[count];
    for (unsigned int i = 0; i < count; ++i) {
      if (raw_fds[i] != LUPINE_INVALID_SOCKET) {
        lanes.fd[lanes.count++] = raw_fds[i];
      }
    }
    if (lanes.failed || conn->closed || state.shutting_down) {
      lanes.failed = true;
      for (unsigned int b = 0; b < lanes.count; ++b) {
        shutdown(lanes.fd[b], SHUT_RDWR);
      }
    }
    bool empty = lanes.count == 0;
    pthread_mutex_unlock(&lanes.mutex);
    if (empty) {
      LUPINE_LOG_DEBUG("No bulk connections to " << state.endpoints[index].label
                                                 << "; large copies stay on "
                                                    "the session connection");
    }
    return;
  }
#endif
  std::string preamble(LUPINE_BULK_PREAMBLE_MAGIC,
                       LUPINE_BULK_PREAMBLE_MAGIC_BYTES);
  preamble += token;
  std::array<std::thread, LUPINE_BULK_CONNECTIONS_MAX> dialers;
  std::array<bool, LUPINE_BULK_CONNECTIONS_MAX> dialed = {};
  std::array<conn_t *, LUPINE_BULK_CONNECTIONS_MAX> dialed_conn = {};
  std::array<int32_t, LUPINE_BULK_CONNECTIONS_MAX> dialed_stream = {};
  for (unsigned int i = 0; i < count; ++i) {
    dialers[i] = std::thread([&, i]() {
      dialed[i] = dial_bulk_connection(state.endpoints[index], preamble, index,
                                       &dialed_conn[i], &dialed_stream[i]);
    });
  }
  for (unsigned int i = 0; i < count; ++i) {
    dialers[i].join();
  }
  // A partial pool still stripes; the lanes that failed are simply absent.
  pthread_mutex_lock(&lanes.mutex);
  for (unsigned int i = 0; i < count; ++i) {
    if (dialed[i]) {
      lanes.conn[lanes.count] = dialed_conn[i];
      lanes.stream[lanes.count] = dialed_stream[i];
      ++lanes.count;
    }
  }
  if (lanes.failed || conn->closed || state.shutting_down) {
    lanes.failed = true;
    for (unsigned int b = 0; b < lanes.count; ++b) {
      rpc_shutdown_transport_socket(lanes.conn[b]);
    }
  }
  bool empty = lanes.count == 0;
  pthread_mutex_unlock(&lanes.mutex);
  if (empty) {
    LUPINE_LOG_DEBUG("No bulk connections to " << state.endpoints[index].label
                                               << "; large copies stay on the "
                                                  "session connection");
  }
}

void close_opened_locked(client_transport_state &state, unsigned int count);

} // namespace

lupine_bulk_lanes *lupine_client_transport_bulk_lanes(conn_t *conn) {
  if (conn == nullptr || conn->logical_index < 0 ||
      static_cast<unsigned int>(conn->logical_index) >= kTransportCapacity) {
    return nullptr;
  }
  auto &state = transport();
  if (pthread_mutex_lock(&state.mutex) != 0) {
    return nullptr;
  }
  auto index = static_cast<unsigned int>(conn->logical_index);
  if (index >= state.count || conn != &state.connections[index]) {
    pthread_mutex_unlock(&state.mutex);
    return nullptr;
  }
  if (!state.bulk_dialed[index] && !state.shutting_down) {
    state.bulk_dialed[index] = true;
    dial_bulk_lanes(state, conn, index);
  }
  lupine_bulk_lanes *lanes = &state.bulk[index];
  pthread_mutex_unlock(&state.mutex);
  // A copy holding them may be waiting for a host function whose flush asks
  // for them here, so a busy pool is returned without waiting: it was usable
  // when that copy took it.
  if (pthread_mutex_trylock(&lanes->mutex) != 0) {
    return lanes;
  }
  bool usable = lanes->count != 0 && !lanes->failed;
  pthread_mutex_unlock(&lanes->mutex);
  return usable ? lanes : nullptr;
}

int lupine_client_transport_open(const lupine_client_transport_config &config,
                                 const char *servers) {
  auto &state = transport();
  // Every call checks this; once open, the mutex would only confirm it.
  if (state.count.load(std::memory_order_acquire) != 0 &&
      !state.shutting_down.load(std::memory_order_acquire)) {
    return 0;
  }
  if (pthread_mutex_lock(&state.mutex) != 0) {
    return -1;
  }
  while (state.shutting_down) {
    pthread_cond_wait(&state.teardown_cv, &state.mutex);
  }
  if (state.count != 0) {
    pthread_mutex_unlock(&state.mutex);
    return 0;
  }
  if (servers == nullptr) {
    servers = getenv("LUPINE_SERVER");
  }
  connect_headers_fn connect_headers = nullptr;
  servers_fn library_servers = nullptr;
  if (!load_connection_library(&connect_headers, &library_servers)) {
    pthread_mutex_unlock(&state.mutex);
    return -1;
  }
  // Without LUPINE_SERVER, the connection library may name the servers.
  if (servers == nullptr && library_servers != nullptr) {
    servers = library_servers();
  }
  if (servers == nullptr) {
    if (config.log_missing_server) {
      LUPINE_LOG_ERROR("LUPINE_SERVER environment variable not set");
    }
    pthread_mutex_unlock(&state.mutex);
    return -1;
  }

  std::vector<lupine_client_endpoint> endpoints;
  if (parse_endpoints(servers, config.strict_endpoints, &endpoints) < 0) {
    pthread_mutex_unlock(&state.mutex);
    return -1;
  }
  // LUPINE_WORKLOAD_ID, else the machine's boot session ID: by default, every
  // process on a machine identifies its connections alike.
  std::string workload_id =
      checked_workload_id(getenv("LUPINE_WORKLOAD_ID"), "LUPINE_WORKLOAD_ID");
  if (workload_id.empty()) {
    workload_id =
        checked_workload_id(boot_session_id().c_str(), "the boot session ID");
  }
  // An entry whose own workload ID is invalid is dropped rather than given the
  // shared one, which would put it on another entry's GPU.
  std::vector<lupine_client_endpoint> named;
  for (auto &endpoint : endpoints) {
    endpoint.connect_headers = connect_headers;
    if (endpoint.workload_id.empty()) {
      endpoint.workload_id = workload_id;
    } else if ((endpoint.workload_id = checked_workload_id(
                    endpoint.workload_id.c_str(),
                    "LUPINE_SERVER entry's workload ID"))
                   .empty()) {
      continue;
    }
    named.push_back(std::move(endpoint));
  }
  endpoints = std::move(named);
  if (endpoints.empty()) {
    pthread_mutex_unlock(&state.mutex);
    return -1;
  }
  state.config = config;
  unsigned int opened = 0;
  for (const auto &endpoint : endpoints) {
    if (opened == kTransportCapacity) {
      LUPINE_LOG_ERROR("Too many LUPINE_SERVER entries; ignoring the rest");
      break;
    }
    if (connect_endpoint(state, endpoint, opened) == 0) {
      ++opened;
    } else if (config.strict_endpoints) {
      close_opened_locked(state, opened);
      return -1;
    }
  }
  if (opened == 0) {
    state.config = {};
    pthread_mutex_unlock(&state.mutex);
    return -1;
  }
  state.count = opened;
  pthread_mutex_unlock(&state.mutex);
  return 0;
}

bool lupine_client_transport_shared_host(conn_t *conn) {
#ifdef __linux__
  if (conn == nullptr || conn->logical_index < 0 ||
      static_cast<unsigned int>(conn->logical_index) >= kTransportCapacity) {
    return false;
  }
  auto &state = transport();
  if (pthread_mutex_lock(&state.mutex) != 0) {
    return false;
  }
  auto index = static_cast<unsigned int>(conn->logical_index);
  if (index >= state.count || conn != &state.connections[index]) {
    pthread_mutex_unlock(&state.mutex);
    return false;
  }
  lupine_bulk_lanes &lanes = state.bulk[index];
  if (!state.shared_dialed[index] && !state.shutting_down) {
    state.shared_dialed[index] = true;
    int channel = lupine_shared_host_connect(rpc_http2_peer_shared_host(conn),
                                             rpc_http2_peer_bulk_token(conn));
    if (channel >= 0) {
      pthread_mutex_lock(&lanes.shared_mutex);
      lanes.shared_fd = channel;
      pthread_mutex_unlock(&lanes.shared_mutex);
      LUPINE_TRACE_LOG("LUPINE page-locked memory is shared with "
                       << state.endpoints[index].label);
    }
  }
  pthread_mutex_lock(&lanes.shared_mutex);
  bool up = lanes.shared_fd != LUPINE_INVALID_SOCKET;
  pthread_mutex_unlock(&lanes.shared_mutex);
  pthread_mutex_unlock(&state.mutex);
  return up;
#else
  (void)conn;
  return false;
#endif
}

int lupine_client_transport_shared_host_fd(conn_t *conn, uintptr_t address,
                                           size_t bytes) {
#ifdef __linux__
  if (conn == nullptr || conn->logical_index < 0 ||
      static_cast<unsigned int>(conn->logical_index) >= kTransportCapacity) {
    return -1;
  }
  auto &state = transport();
  auto index = static_cast<unsigned int>(conn->logical_index);
  if (conn != &state.connections[index]) {
    return -1;
  }
  lupine_bulk_lanes &lanes = state.bulk[index];
  pthread_mutex_lock(&lanes.shared_mutex);
  int fd = -1;
  if (lanes.shared_fd != LUPINE_INVALID_SOCKET) {
    fd = lupine_shared_host_fetch(lanes.shared_fd, address, bytes);
    // A failed exchange leaves requests and answers out of step.
    if (fd == -2) {
      close(lanes.shared_fd);
      lanes.shared_fd = LUPINE_INVALID_SOCKET;
      fd = -1;
    }
  }
  pthread_mutex_unlock(&lanes.shared_mutex);
  return fd;
#else
  (void)conn;
  (void)address;
  (void)bytes;
  return -1;
#endif
}

static void close_shared_host_channel(lupine_bulk_lanes &lanes) {
#ifndef _WIN32
  pthread_mutex_lock(&lanes.shared_mutex);
  if (lanes.shared_fd != LUPINE_INVALID_SOCKET) {
    close(lanes.shared_fd);
    lanes.shared_fd = LUPINE_INVALID_SOCKET;
  }
  pthread_mutex_unlock(&lanes.shared_mutex);
#else
  (void)lanes;
#endif
}

void lupine_client_transport_shutdown_bulk(conn_t *conn) {
  if (conn == nullptr || conn->logical_index < 0) {
    return;
  }
  auto &state = transport();
  auto index = static_cast<unsigned int>(conn->logical_index);
  if (index >= kTransportCapacity || conn != &state.connections[index]) {
    return;
  }
  lupine_bulk_lanes &lanes = state.bulk[index];
  close_shared_host_channel(lanes);
  if (pthread_mutex_lock(&lanes.mutex) != 0) {
    return;
  }
  lanes.failed = true;
  for (unsigned int b = 0; b < lanes.count; ++b) {
#ifndef _WIN32
    if (lanes.raw) {
      shutdown(lanes.fd[b], SHUT_RDWR);
      continue;
    }
#endif
    rpc_shutdown_transport_socket(lanes.conn[b]);
  }
#ifndef _WIN32
  if (lanes.push_fd != LUPINE_INVALID_SOCKET) {
    shutdown(lanes.push_fd, SHUT_RDWR);
  }
#endif
  pthread_mutex_unlock(&lanes.mutex);
}

void lupine_client_transport_close_connection(conn_t *conn) {
  if (conn == nullptr) {
    return;
  }
  auto &state = transport();
  if (state.config.connection_closed != nullptr) {
    state.config.connection_closed(conn);
  }
  lupine_client_transport_shutdown_bulk(conn);
  rpc_shutdown_transport_socket(conn);
}

namespace {

void close_opened_locked(client_transport_state &state, unsigned int count) {
  state.shutting_down = true;
  state.count = 0;
  for (unsigned int i = 0; i < count; ++i) {
    lupine_client_transport_close_connection(&state.connections[i]);
  }
  pthread_mutex_unlock(&state.mutex);

  for (unsigned int i = 0; i < count; ++i) {
    conn_t *conn = &state.connections[i];
    if (state.checkpoint_threads[i].joinable()) {
      state.checkpoint_threads[i].join();
    }
    if (conn->read_thread != 0) {
      pthread_join(conn->read_thread, nullptr);
      conn->read_thread = 0;
    }
    lupine_bulk_lanes &lanes = state.bulk[i];
    pthread_mutex_lock(&lanes.mutex);
    stop_bulk_crew(lanes);
    for (unsigned int b = 0; b < lanes.count; ++b) {
      if (lanes.raw) {
        lupine_socket_close(lanes.fd[b]);
        continue;
      }
      rpc_conn_destroy(lanes.conn[b]);
      delete lanes.conn[b];
      lanes.conn[b] = nullptr;
      lanes.stream[b] = 0;
    }
    if (lanes.push_fd != LUPINE_INVALID_SOCKET) {
      lupine_socket_close(lanes.push_fd);
      lanes.push_fd = LUPINE_INVALID_SOCKET;
    }
    lanes.count = 0;
    lanes.failed = false;
    lanes.raw = false;
    pthread_mutex_unlock(&lanes.mutex);
    close_shared_host_channel(lanes);
    state.bulk_dialed[i] = false;
    state.shared_dialed[i] = false;
    reset_connection(conn);
    state.endpoints[i] = {};
  }

  if (pthread_mutex_lock(&state.mutex) == 0) {
    state.config = {};
    state.shutting_down = false;
    pthread_cond_broadcast(&state.teardown_cv);
    pthread_mutex_unlock(&state.mutex);
  }
}

} // namespace

void lupine_client_transport_close() {
  auto &state = transport();
  if (pthread_mutex_lock(&state.mutex) != 0) {
    return;
  }
  if (state.shutting_down) {
    pthread_mutex_unlock(&state.mutex);
    return;
  }
  close_opened_locked(state, state.count);
}

unsigned int lupine_client_transport_size() { return transport().count; }

conn_t *lupine_client_transport_connection(unsigned int index) {
  auto &state = transport();
  return index < state.count ? &state.connections[index] : nullptr;
}

const lupine_client_endpoint *
lupine_client_transport_endpoint(unsigned int index) {
  auto &state = transport();
  return index < state.count ? &state.endpoints[index] : nullptr;
}

void lupine_client_transport_retire_lane(uint64_t lane_id) {
  auto &state = transport();
  if (pthread_mutex_lock(&state.mutex) != 0) {
    return;
  }
  std::array<conn_t *, kTransportCapacity> active = {};
  unsigned int count = 0;
  if (!state.shutting_down) {
    for (unsigned int i = 0; i < state.count; ++i) {
      if (!state.connections[i].closed) {
        active[count++] = &state.connections[i];
      }
    }
  }
  pthread_mutex_unlock(&state.mutex);

  for (unsigned int i = 0; i < count; ++i) {
    rpc_write_lane_termination(active[i], lane_id);
  }
}

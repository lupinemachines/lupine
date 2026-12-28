// Protocol dispatch for the server's single listening port. Lupine clients
// speak prior-knowledge HTTP/2 and always open with the fixed 24-byte client
// preface, so the first bytes of a connection identify the protocol without
// consuming anything. Everything else on the port is treated as one plain
// HTTP/1.x request so that curl, load balancer health checks, and future
// HTTP/1.1-only consumers such as Prometheus can share the RPC port. The
// RPC/non-RPC split is decided by the request route, not the HTTP version:
// this file only detects the framing.
//
// Protocol detection blocks until enough bytes arrive to classify the
// connection. Once classified as HTTP/1.x, reads and writes use a short
// application deadline so a stalled scrape only occupies its own child briefly.

#include "dispatch.h"

#include <chrono>
#include <cstring>
#include <string>
#include <thread>

#include "lupine_log.h"

namespace {

constexpr char kH2Preface[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
constexpr size_t kH2PrefaceLength = sizeof(kH2Preface) - 1;
constexpr size_t kMaxHttp1RequestBytes = 8192;
constexpr auto kPrefaceTimeout = std::chrono::seconds(5);

// Waits until `fd` is readable, the peer closes, or `timeout_ms` elapses.
// Returns >0 when ready, 0 on timeout, and <0 on poll error.
int wait_for_preface(lupine_socket_t fd, int timeout_ms, bool *peer_closed) {
  *peer_closed = false;
#ifdef _WIN32
  WSAPOLLFD pfd = {};
  pfd.fd = fd;
  pfd.events = POLLRDNORM;
  int rc = WSAPoll(&pfd, 1, timeout_ms);
  if (rc > 0) {
    *peer_closed = (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0;
  }
  return rc;
#else
  pollfd pfd = {};
  pfd.fd = fd;
#ifdef POLLRDHUP
  pfd.events = POLLIN | POLLRDHUP;
#else
  pfd.events = POLLIN;
#endif
  int rc;
  do {
    rc = poll(&pfd, 1, timeout_ms);
  } while (rc < 0 && errno == EINTR);
  if (rc > 0) {
    short closed_mask = POLLHUP | POLLERR | POLLNVAL;
#ifdef POLLRDHUP
    closed_mask |= POLLRDHUP;
#endif
    *peer_closed = (pfd.revents & closed_mask) != 0;
  }
  return rc;
#endif
}

ssize_t peek_bytes(lupine_socket_t fd, unsigned char *data, size_t size) {
#ifdef _WIN32
  return recv(fd, reinterpret_cast<char *>(data), static_cast<int>(size),
              MSG_PEEK);
#else
  return recv(fd, data, size, MSG_PEEK);
#endif
}

bool send_all(lupine_socket_t fd, const char *data, size_t size) {
  size_t offset = 0;
  while (offset < size) {
    struct iovec buffer = {const_cast<char *>(data) + offset, size - offset};
    ssize_t sent = lupine_socket_sendv(fd, &buffer, 1);
    if (sent <= 0) {
      return false;
    }
    offset += static_cast<size_t>(sent);
  }
  return true;
}

bool send_all(lupine_socket_t fd, const std::string &data) {
  return send_all(fd, data.data(), data.size());
}

std::string http1_response(int status, const char *reason,
                           const std::string &body, bool include_body,
                           const rpc_http2_server_metadata *metadata,
                           const char *content_type = "text/plain") {
  std::string response =
      "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
  if (metadata != nullptr && metadata->backend_version != nullptr &&
      metadata->backend_version[0] != '\0') {
    // Same header the HTTP/2 version probe answers with, so an HTTP/1.1
    // client learns the backend version the same way.
    response += "x-lupine-cuda-version: ";
    response += metadata->backend_version;
    response += "\r\n";
  }
  response += "content-type: ";
  response += content_type;
  response += "\r\ncontent-length: " + std::to_string(body.size()) + "\r\n";
  response += "connection: close\r\n\r\n";
  if (include_body) {
    response += body;
  }
  return response;
}

void set_http_timeout(lupine_socket_t fd) {
#ifdef _WIN32
  DWORD timeout = 2000;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO,
             reinterpret_cast<const char *>(&timeout), sizeof(timeout));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO,
             reinterpret_cast<const char *>(&timeout), sizeof(timeout));
#else
  timeval timeout = {2, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#endif
}

int serve_http1(lupine_socket_t fd, const rpc_http2_server_metadata *metadata,
                lupine_metrics_handler metrics) {
  set_http_timeout(fd);
  std::string request;
  while (request.find("\r\n\r\n") == std::string::npos) {
    if (request.size() >= kMaxHttp1RequestBytes) {
      return -1;
    }
    char chunk[1024];
    ssize_t received = lupine_socket_recv(fd, chunk, sizeof(chunk));
    if (received < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (received <= 0) {
      return -1;
    }
    request.append(chunk, static_cast<size_t>(received));
  }

  std::string line = request.substr(0, request.find("\r\n"));
  size_t method_end = line.find(' ');
  size_t path_end = method_end == std::string::npos
                        ? std::string::npos
                        : line.find(' ', method_end + 1);
  if (path_end == std::string::npos) {
    send_all(fd, http1_response(400, "Bad Request", "bad request\n", true,
                                metadata));
    return 1;
  }
  std::string method = line.substr(0, method_end);
  std::string path = line.substr(method_end + 1, path_end - method_end - 1);
  LUPINE_LOG_DEBUG("HTTP/1.1 " << method << " " << path);

  bool head = method == "HEAD";
  if (path == "/" && (head || method == "GET")) {
    send_all(fd, http1_response(200, "OK", "lupine\n", !head, metadata));
  } else if (metrics != nullptr && method == "GET" &&
             (path == "/metrics" || path.rfind("/metrics?", 0) == 0)) {
    send_all(fd, http1_response(200, "OK", metrics(), true, metadata,
                                "text/plain; version=0.0.4; charset=utf-8"));
  } else {
    send_all(fd,
             http1_response(404, "Not Found", "not found\n", !head, metadata));
  }
  return 1;
}

} // namespace

int lupine_h2_preface_check(const unsigned char *data, size_t len) {
  size_t compare = len < kH2PrefaceLength ? len : kH2PrefaceLength;
  if (memcmp(data, kH2Preface, compare) != 0) {
    return -1;
  }
  return len >= kH2PrefaceLength ? 1 : 0;
}

int lupine_connection_dispatch(lupine_socket_t connfd,
                               const rpc_http2_server_metadata *metadata,
                               lupine_metrics_handler metrics) {
  const auto deadline = std::chrono::steady_clock::now() + kPrefaceTimeout;
  for (;;) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return -1;
    }
    auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count();
    bool peer_closed = false;
    int ready = wait_for_preface(
        connfd, remaining_ms > 0 ? static_cast<int>(remaining_ms) : 1,
        &peer_closed);
    if (ready <= 0) {
      return -1;
    }
    unsigned char data[kH2PrefaceLength];
    ssize_t received = peek_bytes(connfd, data, sizeof(data));
    if (received < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (received <= 0) {
      return -1;
    }
    int verdict = lupine_h2_preface_check(data, static_cast<size_t>(received));
    if (verdict > 0) {
      return 0;
    }
    if (verdict < 0) {
      return serve_http1(connfd, metadata, metrics);
    }
    // A partial preface cannot complete after the peer closes its write side;
    // re-peek once in case the final bytes arrived ahead of FIN.
    if (peer_closed) {
      received = peek_bytes(connfd, data, sizeof(data));
      if (received > 0 &&
          lupine_h2_preface_check(data, static_cast<size_t>(received)) > 0) {
        return 0;
      }
      return -1;
    }
    // A preface prefix shorter than 24 bytes: the bytes stay queued because
    // of MSG_PEEK, so another poll/peek returns immediately. Sleep instead of
    // spinning while the remainder is in flight.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

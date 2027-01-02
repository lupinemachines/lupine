// Covers the single-port protocol dispatch: an HTTP/2 preface must reach the
// RPC path with nothing consumed, and anything else must be answered as one
// HTTP/1.x request. Uses loopback TCP via test_platform.h so it runs on every
// shipped platform, including Windows.

#include "dispatch.h"
#include "test_platform.h"

#include <chrono>
#include <cstring>
#include <future>
#include <stdio.h>
#include <string>
#include <thread>

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  printf("%-5s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) {
    ++failures;
  }
}

constexpr char kPreface[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
constexpr size_t kPrefaceLength = sizeof(kPreface) - 1;
const rpc_http2_server_metadata kMetadata = {"13.0-test"};

std::string test_metrics() { return "test_metric 1\n"; }

bool send_all(lupine_socket_t fd, const void *data, size_t size) {
  size_t offset = 0;
  while (offset < size) {
    struct iovec iov = {const_cast<char *>(static_cast<const char *>(data)) +
                            offset,
                        size - offset};
    ssize_t sent = lupine_socket_sendv(fd, &iov, 1);
    if (sent <= 0) {
      return false;
    }
    offset += static_cast<size_t>(sent);
  }
  return true;
}

std::string read_response(lupine_socket_t fd) {
  std::string response;
  char chunk[1024];
  for (;;) {
    ssize_t received = lupine_socket_recv(fd, chunk, sizeof(chunk));
    if (received <= 0) {
      break;
    }
    response.append(chunk, static_cast<size_t>(received));
  }
  return response;
}

void test_preface_check() {
  const unsigned char *preface =
      reinterpret_cast<const unsigned char *>(kPreface);
  check(lupine_h2_preface_check(preface, kPrefaceLength) == 1,
        "complete preface matches");
  check(lupine_h2_preface_check(preface, 10) == 0,
        "preface prefix is undecided");
  check(lupine_h2_preface_check(
            reinterpret_cast<const unsigned char *>("GET / HTTP/1.1"), 14) ==
            -1,
        "http/1.1 request line is rejected");
  check(lupine_h2_preface_check(
            reinterpret_cast<const unsigned char *>("POST / HTTP/1.1"), 15) ==
            -1,
        "POST diverges from PRI before the preface completes");
}

void test_preface_reaches_rpc_with_nothing_consumed() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  std::string sent = std::string(kPreface) + "SETTINGS-bytes";
  check(send_all(fds[1], sent.data(), sent.size()), "client writes preface");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 0,
        "preface dispatches to rpc");
  char data[64] = {};
  size_t total = 0;
  while (total < sent.size()) {
    ssize_t received =
        lupine_socket_recv(fds[0], data + total, sent.size() - total);
    if (received <= 0) {
      break;
    }
    total += static_cast<size_t>(received);
  }
  check(total == sent.size() && memcmp(data, sent.data(), sent.size()) == 0,
        "dispatch consumed nothing");
  lupine_socket_close(fds[0]);
  lupine_socket_close(fds[1]);
}

void test_split_preface_still_dispatches_to_rpc() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  bool sent = false;
  std::thread client([&]() {
    sent = send_all(fds[1], kPreface, 9);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sent = send_all(fds[1], kPreface + 9, kPrefaceLength - 9) && sent;
  });
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 0,
        "split preface dispatches to rpc");
  client.join();
  check(sent, "client writes split preface");
  lupine_socket_close(fds[0]);
  lupine_socket_close(fds[1]);
}

void test_truncated_preface_close_fails_promptly() {
  for (bool abortive : {false, true}) {
    lupine_socket_t fds[2];
    if (!lupine_test_connected_pair(fds)) {
      check(false, "connected socket pair");
      return;
    }
    check(send_all(fds[1], kPreface, 10), "client writes truncated preface");
    if (abortive) {
      struct linger lg = {};
      lg.l_onoff = 1;
      lg.l_linger = 0;
      (void)setsockopt(fds[1], SOL_SOCKET, SO_LINGER,
                       reinterpret_cast<const char *>(&lg), sizeof(lg));
    } else {
      (void)shutdown(fds[1], LUPINE_TEST_SHUT_WR);
    }
    lupine_socket_close(fds[1]);
    auto result = std::async(std::launch::async, [&]() {
      return lupine_connection_dispatch(fds[0], &kMetadata);
    });
    // Platforms with POLLRDHUP or WSAPoll POLLHUP detect FIN immediately, well
    // before the 2s partial-preface deadline.
#if defined(__linux__) || defined(_WIN32)
    constexpr auto kLimit = std::chrono::milliseconds(1000);
#else
    constexpr auto kLimit = std::chrono::seconds(5);
#endif
    if (result.wait_for(kLimit) != std::future_status::ready) {
      check(false, abortive ? "truncated preface with RST timed out"
                            : "truncated preface with FIN timed out");
      std::exit(1);
    }
    check(result.get() == -1,
          abortive ? "truncated preface with RST fails dispatch"
                   : "truncated preface with FIN fails dispatch");
    lupine_socket_close(fds[0]);
  }
}

void test_http1_get_root() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  const char request[] = "GET / HTTP/1.1\r\nhost: lupine\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 1,
        "http/1.1 request is served here");
  lupine_socket_close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0, "GET / returns 200");
  check(response.find("x-lupine-cuda-version: 13.0-test\r\n") !=
            std::string::npos,
        "GET / reports the backend version");
  check(response.find("\r\n\r\nlupine\n") != std::string::npos,
        "GET / has a body");
  lupine_socket_close(fds[1]);
}

void test_http1_head_root_has_no_body() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  const char request[] = "HEAD / HTTP/1.1\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 1,
        "HEAD / is served here");
  lupine_socket_close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0, "HEAD / returns 200");
  check(response.find("\r\n\r\n") == response.size() - 4, "HEAD / has no body");
  lupine_socket_close(fds[1]);
}

void test_http1_unknown_path_is_404() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  const char request[] = "GET /metrics HTTP/1.1\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 1,
        "unknown path is served here");
  lupine_socket_close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 404 Not Found\r\n", 0) == 0,
        "unknown path returns 404");
  lupine_socket_close(fds[1]);
}

void test_http1_metrics_handler() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  const char request[] = "GET /metrics?source=test HTTP/1.1\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata, test_metrics) == 1,
        "metrics request is served here");
  lupine_socket_close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0,
        "GET /metrics returns 200");
  check(
      response.find("content-type: text/plain; version=0.0.4; charset=utf-8") !=
          std::string::npos,
      "GET /metrics has Prometheus content type");
  check(response.find("\r\n\r\ntest_metric 1\n") != std::string::npos,
        "GET /metrics has metrics body");
  lupine_socket_close(fds[1]);
}

void test_closed_peer_fails_dispatch() {
  lupine_socket_t fds[2];
  if (!lupine_test_connected_pair(fds)) {
    check(false, "connected socket pair");
    return;
  }
  lupine_socket_close(fds[1]);
  check(lupine_connection_dispatch(fds[0], &kMetadata) == -1,
        "closed peer fails dispatch");
  lupine_socket_close(fds[0]);
}

} // namespace

int main() {
  test_preface_check();
  test_preface_reaches_rpc_with_nothing_consumed();
  test_split_preface_still_dispatches_to_rpc();
  test_truncated_preface_close_fails_promptly();
  test_http1_get_root();
  test_http1_head_root_has_no_body();
  test_http1_unknown_path_is_404();
  test_http1_metrics_handler();
  test_closed_peer_fails_dispatch();
  printf("\ndispatch_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

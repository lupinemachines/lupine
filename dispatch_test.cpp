// Covers the single-port protocol dispatch: an HTTP/2 preface must reach the
// RPC path with nothing consumed, a client loader's bootstrap connection must
// be answered and then reach it, and anything else must be answered as one
// HTTP/1.x request. Uses socketpair(), so this test is Unix-only like h2_test.

#include "bootstrap.h"
#include "client_bundle.h"
#include "dispatch.h"

#include <algorithm>
#include <cstring>
#include <stdio.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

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
// An empty SETTINGS frame, which every client sends after its preface.
constexpr char kEmptySettings[] = "\0\0\0\x04\0\0\0\0\0";
constexpr size_t kEmptySettingsLength = sizeof(kEmptySettings) - 1;
const rpc_http2_server_metadata kMetadata = {"13.0-test", nullptr};

std::string test_metrics() { return "test_metric 1\n"; }

bool send_all(int fd, const void *data, size_t size) {
  return write(fd, data, size) == static_cast<ssize_t>(size);
}

bool make_pair(int fds[2]) {
  return socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0;
}

std::string read_response(int fd) {
  std::string response;
  char chunk[1024];
  for (;;) {
    ssize_t received = read(fd, chunk, sizeof(chunk));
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
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  std::string sent = std::string(kPreface) + "SETTINGS-bytes";
  check(write(fds[1], sent.data(), sent.size()) ==
            static_cast<ssize_t>(sent.size()),
        "client writes preface");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 0,
        "preface dispatches to rpc");
  char data[64] = {};
  ssize_t received = read(fds[0], data, sent.size());
  check(received == static_cast<ssize_t>(sent.size()) &&
            memcmp(data, sent.data(), sent.size()) == 0,
        "dispatch consumed nothing");
  close(fds[0]);
  close(fds[1]);
}

void test_split_preface_still_dispatches_to_rpc() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  bool sent = false;
  std::thread client([&]() {
    sent = send_all(fds[1], kPreface, 9);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sent = send_all(fds[1], kPreface + 9, kPrefaceLength - 9) && sent;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sent = send_all(fds[1], kEmptySettings, kEmptySettingsLength) && sent;
  });
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 0,
        "split preface dispatches to rpc");
  client.join();
  check(sent, "client writes split preface");
  close(fds[0]);
  close(fds[1]);
}

void test_http1_get_root() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  const char request[] = "GET / HTTP/1.1\r\nhost: lupine\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 1,
        "http/1.1 request is served here");
  close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0, "GET / returns 200");
  check(response.find("x-lupine-cuda-version: 13.0-test\r\n") !=
            std::string::npos,
        "GET / reports the backend version");
  check(response.find("\r\n\r\nlupine\n") != std::string::npos,
        "GET / has a body");
  close(fds[1]);
}

void test_http1_head_root_has_no_body() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  const char request[] = "HEAD / HTTP/1.1\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 1,
        "HEAD / is served here");
  close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0, "HEAD / returns 200");
  check(response.find("\r\n\r\n") == response.size() - 4, "HEAD / has no body");
  close(fds[1]);
}

void test_http1_unknown_path_is_404() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  const char request[] = "GET /metrics HTTP/1.1\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata) == 1,
        "unknown path is served here");
  close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 404 Not Found\r\n", 0) == 0,
        "unknown path returns 404");
  close(fds[1]);
}

void test_http1_metrics_handler() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  const char request[] = "GET /metrics?source=test HTTP/1.1\r\n\r\n";
  check(send_all(fds[1], request, sizeof(request) - 1),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], &kMetadata, test_metrics) == 1,
        "metrics request is served here");
  close(fds[0]);
  std::string response = read_response(fds[1]);
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0,
        "GET /metrics returns 200");
  check(
      response.find("content-type: text/plain; version=0.0.4; charset=utf-8") !=
          std::string::npos,
      "GET /metrics has Prometheus content type");
  check(response.find("\r\n\r\ntest_metric 1\n") != std::string::npos,
        "GET /metrics has metrics body");
  close(fds[1]);
}

constexpr char kBundleEtag[] =
    "\"sha256:"
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"";
const char kBundleFirst[] = "embedded-";
const char kBundleSecond[] = "zip";
const lupine_client_bundle_chunk kBundleChunks[] = {
    {kBundleFirst, sizeof(kBundleFirst) - 1},
    {kBundleSecond, sizeof(kBundleSecond) - 1},
};
const lupine_client_bundle_payload kBundle = {
    kBundleEtag, "sha-256=:ZW1iZWRkZWQtemlw:", kBundleChunks, 2, 12};
const lupine_client_bundle_entry kBundleEntries[] = {
    {"linux/amd64", &kBundle},
};
const lupine_client_bundle_registry kBundles = {kBundleEntries, 1};
const rpc_http2_server_metadata kBundleMetadata = {"13.0-test", &kBundles};

std::string bundle_request(const rpc_http2_server_metadata *metadata,
                           const std::string &request) {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return "";
  }
  check(send_all(fds[1], request.data(), request.size()),
        "client writes request");
  check(lupine_connection_dispatch(fds[0], metadata) == 1,
        "bundle request is served here");
  close(fds[0]);
  std::string response = read_response(fds[1]);
  close(fds[1]);
  return response;
}

void test_http1_client_bundle() {
  const std::string path = "/.well-known/lupine/client/v1/linux/amd64";

  std::string response = bundle_request(
      &kBundleMetadata, "GET " + path + " HTTP/1.1\r\nhost: lupine\r\n\r\n");
  check(response.rfind("HTTP/1.1 200 OK\r\n", 0) == 0,
        "client bundle GET returns 200");
  check(response.find(
            "content-type: application/vnd.lupine.client-bundle.v1+zip\r\n") !=
            std::string::npos,
        "client bundle reports its media type");
  check(response.find(std::string("etag: ") + kBundleEtag + "\r\n") !=
            std::string::npos,
        "client bundle reports its ETag");
  check(response.find("\r\n\r\nembedded-zip") != std::string::npos,
        "client bundle GET streams every compiled chunk");

  response =
      bundle_request(&kBundleMetadata, "HEAD " + path + " HTTP/1.1\r\n\r\n");
  check(response.find("content-length: 12\r\n") != std::string::npos,
        "client bundle HEAD reports object size");
  check(response.find("\r\n\r\n") == response.size() - 4,
        "client bundle HEAD has no body");

  response = bundle_request(&kBundleMetadata,
                            "GET " + path + " HTTP/1.1\r\nIf-None-Match: " +
                                kBundleEtag + "\r\n\r\n");
  check(response.rfind("HTTP/1.1 304 Not Modified\r\n", 0) == 0,
        "matching client bundle ETag returns 304");
}

std::string response_field(const lupine_bootstrap_headers &response,
                           const char *name) {
  for (const auto &field : response) {
    if (field.first == name) {
      return field.second;
    }
  }
  return "";
}

const char kBundlePath[] = "/.well-known/lupine/client/v1/linux/amd64";

// A client loader's bootstrap connection: dispatch answers its bundle request,
// then leaves the fresh preface the connection starts over with unread.
void test_bootstrap_serves_then_starts_over() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  int dispatched = -2;
  std::thread server([&] {
    dispatched = lupine_connection_dispatch(fds[0], &kBundleMetadata);
  });
  conn_t conn = {};
  conn.connfd = fds[1];
  int status = 0;
  lupine_bootstrap_headers response;
  std::string body;
  check(lupine_bootstrap_fetch(&conn, "lupine:14833", kBundlePath, {}, &status,
                               &response, &body) &&
            status == 200,
        "bootstrap request is answered 200");
  check(body == "embedded-zip", "bootstrap response carries every chunk");
  check(response_field(response, "etag") == kBundleEtag,
        "bootstrap response reports the bundle's ETag");
  const std::string next = std::string(kPreface) + "next";
  check(send_all(fds[1], next.data(), next.size()),
        "client starts the connection over");
  server.join();
  check(dispatched == 0, "a bootstrap connection that starts over is rpc");
  char data[64] = {};
  ssize_t received = read(fds[0], data, next.size());
  check(received == static_cast<ssize_t>(next.size()) &&
            memcmp(data, next.data(), next.size()) == 0,
        "dispatch left the fresh preface unread");
  close(fds[0]);
  close(fds[1]);
}

void test_bootstrap_not_modified_then_closed() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  int dispatched = -2;
  std::thread server([&] {
    dispatched = lupine_connection_dispatch(fds[0], &kBundleMetadata);
  });
  conn_t conn = {};
  conn.connfd = fds[1];
  int status = 0;
  lupine_bootstrap_headers response;
  std::string body = "stale";
  check(lupine_bootstrap_fetch(&conn, "lupine:14833", kBundlePath,
                               {{"if-none-match", kBundleEtag}}, &status,
                               &response, &body) &&
            status == 304 && body.empty(),
        "a bootstrap request for the bundle it has is answered 304");
  close(fds[1]);
  server.join();
  check(dispatched == 1, "a bootstrap connection closed after it is done");
  close(fds[0]);
}

std::string h2_frame(uint8_t type, uint8_t flags, uint32_t stream,
                     const std::string &payload) {
  std::string frame = {static_cast<char>(payload.size() >> 16),
                       static_cast<char>(payload.size() >> 8),
                       static_cast<char>(payload.size()),
                       static_cast<char>(type),
                       static_cast<char>(flags),
                       static_cast<char>(stream >> 24),
                       static_cast<char>(stream >> 16),
                       static_cast<char>(stream >> 8),
                       static_cast<char>(stream)};
  return frame + payload;
}

std::string h2_u32(uint32_t value) {
  return {static_cast<char>(value >> 24), static_cast<char>(value >> 16),
          static_cast<char>(value >> 8), static_cast<char>(value)};
}

std::string h2_setting(uint16_t id, uint32_t value) {
  return std::string{static_cast<char>(id >> 8), static_cast<char>(id)} +
         h2_u32(value);
}

// A literal header field without indexing, with a new name (RFC 7541 6.2.2).
std::string hpack_literal(const std::string &name, const std::string &value) {
  return std::string(1, '\0') + static_cast<char>(name.size()) + name +
         static_cast<char>(value.size()) + value;
}

bool read_h2_frame(int fd, uint8_t *type, uint8_t *flags,
                   std::string *payload) {
  unsigned char header[9];
  size_t got = 0;
  while (got < sizeof(header)) {
    ssize_t n = read(fd, header + got, sizeof(header) - got);
    if (n <= 0) {
      return false;
    }
    got += static_cast<size_t>(n);
  }
  size_t length = static_cast<size_t>(header[0]) << 16 |
                  static_cast<size_t>(header[1]) << 8 | header[2];
  *type = header[3];
  *flags = header[4];
  payload->assign(length, '\0');
  for (got = 0; got < length;) {
    ssize_t n = read(fd, &(*payload)[got], length - got);
    if (n <= 0) {
      return false;
    }
    got += static_cast<size_t>(n);
  }
  return true;
}

// A client whose stream window holds 5 bytes gets the bundle 5 bytes at a
// time, a DATA frame per window update.
void test_bootstrap_honors_flow_control() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  int dispatched = -2;
  std::thread server([&] {
    dispatched = lupine_connection_dispatch(fds[0], &kBundleMetadata);
  });
  const std::string request =
      std::string(kPreface) +
      h2_frame(0x4, 0, 0,
               h2_setting(0x4, 5) +
                   h2_setting(LUPINE_H2_SETTINGS_BOOTSTRAP, 1)) +
      h2_frame(0x1, 0x5, 1,
               hpack_literal(":method", "GET") +
                   hpack_literal(":scheme", "http") +
                   hpack_literal(":authority", "lupine") +
                   hpack_literal(":path", kBundlePath));
  check(send_all(fds[1], request.data(), request.size()),
        "windowed client writes its bootstrap request");
  std::string body;
  size_t largest = 0;
  for (bool ended = false; !ended;) {
    uint8_t type = 0;
    uint8_t flags = 0;
    std::string payload;
    if (!read_h2_frame(fds[1], &type, &flags, &payload)) {
      break;
    }
    if (type != 0x0) {
      continue;
    }
    body += payload;
    largest = std::max(largest, payload.size());
    ended = (flags & 0x1) != 0;
    const std::string update =
        h2_frame(0x8, 0, 1, h2_u32(static_cast<uint32_t>(payload.size())));
    if (!ended && !send_all(fds[1], update.data(), update.size())) {
      break;
    }
  }
  check(body == "embedded-zip" && largest == 5,
        "the bundle comes in DATA frames no larger than the window");
  close(fds[1]);
  server.join();
  check(dispatched == 1, "a windowed bootstrap connection closes when done");
  close(fds[0]);
}

void test_closed_peer_fails_dispatch() {
  int fds[2];
  if (!make_pair(fds)) {
    check(false, "socketpair");
    return;
  }
  close(fds[1]);
  check(lupine_connection_dispatch(fds[0], &kMetadata) == -1,
        "closed peer fails dispatch");
  close(fds[0]);
}

} // namespace

int main() {
  test_preface_check();
  test_preface_reaches_rpc_with_nothing_consumed();
  test_split_preface_still_dispatches_to_rpc();
  test_http1_get_root();
  test_http1_head_root_has_no_body();
  test_http1_unknown_path_is_404();
  test_http1_metrics_handler();
  test_http1_client_bundle();
  test_bootstrap_serves_then_starts_over();
  test_bootstrap_not_modified_then_closed();
  test_bootstrap_honors_flow_control();
  test_closed_peer_fails_dispatch();
  printf("\ndispatch_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

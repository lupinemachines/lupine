// A stand-in server for test/client_loader_test.py. It runs the server's own
// dispatch, which answers bootstrap connections, with the bundle given on its
// command line. Each connection that then speaks RPC, from its start or after
// its bootstrap, has its first request's headers reported instead of
// answered, as a server would that refused the client, and is closed.
//
// Usage: client_loader_test_server BUNDLE ETAG PLATFORM
// Prints the port it listens on, then a JSON line per connection:
//   {"bootstrap":true,"rpc":true,"path":"/","client_etag":"...","workload":"..."}

#include "bootstrap.h"
#include "client_bundle.h"
#include "dispatch.h"

#include <nghttp2/nghttp2.h>

#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

rpc_http2_server_metadata metadata;
std::mutex output;

struct request {
  std::string path, client_etag, workload;
  bool complete = false;
};

int on_header(nghttp2_session *, const nghttp2_frame *, const uint8_t *name,
              size_t name_length, const uint8_t *value, size_t value_length,
              uint8_t, void *user) {
  auto *seen = static_cast<request *>(user);
  std::string field(reinterpret_cast<const char *>(name), name_length);
  std::string text(reinterpret_cast<const char *>(value), value_length);
  if (field == ":path") {
    seen->path = text;
  } else if (field == "x-lupine-client-etag") {
    seen->client_etag = text;
  } else if (field == "x-lupine-workload-id") {
    seen->workload = text;
  }
  return 0;
}

int on_frame(nghttp2_session *, const nghttp2_frame *frame, void *user) {
  if (frame->hd.type == NGHTTP2_HEADERS) {
    static_cast<request *>(user)->complete = true;
  }
  return 0;
}

// An RPC session's first request, read and not answered.
bool first_request(int fd, request *seen) {
  nghttp2_session_callbacks *callbacks = nullptr;
  nghttp2_session *session = nullptr;
  if (nghttp2_session_callbacks_new(&callbacks) != 0) {
    return false;
  }
  nghttp2_session_callbacks_set_on_header_callback(callbacks, on_header);
  nghttp2_session_callbacks_set_on_frame_recv_callback(callbacks, on_frame);
  int created = nghttp2_session_server_new(&session, callbacks, seen);
  nghttp2_session_callbacks_del(callbacks);
  if (created != 0) {
    return false;
  }
  unsigned char buffer[16384];
  ssize_t received;
  while (!seen->complete &&
         (received = recv(fd, buffer, sizeof(buffer), 0)) > 0 &&
         nghttp2_session_mem_recv(session, buffer, received) == received) {
  }
  nghttp2_session_del(session);
  return seen->complete;
}

std::string json(const std::string &value) {
  std::string quoted = "\"";
  for (char c : value) {
    if (c == '"' || c == '\\') {
      quoted += '\\';
    }
    quoted += c;
  }
  return quoted + "\"";
}

void serve(int fd) {
  // As the dispatch decides it, from the preface and SETTINGS frame.
  int bootstrap = -1;
  std::vector<unsigned char> start(24 + 9 + 16384);
  while (bootstrap < 0) {
    ssize_t received = recv(fd, start.data(), start.size(), MSG_PEEK);
    if (received <= 0) {
      close(fd);
      return;
    }
    bootstrap =
        lupine_bootstrap_check(start.data(), static_cast<size_t>(received));
    if (bootstrap < 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  request seen;
  bool rpc = lupine_connection_dispatch(fd, &metadata) == 0 &&
             first_request(fd, &seen);
  close(fd);
  std::lock_guard<std::mutex> lock(output);
  printf("{\"bootstrap\":%s,\"rpc\":%s,\"path\":%s,\"client_etag\":%s,"
         "\"workload\":%s}\n",
         bootstrap > 0 ? "true" : "false", rpc ? "true" : "false",
         json(seen.path).c_str(), json(seen.client_etag).c_str(),
         json(seen.workload).c_str());
  fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s BUNDLE ETAG PLATFORM\n", argv[0]);
    return 2;
  }
  std::ifstream file(argv[1], std::ios::binary);
  static const std::string bundle((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
  static const std::string etag = argv[2];
  static const std::string platform = argv[3];
  static const lupine_client_bundle_chunk chunk = {bundle.data(),
                                                   bundle.size()};
  static const lupine_client_bundle_payload payload = {
      etag.c_str(), "sha-256=:test:", &chunk, 1, bundle.size()};
  static const lupine_client_bundle_entry entry = {platform.c_str(), &payload};
  static const lupine_client_bundle_registry registry = {&entry, 1};
  metadata.backend_version = "13.0-test";
  metadata.client_bundles = &registry;

  int listener = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t length = sizeof(address);
  if (listener < 0 ||
      bind(listener, reinterpret_cast<sockaddr *>(&address), length) != 0 ||
      listen(listener, 16) != 0 ||
      getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length) !=
          0) {
    perror("listen");
    return 1;
  }
  printf("%d\n", ntohs(address.sin_port));
  fflush(stdout);
  for (;;) {
    int fd = accept(listener, nullptr, nullptr);
    if (fd >= 0) {
      std::thread(serve, fd).detach();
    }
  }
}

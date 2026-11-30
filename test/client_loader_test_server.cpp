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

bool read_exact(int fd, unsigned char *data, size_t size) {
  while (size > 0) {
    ssize_t received = recv(fd, data, size, 0);
    if (received <= 0) {
      return false;
    }
    data += received;
    size -= static_cast<size_t>(received);
  }
  return true;
}

// The preface and frames through the first request's header block, decoded.
bool first_request(int fd, lupine_bootstrap_headers *headers) {
  unsigned char preface[24];
  if (!read_exact(fd, preface, sizeof(preface))) {
    return false;
  }
  std::string block;
  for (;;) {
    unsigned char header[9];
    if (!read_exact(fd, header, sizeof(header))) {
      return false;
    }
    size_t length = static_cast<size_t>(header[0]) << 16 |
                    static_cast<size_t>(header[1]) << 8 | header[2];
    std::vector<unsigned char> payload(length);
    if (length > 0 && !read_exact(fd, payload.data(), length)) {
      return false;
    }
    if (header[3] == 0x1 || header[3] == 0x9) {
      size_t offset = 0;
      size_t padding = 0;
      if (header[3] == 0x1 && (header[4] & 0x8) != 0 && length > 0) {
        padding = payload[0];
        offset = 1;
      }
      if (header[3] == 0x1 && (header[4] & 0x20) != 0) {
        offset += 5;
      }
      if (offset + padding > length) {
        return false;
      }
      block.append(payload.begin() + offset, payload.end() - padding);
      if ((header[4] & 0x4) != 0) {
        break;
      }
    }
  }
  nghttp2_hd_inflater *inflater = nullptr;
  if (nghttp2_hd_inflate_new(&inflater) != 0) {
    return false;
  }
  const auto *in = reinterpret_cast<const uint8_t *>(block.data());
  size_t left = block.size();
  bool decoded = false;
  for (;;) {
    nghttp2_nv field;
    int flags = 0;
    ssize_t used =
        nghttp2_hd_inflate_hd2(inflater, &field, &flags, in, left, 1);
    if (used < 0) {
      break;
    }
    in += used;
    left -= static_cast<size_t>(used);
    if ((flags & NGHTTP2_HD_INFLATE_EMIT) != 0) {
      headers->emplace_back(
          std::string(reinterpret_cast<const char *>(field.name),
                      field.namelen),
          std::string(reinterpret_cast<const char *>(field.value),
                      field.valuelen));
    }
    if ((flags & NGHTTP2_HD_INFLATE_FINAL) != 0) {
      decoded = true;
      break;
    }
    if ((flags & NGHTTP2_HD_INFLATE_EMIT) == 0 && used == 0) {
      break;
    }
  }
  nghttp2_hd_inflate_del(inflater);
  return decoded;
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

std::string field(const lupine_bootstrap_headers &headers, const char *name) {
  for (const auto &header : headers) {
    if (header.first == name) {
      return header.second;
    }
  }
  return {};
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
  lupine_bootstrap_headers headers;
  bool rpc = lupine_connection_dispatch(fd, &metadata) == 0 &&
             first_request(fd, &headers);
  close(fd);
  std::lock_guard<std::mutex> lock(output);
  printf("{\"bootstrap\":%s,\"rpc\":%s,\"path\":%s,\"client_etag\":%s,"
         "\"workload\":%s}\n",
         bootstrap > 0 ? "true" : "false", rpc ? "true" : "false",
         json(field(headers, ":path")).c_str(),
         json(field(headers, "x-lupine-client-etag")).c_str(),
         json(field(headers, "x-lupine-workload-id")).c_str());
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

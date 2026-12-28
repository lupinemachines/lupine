#include "lupine_log.h"
#include "monitoring.h"
#include "process_handoff.h"
#include "rpc.h"
#include "shm_lanes.h"
#include "test_platform.h"
#include "third_party/zstd/lib/common/xxhash.h"
#include "va_arena.h"
#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <nghttp2/nghttp2.h>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef LUPINE_TLS_OPENSSL
#include <openssl/ec.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

template <typename T, typename = void>
struct has_owned_member : std::false_type {};
template <typename T>
struct has_owned_member<T, std::void_t<decltype(std::declval<T>().owned)>>
    : std::true_type {};

static_assert(!has_owned_member<rpc_write_cursor>::value,
              "RPC write cursors must not own their bytes");

struct h2_pair {
  conn_t client = {};
  conn_t server = {};

  h2_pair() {
    client.connfd = LUPINE_INVALID_SOCKET;
    server.connfd = LUPINE_INVALID_SOCKET;
  }

  // Transports and their worker threads retain pointers to these connections.
  h2_pair(const h2_pair &) = delete;
  h2_pair &operator=(const h2_pair &) = delete;

  ~h2_pair() {
    rpc_conn_destroy(&client);
    rpc_conn_destroy(&server);
    if (client.connfd != LUPINE_INVALID_SOCKET) {
      lupine_socket_close(client.connfd);
    }
    if (server.connfd != LUPINE_INVALID_SOCKET) {
      lupine_socket_close(server.connfd);
    }
  }
};

// Announce each case before it runs so a hang in CI names the case that hung
// rather than just timing out the suite.
#define RUN_CASE(call)                                                         \
  do {                                                                         \
    printf("  -> %s\n", #call);                                                \
    fflush(stdout);                                                            \
    call;                                                                      \
  } while (0)

void require(bool condition, const char *message) {
  if (!condition) {
    LUPINE_LOG_ERROR(message);
    std::exit(1);
  }
}

template <typename Container>
void fill_lcg(Container &data, uint32_t seed, size_t offset = 0) {
  for (size_t i = offset; i < data.size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    data[i] = static_cast<typename Container::value_type>(seed >> 24);
  }
}

void bind_accepted_stream(conn_t *server, const char *message) {
  int32_t stream_id = rpc_http2_accept_stream(server);
  require(rpc_bind_http2_stream(server, stream_id) == 0, message);
}

// Feed observed arrival times directly: these policy tests must not depend on
// OS scheduling or wall-clock sleeps.
void test_writer_poll_learns_short_arrivals() {
  using namespace std::chrono_literals;
  h2_writer_poll_policy policy;
  require(policy.budget() == 0ns,
          "a new connection should start without spinning");
  for (int i = 0; i < 8; ++i) {
    policy.observe(20us);
  }
  require(policy.budget() >= 20us && policy.budget() <= 32us,
          "short arrivals after sleeping must teach the writer to poll longer");
  auto learned = policy.budget();
  for (int i = 0; i < 100; ++i) {
    policy.observe(12us);
  }
  require(policy.budget() == learned,
          "successful polling should retain its learned budget");
}

void test_writer_poll_decays_and_recovers() {
  using namespace std::chrono_literals;
  h2_writer_poll_policy policy;
  for (int cycle = 0; cycle < 3; ++cycle) {
    for (int i = 0; i < 8; ++i) {
      policy.observe(20us);
    }
    require(policy.budget() >= 20us, "writer did not relearn a short burst");
    auto before = policy.budget();
    policy.observe(1ms);
    require(policy.budget() < before,
            "long waits should reduce wasted polling");
    for (int i = 0; i < 8; ++i) {
      policy.observe(1ms);
    }
    require(policy.budget() == 0ns, "sparse traffic should stop busy polling");
  }
}

void test_writer_poll_ceiling() {
  using namespace std::chrono_literals;
  h2_writer_poll_policy policy;
  for (int i = 0; i < 100; ++i) {
    policy.observe(32us);
    require(policy.budget() <= 32us, "writer exceeded its polling ceiling");
  }
  require(policy.budget() == 32us,
          "arrivals at the ceiling should remain eligible for polling");
  policy.observe(32001ns);
  require(
      policy.budget() < 32us,
      "arrivals beyond the ceiling should decay rather than grow the budget");
}

thread_local bool expect_response_completed_hook = false;
thread_local bool response_payload_consumed = false;
thread_local conn_t *expected_response_conn = nullptr;
thread_local int response_completed_hook_calls = 0;

void test_response_completed_hook(conn_t *conn, int32_t stream_id) {
  if (!expect_response_completed_hook) {
    return;
  }
  require(conn == expected_response_conn,
          "response-completed hook received the wrong connection");
  require(stream_id >= 0, "response-completed hook received an invalid stream");
  require(response_payload_consumed,
          "response-completed hook ran before the payload was consumed");
  ++response_completed_hook_calls;
}

void init_pair_sockets(h2_pair *pair);
void exchange_settings(h2_pair *pair);

void init_pair(h2_pair *pair, bool hairpin = false) {
  init_pair_sockets(pair);
  pair->client.hairpin = hairpin;
  require(rpc_http2_client_init(&pair->client) == 0, "client h2 init failed");
  rpc_http2_client_start_heartbeat(&pair->client);
  require(rpc_http2_server_init_with_metadata(&pair->server, nullptr) == 0,
          "server h2 init failed");
}

void init_pair_sockets(h2_pair *pair) {
  lupine_socket_t fds[2];
  require(lupine_test_connected_pair(fds), "connected socket pair failed");
  rpc_conn_init(&pair->client, fds[0], 0);
  rpc_conn_init(&pair->server, fds[1], 1);
}

int read_dispatch(conn_t *conn, void *data, size_t size) {
  return rpc_http2_read_stream(conn, rpc_http2_dispatch_stream(conn), data,
                               size);
}

int write_dispatch(conn_t *conn, std::vector<rpc_write_cursor> &cursors) {
  return rpc_http2_write_stream(conn, rpc_http2_dispatch_stream(conn),
                                cursors.data(), cursors.size());
}

void write_all(conn_t *conn, const std::vector<std::string> &chunks) {
  std::vector<rpc_write_cursor> cursors;
  cursors.reserve(chunks.size());
  for (const std::string &chunk : chunks) {
    cursors.push_back(rpc_write_cursor(chunk.data(), chunk.size()));
  }
  require(write_dispatch(conn, cursors) == 0, "h2 write failed");
}

int write_bytes(conn_t *conn, const void *data, size_t size) {
  std::vector<rpc_write_cursor> cursors = {rpc_write_cursor(data, size)};
  return write_dispatch(conn, cursors);
}

int write_stream_bytes(conn_t *conn, int32_t stream_id, const void *data,
                       size_t size) {
  rpc_write_cursor cursor(data, size);
  return rpc_http2_write_stream(conn, stream_id, &cursor, 1);
}

std::string read_string(conn_t *conn, size_t size) {
  std::string output(size, '\0');
  require(read_dispatch(conn, output.data(), output.size()) == 0,
          "h2 read failed");
  return output;
}

bool raw_write_all(lupine_socket_t socket, const unsigned char *data,
                   size_t size) {
  while (size != 0) {
    struct iovec iov = {const_cast<unsigned char *>(data), size};
    ssize_t written = lupine_socket_sendv(socket, &iov, 1);
    if (written < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (written <= 0) {
      return false;
    }
    data += written;
    size -= static_cast<size_t>(written);
  }
  return true;
}

bool raw_read_exact(lupine_socket_t socket, unsigned char *data, size_t size) {
  while (size != 0) {
    ssize_t received = lupine_socket_recv(socket, data, size);
    if (received < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (received <= 0) {
      return false;
    }
    data += received;
    size -= static_cast<size_t>(received);
  }
  return true;
}

bool raw_read_frame(lupine_socket_t socket,
                    std::array<unsigned char, 9> *header,
                    std::vector<unsigned char> *body = nullptr) {
  if (!raw_read_exact(socket, header->data(), header->size())) {
    return false;
  }
  size_t size = (static_cast<size_t>((*header)[0]) << 16) |
                (static_cast<size_t>((*header)[1]) << 8) | (*header)[2];
  std::vector<unsigned char> payload(size);
  bool ok = raw_read_exact(socket, payload.data(), payload.size());
  if (body) {
    *body = std::move(payload);
  }
  return ok;
}

nghttp2_nv raw_h2_header(const char *name, const char *value) {
  return {reinterpret_cast<uint8_t *>(const_cast<char *>(name)),
          reinterpret_cast<uint8_t *>(const_cast<char *>(value)), strlen(name),
          strlen(value), NGHTTP2_NV_FLAG_NONE};
}

// Independent peers exercise the encoding contract without using our writer.
struct raw_h2_peer {
  lupine_socket_t socket;
  void *tls; // SSL* when the peer speaks TLS; otherwise null.
  nghttp2_session *session = nullptr;
  unsigned headers = 0;
  const char *response_encoding;
  const char *response_status = "200";
  std::vector<std::string> encodings;
  std::vector<std::string> accepted;
  std::vector<std::string> schemes;

  raw_h2_peer(lupine_socket_t socket, bool server,
              const char *encoding = "zstd", void *tls = nullptr)
      : socket(socket), tls(tls), response_encoding(encoding) {
    nghttp2_session_callbacks *callbacks = nullptr;
    require(nghttp2_session_callbacks_new(&callbacks) == 0, "raw callbacks");
    nghttp2_session_callbacks_set_send_callback(
        callbacks,
        [](nghttp2_session *, const uint8_t *data, size_t length, int,
           void *context) -> ssize_t {
          auto *peer = static_cast<raw_h2_peer *>(context);
          return peer->write_all(data, length) ? static_cast<ssize_t>(length)
                                               : NGHTTP2_ERR_CALLBACK_FAILURE;
        });
    nghttp2_session_callbacks_set_on_header_callback(
        callbacks, [](nghttp2_session *, const nghttp2_frame *,
                      const uint8_t *name, size_t n, const uint8_t *value,
                      size_t size, uint8_t, void *context) {
          auto *peer = static_cast<raw_h2_peer *>(context);
          if (n == 16 && std::memcmp(name, "content-encoding", 16) == 0) {
            peer->encodings.emplace_back(reinterpret_cast<const char *>(value),
                                         size);
          } else if (n == 15 && std::memcmp(name, "accept-encoding", 15) == 0) {
            peer->accepted.emplace_back(reinterpret_cast<const char *>(value),
                                        size);
          } else if (n == 7 && std::memcmp(name, ":scheme", 7) == 0) {
            peer->schemes.emplace_back(reinterpret_cast<const char *>(value),
                                       size);
          }
          return 0;
        });
    nghttp2_session_callbacks_set_on_frame_recv_callback(
        callbacks, [](nghttp2_session *session, const nghttp2_frame *frame,
                      void *context) {
          auto *peer = static_cast<raw_h2_peer *>(context);
          if (frame->hd.type == NGHTTP2_HEADERS) {
            ++peer->headers;
            if (frame->headers.cat == NGHTTP2_HCAT_REQUEST) {
              std::vector<nghttp2_nv> response = {
                  raw_h2_header(":status", peer->response_status)};
              if (peer->response_encoding != nullptr) {
                response.push_back(
                    raw_h2_header("content-encoding", peer->response_encoding));
              }
              require(nghttp2_submit_headers(session, NGHTTP2_FLAG_NONE,
                                             frame->hd.stream_id, nullptr,
                                             response.data(), response.size(),
                                             nullptr) == 0,
                      "raw response");
            }
          }
          return 0;
        });
    int result = server ? nghttp2_session_server_new(&session, callbacks, this)
                        : nghttp2_session_client_new(&session, callbacks, this);
    nghttp2_session_callbacks_del(callbacks);
    require(result == 0, "raw session");
    require(nghttp2_submit_settings(session, NGHTTP2_FLAG_NONE, nullptr, 0) ==
                0,
            "raw settings");
    require(nghttp2_session_send(session) == 0, "raw settings send");
  }
  ~raw_h2_peer() { nghttp2_session_del(session); }

  bool write_all(const uint8_t *data, size_t length) {
#ifdef LUPINE_TLS_OPENSSL
    if (tls != nullptr) {
      return SSL_write(static_cast<SSL *>(tls), data,
                       static_cast<int>(length)) == static_cast<int>(length);
    }
#endif
    return raw_write_all(socket, data, length);
  }

  ssize_t receive(unsigned char *data, size_t size) {
#ifdef LUPINE_TLS_OPENSSL
    if (tls != nullptr) {
      return SSL_read(static_cast<SSL *>(tls), data, static_cast<int>(size));
    }
#endif
    return lupine_socket_recv(socket, data, size);
  }

  void receive_headers(unsigned count) {
    while (headers < count) {
      std::array<unsigned char, 65536> data;
      ssize_t size = receive(data.data(), data.size());
      require(size > 0, "raw receive");
      require(nghttp2_session_mem_recv(session, data.data(), size) == size,
              "raw parse");
      require(nghttp2_session_send(session) == 0, "raw response send");
    }
  }
};

void test_client_rejects_unsupported_response_encoding() {
  for (const char *encoding :
       std::array<const char *, 2>{"lz4", "lupine-block-v1"}) {
    h2_pair pair;
    init_pair_sockets(&pair);
    require(rpc_http2_client_init(&pair.client) == 0, "client init");
    raw_h2_peer server(pair.server.connfd, true, encoding);
    server.receive_headers(1);
    require(server.encodings == std::vector<std::string>({"zstd"}) &&
                server.accepted == std::vector<std::string>({"zstd"}),
            "client did not request Zstd");
    require(rpc_http2_client_await_ready(&pair.client) < 0,
            "client accepted an unsupported response encoding");
    require(rpc_http2_client_response_status(&pair.client) == 0,
            "a rejected response was reported as a usable status");
  }
}

void test_client_reports_rejected_handshake_status() {
  for (const char *status : std::array<const char *, 2>{"403", "502"}) {
    h2_pair pair;
    init_pair_sockets(&pair);
    require(rpc_http2_client_init(&pair.client) == 0, "client init");
    raw_h2_peer server(pair.server.connfd, true);
    server.response_status = status;
    server.receive_headers(1);
    require(rpc_http2_client_await_ready(&pair.client) < 0,
            "client accepted a rejected handshake");
    require(rpc_http2_client_response_status(&pair.client) == std::atoi(status),
            "client did not report the handshake's HTTP status");
  }
}

#ifdef LUPINE_TLS_OPENSSL
struct ssl_ctx_deleter {
  void operator()(SSL_CTX *context) const { SSL_CTX_free(context); }
};
struct ssl_deleter {
  void operator()(SSL *session) const { SSL_free(session); }
};

// A server context with a throwaway self-signed P-256 certificate.
std::unique_ptr<SSL_CTX, ssl_ctx_deleter> test_tls_server_context() {
  EVP_PKEY *key = nullptr;
  EVP_PKEY_CTX *keygen = EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr);
  require(keygen != nullptr && EVP_PKEY_keygen_init(keygen) == 1 &&
              EVP_PKEY_CTX_set_ec_paramgen_curve_nid(
                  keygen, NID_X9_62_prime256v1) == 1 &&
              EVP_PKEY_keygen(keygen, &key) == 1,
          "TLS test key generation");
  EVP_PKEY_CTX_free(keygen);
  X509 *cert = X509_new();
  require(cert != nullptr, "TLS test certificate allocation");
  ASN1_INTEGER_set(X509_get_serialNumber(cert), 1);
  X509_gmtime_adj(X509_getm_notBefore(cert), 0);
  X509_gmtime_adj(X509_getm_notAfter(cert), 3600);
  X509_NAME *name = X509_NAME_new();
  require(name != nullptr, "TLS test certificate name allocation");
  X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC,
                             reinterpret_cast<const unsigned char *>("lupine"),
                             -1, -1, 0);
  X509_set_subject_name(cert, name);
  X509_set_issuer_name(cert, name);
  X509_NAME_free(name);
  X509_set_pubkey(cert, key);
  require(X509_sign(cert, key, EVP_sha256()) > 0, "TLS test certificate");
  std::unique_ptr<SSL_CTX, ssl_ctx_deleter> context(
      SSL_CTX_new(TLS_server_method()));
  require(context != nullptr &&
              SSL_CTX_use_certificate(context.get(), cert) == 1 &&
              SSL_CTX_use_PrivateKey(context.get(), key) == 1,
          "TLS server context");
  X509_free(cert);
  EVP_PKEY_free(key);
  return context;
}
#endif

// The handshake and lane-open requests carry the connection's scheme. Over
// TLS this also runs the client's reader and writer threads on one SSL object.
void test_client_request_scheme(bool tls) {
#ifdef LUPINE_TLS_OPENSSL
  // Declared before the pair so the sessions outlive its transport threads.
  std::unique_ptr<SSL_CTX, ssl_ctx_deleter> server_context;
  std::unique_ptr<SSL_CTX, ssl_ctx_deleter> client_context;
  std::unique_ptr<SSL, ssl_deleter> server_tls;
  std::unique_ptr<SSL, ssl_deleter> client_tls;
#endif
  h2_pair pair;
  init_pair_sockets(&pair);
  void *server_session = nullptr;
#ifdef LUPINE_TLS_OPENSSL
  if (tls) {
    // The client skips certificate verification: only the headers matter.
    server_context = test_tls_server_context();
    client_context.reset(SSL_CTX_new(TLS_client_method()));
    require(client_context != nullptr, "TLS client context");
    server_tls.reset(SSL_new(server_context.get()));
    client_tls.reset(SSL_new(client_context.get()));
    require(server_tls != nullptr && client_tls != nullptr &&
                SSL_set_fd(server_tls.get(),
                           static_cast<int>(pair.server.connfd)) == 1 &&
                SSL_set_fd(client_tls.get(),
                           static_cast<int>(pair.client.connfd)) == 1,
            "TLS sessions");
    std::future<int> accepted = std::async(
        std::launch::async, [&] { return SSL_accept(server_tls.get()); });
    require(SSL_connect(client_tls.get()) == 1 && accepted.get() == 1,
            "TLS handshake");
    pair.client.tls_session = client_tls.get();
    server_session = server_tls.get();
  }
#else
  require(!tls, "TLS case run without OpenSSL");
#endif
  raw_h2_peer server(pair.server.connfd, true, "zstd", server_session);
  require(rpc_http2_client_init(&pair.client) == 0, "client init");
  server.receive_headers(1);
  require(rpc_http2_lane_stream(&pair.client, 1) > 0, "lane open");
  server.receive_headers(2);
  const char *expected = tls ? "https" : "http";
  require(server.schemes == std::vector<std::string>({expected, expected}),
          "request :scheme does not match the connection");
}

void check_zstd_body(const std::vector<unsigned char> &encoded,
                     const std::vector<unsigned char> &expected, bool valid,
                     size_t fragment_size, bool end_in_trailers = false) {
  h2_pair pair;
  init_pair_sockets(&pair);
  raw_h2_peer client(pair.client.connfd, false);
  std::array<nghttp2_nv, 5> headers = {
      raw_h2_header(":method", "POST"), raw_h2_header(":scheme", "http"),
      raw_h2_header(":path", "/"), raw_h2_header(":authority", "lupine"),
      raw_h2_header("content-encoding", "zstd")};
  int32_t stream =
      nghttp2_submit_headers(client.session, NGHTTP2_FLAG_NONE, -1, nullptr,
                             headers.data(), headers.size(), nullptr);
  require(stream > 0 && nghttp2_session_send(client.session) == 0,
          "raw request failed");
  require(rpc_http2_server_init_with_metadata(&pair.server, nullptr) == 0,
          "server init failed");
  client.receive_headers(1);
  require(client.encodings == std::vector<std::string>({"zstd"}),
          "server did not respond with Zstd");

  size_t offset = 0;
  do {
    size_t count = std::min(fragment_size, encoded.size() - offset);
    std::array<unsigned char, 9> header = {
        static_cast<unsigned char>(count >> 16),
        static_cast<unsigned char>(count >> 8),
        static_cast<unsigned char>(count),
        NGHTTP2_DATA,
        static_cast<unsigned char>(offset + count == encoded.size() &&
                                           !end_in_trailers
                                       ? NGHTTP2_FLAG_END_STREAM
                                       : 0),
        static_cast<unsigned char>(stream >> 24),
        static_cast<unsigned char>(stream >> 16),
        static_cast<unsigned char>(stream >> 8),
        static_cast<unsigned char>(stream)};
    require(raw_write_all(pair.client.connfd, header.data(), header.size()),
            "raw DATA header failed");
    if (count != 0) {
      require(raw_write_all(pair.client.connfd, encoded.data() + offset, count),
              "raw DATA body failed");
    }
    offset += count;
  } while (offset < encoded.size());
  if (end_in_trailers) {
    auto trailer = raw_h2_header("x-test-trailer", "end");
    require(nghttp2_submit_headers(client.session, NGHTTP2_FLAG_END_STREAM,
                                   stream, nullptr, &trailer, 1,
                                   nullptr) == 0 &&
                nghttp2_session_send(client.session) == 0,
            "raw trailers failed");
  }

  std::vector<unsigned char> received(expected.size());
  int result = read_dispatch(&pair.server, received.data(), received.size());
  if (valid) {
    require(result == 0 && received == expected, "Zstd payload mismatch");
  }
  if (result == 0) {
    unsigned char extra;
    result = read_dispatch(&pair.server, &extra, 1);
  }
  require(result == (valid ? LUPINE_RPC_HTTP2_STREAM_END : -1),
          "incorrect Zstd body termination");
}

// Keep existing library-profile filenames stable when changing xxHash copies.
void test_profile_hash_compatibility() {
  require(XXH64("", 0, 0) == UINT64_C(0xef46db3751d8e999),
          "empty profile hash changed");
  constexpr char command[] = "python gpt_bench.py";
  require(XXH64(command, sizeof(command) - 1, 0) ==
              UINT64_C(0x82cdc9c616a4d10f),
          "profile command hash changed");
}

void test_zstd_frame_validation() {
  std::vector<unsigned char> payload(8192);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<unsigned char>(i % 251);
  }
  std::vector<unsigned char> encoded(ZSTD_compressBound(payload.size()));
  size_t size = ZSTD_compress(encoded.data(), encoded.size(), payload.data(),
                              payload.size(), -1);
  require(!ZSTD_isError(size), "test compression failed");
  encoded.resize(size);
  check_zstd_body(encoded, payload, true, 1);
  check_zstd_body(encoded, payload, true, encoded.size(), true);
  auto truncated = encoded;
  truncated.pop_back();
  check_zstd_body(truncated, payload, false, truncated.size());
  check_zstd_body(truncated, payload, false, truncated.size(), true);
  for (size_t prefix = 0; prefix < 6; ++prefix) {
    check_zstd_body({encoded.begin(), encoded.begin() + prefix}, payload, false,
                    65536);
  }
  auto corrupt = encoded;
  corrupt[0] ^= 0x80;
  check_zstd_body(corrupt, payload, false, corrupt.size());
  auto trailing = encoded;
  trailing.push_back(0);
  check_zstd_body(trailing, payload, false, trailing.size());
  auto concatenated = encoded;
  concatenated.insert(concatenated.end(), encoded.begin(), encoded.end());
  check_zstd_body(concatenated, payload, false, concatenated.size());

  // A streaming frame advertises its window even before enough data arrives
  // to use it. Reject excessive windows before allocating decoder history.
  ZSTD_CCtx *encoder = ZSTD_createCCtx();
  require(encoder != nullptr && !ZSTD_isError(ZSTD_CCtx_setParameter(
                                    encoder, ZSTD_c_windowLog, 20)),
          "test encoder setup failed");
  encoded.resize(ZSTD_compressBound(payload.size()));
  ZSTD_inBuffer input{payload.data(), payload.size(), 0};
  ZSTD_outBuffer output{encoded.data(), encoded.size(), 0};
  require(!ZSTD_isError(ZSTD_compressStream2(encoder, &output, &input,
                                             ZSTD_e_continue)) &&
              input.pos == input.size,
          "test streaming compression failed");
  require(ZSTD_compressStream2(encoder, &output, &input, ZSTD_e_end) == 0,
          "test frame finish failed");
  ZSTD_freeCCtx(encoder);
  encoded.resize(output.pos);
  check_zstd_body(encoded, payload, false, encoded.size());
}

void check_rejected_request_encoding(
    const std::vector<const char *> &encodings) {
  h2_pair pair;
  init_pair_sockets(&pair);
  raw_h2_peer client(pair.client.connfd, false);
  std::vector<nghttp2_nv> headers = {
      raw_h2_header(":method", "POST"), raw_h2_header(":scheme", "http"),
      raw_h2_header(":path", "/"), raw_h2_header(":authority", "lupine")};
  for (const char *encoding : encodings) {
    headers.push_back(raw_h2_header("content-encoding", encoding));
  }
  require(nghttp2_submit_headers(client.session, NGHTTP2_FLAG_NONE, -1, nullptr,
                                 headers.data(), headers.size(), nullptr) > 0 &&
              nghttp2_session_send(client.session) == 0,
          "raw request failed");
  require(rpc_http2_server_init_with_metadata(&pair.server, nullptr) < 0,
          "server accepted an unsupported request encoding");
}

void test_server_rejects_unsupported_request_encoding() {
  check_rejected_request_encoding({"lz4"});
  check_rejected_request_encoding({"lupine-block-v1"});
  check_rejected_request_encoding({"lz4", "zstd"});
}

// A bulk connection inherits locality before opening its first stream.
void test_client_identity_encoding_headers() {
  h2_pair pair;
  init_pair_sockets(&pair);
  pair.client.hairpin = true;
  require(rpc_http2_client_init(&pair.client) == 0, "client init");
  raw_h2_peer server(pair.server.connfd, true, nullptr);
  server.receive_headers(1);
  require(rpc_http2_lane_stream(&pair.client, 1) > 0, "lane open");
  server.receive_headers(2);
  require(server.encodings.empty(), "identity client sent content-encoding");
  require(server.accepted == std::vector<std::string>({"identity", "identity"}),
          "identity client did not ask for identity responses");
  require(rpc_http2_client_await_ready(&pair.client) == 0,
          "client rejected an identity response");
}

void test_server_honors_identity_accept_encoding() {
  h2_pair pair;
  init_pair_sockets(&pair);
  raw_h2_peer client(pair.client.connfd, false);
  std::array<nghttp2_nv, 5> headers = {
      raw_h2_header(":method", "POST"), raw_h2_header(":scheme", "http"),
      raw_h2_header(":path", "/"), raw_h2_header(":authority", "lupine"),
      raw_h2_header("accept-encoding", "identity")};
  require(nghttp2_submit_headers(client.session, NGHTTP2_FLAG_NONE, -1, nullptr,
                                 headers.data(), headers.size(), nullptr) > 0 &&
              nghttp2_session_send(client.session) == 0,
          "raw request failed");
  require(rpc_http2_server_init_with_metadata(&pair.server, nullptr) == 0,
          "server rejected an identity request");
  client.receive_headers(1);
  require(client.encodings.empty(), "server compressed an identity response");
}

void init_raw_server_peer(h2_pair *pair) {
  init_pair_sockets(pair);
  require(rpc_http2_client_init(&pair->client) == 0, "client h2 init failed");
  constexpr char preface[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
  std::array<unsigned char, sizeof(preface) - 1> received = {};
  require(
      raw_read_exact(pair->server.connfd, received.data(), received.size()) &&
          memcmp(received.data(), preface, received.size()) == 0,
      "client HTTP/2 preface missing");
}

void write_process_control_frame(lupine_socket_t socket, char command,
                                 const std::string &checkpoint) {
  std::vector<unsigned char> frame(9, 0);
  frame[2] = static_cast<unsigned char>(checkpoint.size() + 1);
  frame[3] = LUPINE_HANDOFF_CONTROL_FRAME;
  frame.push_back(static_cast<unsigned char>(command));
  frame.insert(frame.end(), checkpoint.begin(), checkpoint.end());
  require(raw_write_all(socket, frame.data(), frame.size()),
          "process control write failed");
}

void test_process_control_preserves_queued_output() {
  h2_pair pair;
  init_raw_server_peer(&pair);
  const unsigned char settings[] = {0, 0, 0, NGHTTP2_SETTINGS, 0, 0, 0, 0, 0};
  require(raw_write_all(pair.server.connfd, settings, sizeof(settings)),
          "server SETTINGS write failed");
  const std::string checkpoint = "connection.1";
  int32_t stream = rpc_http2_dispatch_stream(&pair.client);
  for (char command : {'P', 'X'}) {
    write_process_control_frame(pair.server.connfd, command, checkpoint);
    char received;
    std::string key;
    require(lupine_handoff_receive_control(&pair.client, &received, &key) ==
                    0 &&
                received == command && key == checkpoint,
            "process control did not preserve command and generation");
  }
  require(write_bytes(&pair.client, "queued", 6) == 0,
          "writing after a park failed");
  std::array<unsigned char, 9> header;
  do {
    require(raw_read_frame(pair.server.connfd, &header),
            "data written after a park was lost");
  } while (header[3] != NGHTTP2_DATA);
  int32_t received_stream = (static_cast<int32_t>(header[5]) << 24) |
                            (static_cast<int32_t>(header[6]) << 16) |
                            (static_cast<int32_t>(header[7]) << 8) | header[8];
  require(received_stream == stream,
          "a park restarted HTTP/2 instead of keeping the stream");
}

void test_response_wait_sends_transport_heartbeat() {
  h2_pair pair;
  init_raw_server_peer(&pair);
  rpc_http2_client_start_heartbeat(&pair.client);

  rpc_http2_response_wait_begin(&pair.client);
  bool received_ping = false;
  for (int frame_count = 0; frame_count < 8 && !received_ping; ++frame_count) {
    std::array<unsigned char, 9> header = {};
    require(raw_read_frame(pair.server.connfd, &header),
            "heartbeat frame read failed");
    received_ping =
        header[3] == NGHTTP2_PING && (header[4] & NGHTTP2_FLAG_ACK) == 0;
  }
  rpc_http2_response_wait_end(&pair.client);
  require(received_ping, "response wait did not emit an HTTP/2 PING heartbeat");
}

void test_data_provider_frame_sizing() {
  h2_pair pair;
  init_raw_server_peer(&pair);

  constexpr uint32_t kPeerFrameSize = 1024 * 1024;
  std::array<unsigned char, 21> settings = {};
  settings[2] = 12;
  settings[3] = NGHTTP2_SETTINGS;
  settings[9] = NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE >> 8;
  settings[10] = NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE;
  settings[11] = static_cast<unsigned char>(kPeerFrameSize >> 24);
  settings[12] = static_cast<unsigned char>(kPeerFrameSize >> 16);
  settings[13] = static_cast<unsigned char>(kPeerFrameSize >> 8);
  settings[14] = static_cast<unsigned char>(kPeerFrameSize);
  settings[15] = NGHTTP2_SETTINGS_MAX_FRAME_SIZE >> 8;
  settings[16] = NGHTTP2_SETTINGS_MAX_FRAME_SIZE;
  settings[17] = static_cast<unsigned char>(kPeerFrameSize >> 24);
  settings[18] = static_cast<unsigned char>(kPeerFrameSize >> 16);
  settings[19] = static_cast<unsigned char>(kPeerFrameSize >> 8);
  settings[20] = static_cast<unsigned char>(kPeerFrameSize);
  require(raw_write_all(pair.server.connfd, settings.data(), settings.size()),
          "failed to send large-frame SETTINGS");
  std::array<unsigned char, 13> window_update = {};
  window_update[2] = 4;
  window_update[3] = NGHTTP2_WINDOW_UPDATE;
  window_update[9] = static_cast<unsigned char>(kPeerFrameSize >> 24);
  window_update[10] = static_cast<unsigned char>(kPeerFrameSize >> 16);
  window_update[11] = static_cast<unsigned char>(kPeerFrameSize >> 8);
  window_update[12] = static_cast<unsigned char>(kPeerFrameSize);
  require(raw_write_all(pair.server.connfd, window_update.data(),
                        window_update.size()),
          "failed to enlarge the connection window");

  bool received_ack = false;
  while (!received_ack) {
    std::array<unsigned char, 9> header = {};
    require(raw_read_frame(pair.server.connfd, &header),
            "failed to read large-frame SETTINGS acknowledgement");
    received_ack =
        header[3] == NGHTTP2_SETTINGS && (header[4] & NGHTTP2_FLAG_ACK) != 0;
  }

  std::vector<unsigned char> payload(256 * 1024);
  fill_lcg(payload, 43);

  std::atomic<int> write_result{-1};
  std::thread writer([&] {
    write_result.store(
        write_bytes(&pair.client, payload.data(), payload.size()));
  });
  size_t max_data_frame_size = 0;
  size_t decoded_bytes = 0;
  ZSTD_DCtx *decoder = ZSTD_createDCtx();
  require(decoder != nullptr, "test decoder allocation failed");
  for (int frame_count = 0; frame_count < 8 && decoded_bytes < payload.size();
       ++frame_count) {
    std::array<unsigned char, 9> header = {};
    std::vector<unsigned char> encoded;
    require(raw_read_frame(pair.server.connfd, &header, &encoded),
            "failed to read compressed DATA frame");
    if (header[3] == NGHTTP2_DATA) {
      size_t data_frame_size = (static_cast<size_t>(header[0]) << 16) |
                               (static_cast<size_t>(header[1]) << 8) |
                               header[2];
      max_data_frame_size = std::max(max_data_frame_size, data_frame_size);
      ZSTD_inBuffer input{encoded.data(), encoded.size(), 0};
      std::vector<unsigned char> decoded(payload.size());
      ZSTD_outBuffer output{decoded.data(), decoded.size(), 0};
      require(!ZSTD_isError(ZSTD_decompressStream(decoder, &output, &input)),
              "invalid compressed payload");
      decoded_bytes += output.pos;
    }
  }
  writer.join();
  ZSTD_freeDCtx(decoder);
  require(decoded_bytes == payload.size(), "first payload was not drained");
  require(write_result.load() == 0, "large-frame write failed");
  require(max_data_frame_size > 16 * 1024,
          "compressed provider fell back to 16 KiB DATA frames");

  std::vector<unsigned char> zeros(16 * 1024 * 1024);
  write_result.store(-1);
  std::thread compressible_writer([&] {
    write_result.store(write_bytes(&pair.client, zeros.data(), zeros.size()));
  });
  size_t data_frame_size = 0;
  while (data_frame_size == 0) {
    std::array<unsigned char, 9> header = {};
    require(raw_read_frame(pair.server.connfd, &header),
            "failed to read compressible DATA frame");
    if (header[3] == NGHTTP2_DATA) {
      data_frame_size = (static_cast<size_t>(header[0]) << 16) |
                        (static_cast<size_t>(header[1]) << 8) | header[2];
    }
  }
  compressible_writer.join();

  require(write_result.load() == 0, "compressible streaming write failed");
  require(data_frame_size < 32 * 1024,
          "compressed provider buffered too much logical input");
}

void test_client_to_server() {
  h2_pair pair;
  init_pair(&pair);
  std::string message = "hello over h2";
  std::string received;
  std::thread reader(
      [&] { received = read_string(&pair.server, message.size()); });
  write_all(&pair.client, {message});
  reader.join();
  require(received == message, "client-to-server payload mismatch");
}

void test_server_receives_workload_id() {
  h2_pair pair;
  init_pair_sockets(&pair);
  pair.client.workload_id = "job-123:worker-0";
  require(rpc_http2_client_init(&pair.client) == 0, "client h2 init failed");
  require(rpc_http2_server_init_with_metadata(&pair.server, nullptr) == 0,
          "server h2 init failed");
  write_all(&pair.client, {"x"});
  require(read_string(&pair.server, 1) == "x",
          "server did not receive workload test payload");
  const char *workload_id = rpc_http2_workload_id(&pair.server);
  require(workload_id != nullptr &&
              std::string(workload_id) == "job-123:worker-0",
          "server did not retain x-lupine-workload-id");
}

void test_server_to_client_after_request_headers() {
  h2_pair pair;
  init_pair(&pair);
  std::string request = "request";
  std::string response = "response";
  std::string received_request;
  std::thread reader(
      [&] { received_request = read_string(&pair.server, request.size()); });
  write_all(&pair.client, {request});
  reader.join();
  require(received_request == request, "server did not receive request");

  write_all(&pair.server, {response});
  require(read_string(&pair.client, response.size()) == response,
          "server-to-client payload mismatch");
}

void test_head_probe_cuda_version_metadata(const char *expected_cuda_version) {
  h2_pair pair;
  init_pair_sockets(&pair);

  const char *cuda_version = nullptr;
  std::thread probe(
      [&] { cuda_version = rpc_http2_client_probe(&pair.client); });
  int server_result = 0;
  if (expected_cuda_version != nullptr) {
    const rpc_http2_server_metadata metadata = {expected_cuda_version};
    server_result =
        rpc_http2_server_init_with_metadata(&pair.server, &metadata);
  } else {
    server_result = rpc_http2_server_init_with_metadata(&pair.server, nullptr);
  }
  probe.join();

  require(server_result == 1, "HEAD / was not handled as a metadata request");
  if (expected_cuda_version != nullptr) {
    require(cuda_version != nullptr &&
                std::string(cuda_version) == expected_cuda_version,
            "HEAD / omitted CUDA version");
  } else {
    require(cuda_version == nullptr,
            "HEAD / advertised an unknown CUDA version");
  }
}

#if !defined(_WIN32) && !defined(__APPLE__)
void test_client_retries_va_conflict_on_same_connection() {
  h2_pair pair;
  init_pair_sockets(&pair);

  long page_size = sysconf(_SC_PAGESIZE);
  require(page_size > 0, "could not determine the test page size");
  void *occupied = mmap(nullptr, static_cast<size_t>(page_size), PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(occupied != MAP_FAILED, "could not reserve the test page");
  pair.client.va_base = reinterpret_cast<uintptr_t>(occupied);
  pair.client.va_size = static_cast<size_t>(page_size);
  uintptr_t base = pair.client.va_base;
  size_t size = pair.client.va_size;
  lupine_socket_t socket = pair.client.connfd;

  int server_result = -1;
  std::thread server([&] {
    server_result = rpc_http2_server_init_with_metadata(&pair.server, nullptr);
  });
  require(rpc_http2_client_init(&pair.client) == LUPINE_RPC_HTTP2_VA_CONFLICT,
          "server did not reject the occupied test arena");

  lupine_va_release(&pair.client);
  pair.client.va_base = base;
  pair.client.va_size = size;
  pair.client.va_next = 0;
  require(rpc_http2_client_retry_handshake(&pair.client) == 0,
          "client did not retry the arena handshake");
  server.join();

  require(server_result == 0, "server did not accept the retried arena");
  require(pair.client.connfd == socket,
          "arena retry replaced the HTTP/2 connection");
  // The server owns the accepted test mapping in this single-process pair.
  pair.client.va_base = 0;
  pair.client.va_size = 0;
  pair.client.va_next = 0;
}
#endif

void test_client_await_ready_reports_bulk_token(bool advertise,
                                                bool tunnel = false) {
  h2_pair pair;
  init_pair_sockets(&pair);

  std::string token;
  std::thread client([&] {
    require(rpc_http2_client_init(&pair.client) == 0, "client h2 init failed");
    require(rpc_http2_client_await_ready(&pair.client) == 0,
            "matching builds were not accepted");
    const char *peer_token = rpc_http2_peer_bulk_token(&pair.client);
    token = peer_token == nullptr ? "" : peer_token;
  });
  const rpc_http2_server_metadata metadata = {
      nullptr,
      advertise ? "0123456789abcdef0123456789abcdef" : nullptr,
      nullptr,
      tunnel ? "abcdef0123456789abcdef0123456789" : nullptr,
  };
  require(rpc_http2_server_init_with_metadata(&pair.server, &metadata) == 0,
          "server h2 init failed");
  client.join();

  require(token == (advertise ? "0123456789abcdef0123456789abcdef" : ""),
          "bulk token was reported incorrectly");
  require(rpc_http2_peer_bulk_tunnel(&pair.client) ==
                  (tunnel ? metadata.bulk_tunnel : "") &&
              rpc_http2_peer_bulk_raw(&pair.client) == advertise,
          "a bulk tunnel and raw TCP must be negotiated independently");
}

void test_client_metadata_report(bool old_receiver = false,
                                 const std::string &identity = "") {
  if (identity.empty())
    lupine_test_unsetenv("LUPINE_WORKLOAD_ID");
  else
    lupine_test_setenv("LUPINE_WORKLOAD_ID", identity.c_str());
  h2_pair pair;
  init_pair_sockets(&pair);

  constexpr int kFollowupOp = 0x12345;
  constexpr int kFollowupValue = 17;
  int report_result = -1;
  int followup_result = -1;
  std::thread client([&] {
    require(rpc_http2_client_init(&pair.client) == 0, "client h2 init failed");
    require(rpc_http2_client_await_ready(&pair.client) == 0,
            "client h2 readiness failed");
    report_result = lupine_report_client_metadata(&pair.client, "test");
    require(rpc_write_start_request(&pair.client, kFollowupOp) == 0,
            "follow-up request start failed");
    require(rpc_write(&pair.client, &kFollowupValue, sizeof(kFollowupValue)) ==
                0,
            "follow-up request write failed");
    require(rpc_wait_for_response(&pair.client) == 0,
            "follow-up response wait failed");
    require(rpc_read(&pair.client, &followup_result, sizeof(followup_result)) ==
                0,
            "follow-up response read failed");
    require(rpc_read_end(&pair.client) > 0, "follow-up response end failed");
  });

  require(rpc_http2_server_init_with_metadata(&pair.server, nullptr) == 0,
          "server h2 init failed");
  bind_accepted_stream(&pair.server, "metadata stream bind failed");

  int op = rpc_dispatch(&pair.server, 0);
  require(op == LUPINE_RPC_CLIENT_METADATA, "metadata RPC was not sent");
  lupine_client_metadata_header header = {};
  lupine_client_metadata received = {};
  require(rpc_read(&pair.server, &header, sizeof(header)) == 0,
          "metadata header read failed");
  require(header.version == LUPINE_CLIENT_METADATA_VERSION,
          "metadata version was invalid");
  unsigned char payload[LUPINE_CLIENT_METADATA_MAX_PAYLOAD] = {};
  require(header.payload_size <= sizeof(payload), "metadata payload too large");
  require(rpc_read(&pair.server, payload, header.payload_size) == 0,
          "metadata payload read failed");
  char workload[LUPINE_WORKLOAD_ID_MAX_BYTES + 1] = {};
  if (old_receiver) {
    // Original receiver reads the entire payload, copies only the known prefix.
    memcpy(&received, payload, sizeof(received));
  } else {
    require(lupine_decode_client_metadata(header, payload, &received, workload),
            "metadata decode failed");
  }
  const std::string expected =
      !old_receiver &&
              lupine_valid_workload_id(identity.data(), identity.size())
          ? identity
          : "";
  require(workload == expected, "workload identity was invalid");
  require(received.client_pid != 0 &&
              std::string(received.connection_kind) == "test",
          "metadata payload was invalid");
  int request_id = rpc_read_end(&pair.server);
  require(request_id > 0, "metadata request end failed");
  rpc_async_sequence_end(&pair.server); // as the lane loop does
  op = rpc_dispatch(&pair.server, 0);

  require(op == kFollowupOp, "metadata blocked the next RPC");
  int followup_value = 0;
  require(rpc_read(&pair.server, &followup_value, sizeof(followup_value)) == 0,
          "follow-up request read failed");
  request_id = rpc_read_end(&pair.server);
  require(request_id > 0 && followup_value == kFollowupValue,
          "follow-up request was invalid");
  int response = followup_value + 1;
  require(rpc_write_start_response(&pair.server, request_id) == 0 &&
              rpc_write(&pair.server, &response, sizeof(response)) == 0 &&
              rpc_write_end(&pair.server) == request_id,
          "follow-up response failed");
  rpc_unbind_http2_stream(&pair.server);
  client.join();

  require(report_result == 0, "metadata report failed");
  require(followup_result == kFollowupValue + 1,
          "connection did not continue after metadata");
}

// Arena bookkeeping is pure arithmetic over the conn fields, so it is checked
// without reserving anything: the sanitizers own disjoint VA bands and neither
// can host a real reservation the other can.
void test_va_claim_bumps_within_arena() {
  conn_t conn = {};
  conn.va_base = 0x2000000000;
  conn.va_size = 0x1000;
  conn.va_next = conn.va_base;
  constexpr size_t kAlign = 0x200000;

  // The base is already aligned, so the first span fits even in a tiny arena;
  // the next one has to skip a full alignment stride and no longer does.
  uintptr_t claimed = 0;
  require(lupine_va_claim(&conn, 0x100, kAlign, &claimed) &&
              claimed == conn.va_base,
          "aligned base rejected a span that fits");
  uintptr_t beyond = 0;
  require(!lupine_va_claim(&conn, 0x100, kAlign, &beyond),
          "claim aligned past the end of the arena");
  uintptr_t cursor = conn.va_next;
  require(!lupine_va_claim(&conn, 0x100, kAlign, &beyond) &&
              conn.va_next == cursor,
          "a rejected claim advanced the arena cursor");

  conn.va_base = 0x2000000000;
  conn.va_size = 0x800000;
  conn.va_next = conn.va_base;
  require(lupine_va_claim(&conn, 0x100, kAlign, &claimed) &&
              claimed == conn.va_base,
          "first claim did not start at the arena base");
  uintptr_t second = 0;
  require(lupine_va_claim(&conn, 0x100, kAlign, &second) &&
              second == conn.va_base + kAlign,
          "second claim did not advance to the next aligned span");
  require(second - claimed >= 0x100, "claims overlapped");

  require(!lupine_va_claim(&conn, conn.va_size, kAlign, &claimed),
          "claim exceeded the arena bounds");
  require(!lupine_va_claim(&conn, 0, kAlign, &claimed),
          "zero-sized claim was accepted");
  require(!lupine_va_claim(&conn, 0x100, 0x300000, &claimed),
          "non-power-of-two alignment was accepted");
  conn.va_size = 0;
  require(!lupine_va_claim(&conn, 0x100, kAlign, &claimed),
          "claim succeeded without an arena");
}

// Concurrent claims must hand out disjoint spans; the cursor is advanced with a
// compare-exchange rather than a lock.
void test_va_claim_is_disjoint_under_contention() {
  conn_t conn = {};
  conn.va_base = 0x2000000000;
  conn.va_size = 0x4000000;
  conn.va_next = conn.va_base;
  constexpr size_t kAlign = 0x1000;
  constexpr size_t kPerThread = 512;

  // Release the workers together and give them enough iterations that a lost
  // update shows up; a handful of staggered claims never collide.
  std::array<std::vector<uintptr_t>, 8> claims;
  std::atomic<unsigned> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> workers;
  for (auto &bucket : claims) {
    bucket.reserve(kPerThread);
    workers.emplace_back([&bucket, &conn, &ready, &go, kPerThread, kAlign] {
      ready.fetch_add(1, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) {
      }
      for (size_t i = 0; i < kPerThread; ++i) {
        uintptr_t claimed = 0;
        if (lupine_va_claim(&conn, kAlign, kAlign, &claimed)) {
          bucket.push_back(claimed);
        }
      }
    });
  }
  while (ready.load(std::memory_order_acquire) < claims.size()) {
  }
  go.store(true, std::memory_order_release);
  for (std::thread &worker : workers) {
    worker.join();
  }
  std::vector<uintptr_t> all;
  for (const auto &bucket : claims) {
    all.insert(all.end(), bucket.begin(), bucket.end());
  }
  require(all.size() == claims.size() * kPerThread,
          "a concurrent claim failed");
  std::sort(all.begin(), all.end());
  require(std::adjacent_find(all.begin(), all.end()) == all.end(),
          "concurrent claims returned the same span twice");
}

// The client starts from its own window and needs the peer's stated window on
// the same connection to correct itself when the two differ.
void test_client_await_ready_reports_va_window() {
  h2_pair pair;
  init_pair_sockets(&pair);

  lupine_va_window peer = {};
  bool stated = false;
  std::thread client([&] {
    require(rpc_http2_client_init(&pair.client) == 0, "client h2 init failed");
    require(rpc_http2_client_await_ready(&pair.client) == 0,
            "client was not accepted");
    stated = rpc_http2_peer_va_window(&pair.client, &peer);
  });
  require(rpc_http2_server_init_with_metadata(&pair.server, nullptr) == 0,
          "server h2 init failed");
  client.join();

  const lupine_va_window local = lupine_va_local_window();
  if (local.size == 0) {
    require(!stated, "a host with no arena still advertised a window");
  } else {
    require(stated, "the response did not carry the arena window");
    require(peer.base == local.base && peer.size == local.size,
            "advertised window did not match the local one");
  }
  rpc_http2_destroy(&pair.client);
  rpc_http2_destroy(&pair.server);
}

// The arena constants and the alias region have to stay clear of each other: an
// overlap would let a transport write land inside the protection-managed read
// view it is supposed to bypass.
void test_va_window_and_aliases_are_disjoint() {
  const lupine_va_window window = lupine_va_local_window();
  if (window.size == 0) {
    return;
  }
  require(window.size / LUPINE_VA_ARENA_COUNT != 0,
          "the stated window offered no room for a slot");
  require(window.base <= UINTPTR_MAX - window.size,
          "window runs past the top of the address space");
  require(LUPINE_VA_WRITE_BASE >= window.base + window.size ||
              LUPINE_VA_WRITE_BASE + window.size <= window.base,
          "writable aliases overlap the arena window");
}

static std::atomic<uintptr_t> test_external_alias_host{0};
static std::atomic<uintptr_t> test_external_alias_write{0};
static std::atomic<size_t> test_external_alias_size{0};

static void *test_host_allocation_alias_hook(uintptr_t start, size_t size) {
  uintptr_t host = test_external_alias_host.load(std::memory_order_acquire);
  size_t len = test_external_alias_size.load(std::memory_order_acquire);
  uintptr_t alias = test_external_alias_write.load(std::memory_order_acquire);
  if (host == 0 || alias == 0 || size == 0 || size > len || start < host ||
      start - host > len - size) {
    return nullptr;
  }
  return reinterpret_cast<void *>(alias + (start - host));
}

void test_va_free_list_reuse_and_coalescing() {
  constexpr uintptr_t kBase = UINT64_C(0x2000000000);
  constexpr size_t kArenaSize = UINT64_C(0x800000000); // 32 GiB
  constexpr size_t k2MiB = 2 * 1024 * 1024;
  constexpr size_t k1GiB = size_t{1} << 30;

  lupine_va_free_list arena;
  arena.init(kBase, kArenaSize);

  // Over 32 GiB cumulative 2 MiB alloc/free cycles must reuse reclaimed space.
  for (size_t i = 0; i < 20000; ++i) {
    uintptr_t ptr = 0;
    require(arena.claim(k2MiB, k2MiB, &ptr) && ptr == kBase,
            "2 MiB alloc/free cycle did not reclaim the arena base");
    arena.release(ptr, k2MiB);
  }
  require(arena.range_count() == 1,
          "repeated 2 MiB releases did not coalesce back into one range");

  // Over 32 GiB cumulative 1 GiB alloc/free cycles.
  for (size_t i = 0; i < 64; ++i) {
    uintptr_t ptr = 0;
    require(arena.claim(k1GiB, k2MiB, &ptr) && ptr == kBase,
            "1 GiB alloc/free cycle did not reclaim the arena base");
    arena.release(ptr, k1GiB);
  }

  // Verify left, right, and 3-way coalescing plus rollback reclamation.
  uintptr_t a = 0, b = 0, c = 0;
  require(arena.claim(k1GiB, k2MiB, &a) && a == kBase, "claim a failed");
  require(arena.claim(k1GiB, k2MiB, &b) && b == kBase + k1GiB,
          "claim b failed");
  require(arena.claim(k1GiB, k2MiB, &c) && c == kBase + 2 * k1GiB,
          "claim c failed");
  arena.release(a, k1GiB);
  arena.release(c, k1GiB);
  require(arena.range_count() == 2, "expected two free ranges around b");
  arena.release(b, k1GiB);
  require(arena.range_count() == 1,
          "3-way coalescing did not merge back into the full 32 GiB range");

  // Full-arena claim succeeds after coalescing; invalid claims fail cleanly.
  uintptr_t full = 0;
  require(arena.claim(kArenaSize, k2MiB, &full) && full == kBase,
          "full 32 GiB claim failed after coalescing");
  uintptr_t extra = 0;
  require(!arena.claim(k2MiB, k2MiB, &extra), "exhausted arena accepted claim");
  arena.release(full, kArenaSize);
  require(!arena.claim(0, k2MiB, &extra), "zero-sized claim was accepted");
  require(!arena.claim(k2MiB, 3 * k2MiB, &extra),
          "non-power-of-two alignment was accepted");
}

void test_vmm_failed_free_preserves_metadata() {
  constexpr uintptr_t kBase = UINT64_C(0x2000000000);
  constexpr size_t kArenaSize = UINT64_C(0x800000000);
  constexpr size_t k2MiB = 2 * 1024 * 1024;

  lupine_va_free_list arena;
  arena.init(kBase, kArenaSize);
  uintptr_t ptr = 0;
  require(arena.claim(k2MiB, k2MiB, &ptr) && ptr == kBase, "claim failed");

  lupine_vmm_release_progress progress;
  int sync_calls = 0;
  int unmap_calls = 0;
  int release_calls = 0;

  // Step 1: unmap fails -> sync ran, handle release did NOT run, VA stays held.
  int rc = lupine_vmm_complete_free(
      &progress, 0, [&] { ++sync_calls; },
      [&] {
        ++unmap_calls;
        return 700;
      },
      [&] {
        ++release_calls;
        return 0;
      });
  require(rc == 700 && !progress.unmapped && sync_calls == 1 &&
              unmap_calls == 1 && release_calls == 0,
          "failed unmap did not preserve mapping progress");
  uintptr_t next = 0;
  require(arena.claim(k2MiB, k2MiB, &next) && next == kBase + k2MiB,
          "failed unmap prematurely returned VA span to free list");
  arena.release(next, k2MiB);

  // Step 2: unmap succeeds, handle release fails -> unmapped=true preserved.
  rc = lupine_vmm_complete_free(
      &progress, 0, [&] { ++sync_calls; },
      [&] {
        ++unmap_calls;
        return 0;
      },
      [&] {
        ++release_calls;
        return 1;
      });
  require(rc == 1 && progress.unmapped && sync_calls == 2 && unmap_calls == 2 &&
              release_calls == 1,
          "failed handle release did not preserve unmapped state");

  // Step 3: retry skips sync + unmap and completes handle release, then frees
  // VA.
  rc = lupine_vmm_complete_free(
      &progress, 0, [&] { ++sync_calls; },
      [&] {
        ++unmap_calls;
        return 0;
      },
      [&] {
        ++release_calls;
        return 0;
      });
  require(rc == 0 && sync_calls == 2 && unmap_calls == 2 && release_calls == 2,
          "retry after unmap re-ran sync or unmap");
  arena.release(ptr, k2MiB);
  require(arena.range_count() == 1,
          "VA span did not coalesce after completed free");
}

void test_vmm_context_teardown_order() {
  constexpr uintptr_t kBase = UINT64_C(0x2000000000);
  constexpr size_t kArenaSize = UINT64_C(0x800000000);
  constexpr size_t k2MiB = 2 * 1024 * 1024;

  struct mock_flush {
    std::mutex mutex;
    bool destroyed = false;
    std::vector<std::string> *log = nullptr;

    void flush_with_barrier(std::atomic<bool> &entered,
                            std::atomic<bool> &allow_exit) {
      std::lock_guard<std::mutex> lock(mutex);
      entered.store(true, std::memory_order_release);
      while (!allow_exit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      log->push_back("flush_done");
    }

    void destroy() {
      std::lock_guard<std::mutex> lock(mutex);
      if (!destroyed) {
        destroyed = true;
        log->push_back("flush_destroyed");
      }
    }
  };

  lupine_va_free_list arena;
  arena.init(kBase, kArenaSize);
  uintptr_t ctx1_ptr = 0, ctx2_ptr = 0;
  require(arena.claim(k2MiB, k2MiB, &ctx1_ptr), "ctx1 claim failed");
  require(arena.claim(k2MiB, k2MiB, &ctx2_ptr), "ctx2 claim failed");

  std::vector<std::string> events;
  auto ctx1_flush = std::make_shared<mock_flush>();
  ctx1_flush->log = &events;
  std::atomic<bool> entered{false};
  std::atomic<bool> allow_exit{false};

  std::thread flusher(
      [&] { ctx1_flush->flush_with_barrier(entered, allow_exit); });
  while (!entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }

  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    allow_exit.store(true, std::memory_order_release);
  });

  // Teardown waits for in-flight flush, destroys flush resources, then syncs +
  // unmaps + releases ctx1's mapping while leaving ctx2's mapping intact.
  ctx1_flush->destroy();
  lupine_vmm_release_progress progress;
  int rc = lupine_vmm_complete_free(
      &progress, 0, [&] { events.push_back("ctx_sync"); },
      [&] {
        events.push_back("unmap");
        return 0;
      },
      [&] {
        events.push_back("release_handle");
        return 0;
      });
  require(rc == 0, "teardown free failed");
  arena.release(ctx1_ptr, k2MiB);
  flusher.join();
  releaser.join();

  require(events.size() == 5 && events[0] == "flush_done" &&
              events[1] == "flush_destroyed" && events[2] == "ctx_sync" &&
              events[3] == "unmap" && events[4] == "release_handle",
          "context teardown ran out of order");
  uintptr_t reused = 0;
  require(arena.claim(k2MiB, k2MiB, &reused) && reused == ctx1_ptr,
          "teardown did not reclaim ctx1 VA span");
  arena.release(reused, k2MiB);
  arena.release(ctx2_ptr, k2MiB);
  require(arena.range_count() == 1, "arena did not coalesce after ctx2 free");
}

#if !defined(_WIN32) && !defined(__APPLE__)
void test_out_of_arena_host_alias_read() {
  long page_size_long = sysconf(_SC_PAGESIZE);
  require(page_size_long > 0, "could not query page size");
  size_t page_size = static_cast<size_t>(page_size_long);

  int fd = -1;
#ifdef SYS_memfd_create
  fd = static_cast<int>(syscall(SYS_memfd_create, "lupine-ext-alias", 0));
#endif
  if (fd < 0) {
    return;
  }
  require(ftruncate(fd, static_cast<off_t>(page_size)) == 0,
          "ftruncate failed for out-of-arena alias test");

  // Pick a free address outside the synthetic arena and re-map it via
  // MAP_FIXED_NOREPLACE, mirroring a Windows server's driver-chosen host ptr.
  void *probe =
      mmap(nullptr, page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(probe != MAP_FAILED, "probe mmap failed");
  munmap(probe, page_size);
  int fixed_flags = MAP_SHARED;
#ifdef MAP_FIXED_NOREPLACE
  fixed_flags |= MAP_FIXED_NOREPLACE;
#else
  fixed_flags |= 0x100000;
#endif
  void *host =
      mmap(probe, page_size, PROT_READ | PROT_WRITE, fixed_flags, fd, 0);
  void *alias =
      mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  require(host == probe && alias != MAP_FAILED && alias != host,
          "out-of-arena shared views failed to map");
  require(mprotect(host, page_size, PROT_READ) == 0,
          "failed to write-protect primary out-of-arena host view");

  test_external_alias_host.store(reinterpret_cast<uintptr_t>(host),
                                 std::memory_order_release);
  test_external_alias_write.store(reinterpret_cast<uintptr_t>(alias),
                                  std::memory_order_release);
  test_external_alias_size.store(page_size, std::memory_order_release);

  h2_pair pair;
  init_pair(&pair);
  // Give the client connection an arena that does NOT contain `host`.
  pair.client.va_base = UINT64_C(0x2000000000);
  pair.client.va_size = UINT64_C(0x800000000);
  pair.client.w_offset = static_cast<intptr_t>(LUPINE_VA_WRITE_BASE) -
                         static_cast<intptr_t>(pair.client.va_base);

  const std::string payload = "out-of-arena-identity-host-payload";
  void *resolved = rpc_host_allocation_alias(
      &pair.client, static_cast<unsigned char *>(host) + 16, payload.size());
  require(resolved == static_cast<unsigned char *>(alias) + 16,
          "rpc_host_allocation_alias did not resolve per-allocation alias");

  std::thread server([&] {
    int32_t stream = rpc_http2_accept_stream(&pair.server);
    require(stream > 0 && rpc_bind_http2_stream(&pair.server, stream) == 0,
            "server stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == 0x777, "server dispatch failed");
    int req_id = rpc_read_end(&pair.server);
    require(req_id > 0, "server read_end failed");
    require(rpc_write_start_response(&pair.server, req_id) == 0 &&
                rpc_write(&pair.server, payload.data(), payload.size()) == 0 &&
                rpc_write_end(&pair.server) > 0,
            "server response write failed");
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, 0x777) == 0 &&
              rpc_wait_for_response(&pair.client) == 0 &&
              rpc_read(&pair.client, static_cast<unsigned char *>(host) + 16,
                       payload.size()) == 0 &&
              rpc_read_end(&pair.client) > 0,
          "rpc_read into PROT_READ out-of-arena host view failed");
  server.join();

  require(std::memcmp(static_cast<unsigned char *>(host) + 16, payload.data(),
                      payload.size()) == 0,
          "primary out-of-arena host view did not observe alias-written bytes");

  // Clear synthetic arena fields so teardown does not munmap unreserved VA.
  pair.client.va_base = 0;
  pair.client.va_size = 0;
  pair.client.w_offset = 0;
  test_external_alias_host.store(0, std::memory_order_release);
  test_external_alias_write.store(0, std::memory_order_release);
  test_external_alias_size.store(0, std::memory_order_release);
  munmap(host, page_size);
  munmap(alias, page_size);
}
#endif

// A backend that must reserve arenas through its own driver replaces both the
// stated window and the reservation itself, so the core has to defer to it
// rather than to its own fixed mapping. Installation is one-shot.
constexpr uintptr_t kMockWinVaBase = UINT64_C(0x2000000000);
constexpr size_t kMockWinVaSize = UINT64_C(0x4000000000);
constexpr size_t kMockWinArenaSize = kMockWinVaSize / LUPINE_VA_ARENA_COUNT;

lupine_va_window provider_window_value = {kMockWinVaBase, kMockWinVaSize};
bool provider_window_called = false;
bool provider_allow_reserve = false;
uintptr_t provider_colliding_base = 0;
std::vector<std::pair<uintptr_t, size_t>> provider_reserve_attempts;
std::vector<std::pair<uintptr_t, size_t>> provider_releases;

bool provider_window(lupine_va_window *window) {
  provider_window_called = true;
  *window = provider_window_value;
  return provider_window_value.size != 0;
}

int provider_reserve(conn_t *, uintptr_t base, size_t size) {
  provider_reserve_attempts.emplace_back(base, size);
  if (!provider_allow_reserve || size == 0 ||
      size > provider_window_value.size || base < provider_window_value.base ||
      base - provider_window_value.base > provider_window_value.size - size ||
      base == provider_colliding_base) {
    return -1;
  }
  return 0;
}

void provider_release(conn_t *conn) {
  require(conn != nullptr && conn->va_provider_owned,
          "a non-provider arena was released through the provider");
  provider_releases.emplace_back(conn->va_base, conn->va_size);
}

// Installing a provider is process-wide and one-shot, so these run last.
void test_va_provider_supplies_window() {
  const lupine_va_window builtin = lupine_va_local_window();
  static const rpc_va_provider provider = {provider_window, provider_reserve,
                                           provider_release};
  require(rpc_set_va_provider(nullptr) == -1, "null provider was not rejected");
  require(rpc_set_va_provider(&provider) == 0, "provider install failed");
  require(rpc_set_va_provider(&provider) == -1,
          "provider install was not one-shot");

  provider_window_called = false;
  provider_window_value = {kMockWinVaBase, kMockWinVaSize};
  const lupine_va_window stated = lupine_va_local_window();
  require(provider_window_called, "core did not consult the provider");
  require(stated.base == provider_window_value.base &&
              stated.size == provider_window_value.size,
          "core did not adopt the provider's window");
  require(stated.base != builtin.base || stated.size != builtin.size,
          "provider window was indistinguishable from the built-in one");
  require(LUPINE_VA_WRITE_BASE >= stated.base + stated.size ||
              LUPINE_VA_WRITE_BASE + stated.size <= stated.base,
          "provider window overlaps the client writable alias region");

  // A provider that states no window must not leak the built-in range, or the
  // core would advertise arenas the backend cannot hand out.
  provider_window_value = {};
  require(lupine_va_local_window().size == 0,
          "an empty provider window leaked a non-empty local window");
}

// Simulates a Linux client negotiating with a Windows WDDM server: initial
// out-of-window slot -> 409 carrying the Windows window -> slot 0 collision ->
// 409 -> slot 1 accepted on the same HTTP/2 connection -> aligned claims ->
// provider release on connection teardown.
void test_va_provider_negotiation_collision_claim_and_release() {
  provider_window_value = {kMockWinVaBase, kMockWinVaSize};
  provider_allow_reserve = true;
  provider_colliding_base = kMockWinVaBase;
  provider_reserve_attempts.clear();
  provider_releases.clear();

  {
    h2_pair pair;
    init_pair_sockets(&pair);

    // Attempt 1: optimistic Linux high-window slot outside the WDDM window.
    pair.client.va_base = LUPINE_VA_FIRST_BASE;
    pair.client.va_size = LUPINE_VA_ARENA_SIZE;
    lupine_socket_t socket = pair.client.connfd;

    int server_result = -1;
    std::thread server([&] {
      server_result =
          rpc_http2_server_init_with_metadata(&pair.server, nullptr);
    });

    require(rpc_http2_client_init(&pair.client) == LUPINE_RPC_HTTP2_VA_CONFLICT,
            "server did not reject an out-of-window arena");
    lupine_va_window peer = {};
    require(rpc_http2_peer_va_window(&pair.client, &peer) &&
                peer.base == kMockWinVaBase && peer.size == kMockWinVaSize,
            "409 response did not advertise the provider window");

    // Attempt 2: slot 0 inside the advertised window collides on the server.
    const size_t arena = peer.size / LUPINE_VA_ARENA_COUNT;
    require(arena == kMockWinArenaSize, "unexpected arena slot size");
    pair.client.va_base = peer.base;
    pair.client.va_size = arena;
    pair.client.va_next = 0;
    require(rpc_http2_client_retry_handshake(&pair.client) ==
                LUPINE_RPC_HTTP2_VA_CONFLICT,
            "server did not report collision on slot 0");

    // Attempt 3: slot 1 inside the advertised window succeeds on the same H2.
    pair.client.va_base = peer.base + arena;
    pair.client.va_size = arena;
    pair.client.va_next = 0;
    require(rpc_http2_client_retry_handshake(&pair.client) == 0,
            "server did not accept slot 1 after collision retry");
    server.join();

    require(server_result == 0, "server handshake did not succeed");
    require(pair.client.connfd == socket,
            "window adoption and collision retry replaced the connection");
    require(provider_reserve_attempts.size() == 3,
            "unexpected number of provider reserve attempts");
    require(pair.server.va_base == kMockWinVaBase + arena &&
                pair.server.va_size == arena &&
                pair.server.va_next == kMockWinVaBase + arena &&
                pair.server.va_provider_owned,
            "server arena state did not match the accepted slot");

    // Reject duplicate reservation and zero-sized reservation.
    require(lupine_va_reserve_server(&pair.server, kMockWinVaBase + 2 * arena,
                                     arena) == -1,
            "duplicate server reservation was accepted");
    conn_t empty = {};
    require(lupine_va_reserve_server(&empty, kMockWinVaBase + 2 * arena, 0) ==
                -1,
            "zero-sized server reservation was accepted");

    // Verify 2 MiB VMM-granularity claims inside the provider-owned arena.
    constexpr size_t kVmmGranularity = 2 * 1024 * 1024;
    uintptr_t first = 0;
    uintptr_t second = 0;
    require(lupine_va_claim(&pair.server, kVmmGranularity, kVmmGranularity,
                            &first) &&
                first == pair.server.va_base,
            "first claim in provider arena did not land at va_base");
    require(lupine_va_claim(&pair.server, kVmmGranularity, kVmmGranularity,
                            &second) &&
                second == first + kVmmGranularity,
            "second claim in provider arena did not advance by granularity");
    require(!lupine_va_claim(&pair.server, arena, kVmmGranularity, &second),
            "oversized claim in provider arena was accepted");

    // Clear the synthetic client-side fields so pair teardown does not unmap
    // unreserved addresses; leave pair.server intact to verify rpc_conn_destroy
    // releases through the provider.
    pair.client.va_base = 0;
    pair.client.va_size = 0;
    pair.client.va_next = 0;
  }

  require(provider_releases.size() == 1 &&
              provider_releases[0].first ==
                  kMockWinVaBase + kMockWinArenaSize &&
              provider_releases[0].second == kMockWinArenaSize,
          "connection destroy did not release the provider arena exactly once");
  provider_allow_reserve = false;
}

void test_fragmented_cursors() {
  h2_pair pair;
  init_pair(&pair);
  std::vector<std::string> chunks = {"alpha", "", ":", "beta", ":gamma"};
  std::string received;
  std::thread reader([&] { received = read_string(&pair.server, 16); });
  write_all(&pair.client, chunks);
  reader.join();
  require(received == "alpha:beta:gamma", "fragmented payload mismatch");
}

void test_fragmented_frames_direct() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);
  const std::string expected = "fragmented-data";
  std::string received;
  std::thread reader(
      [&] { received = read_string(&pair.server, expected.size()); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  write_all(&pair.client, {"fragment"});
  write_all(&pair.client, {"ed"});
  write_all(&pair.client, {"-data"});
  reader.join();
  require(received == expected, "fragmented frame mismatch");
}

void test_partial_read_stages_only_overflow() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);
  std::string payload(4096, '\0');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>(i & 0x7f);
  }
  std::string received(payload.size(), '\0');
  std::thread reader([&] {
    require(read_dispatch(&pair.server, received.data(), 7) == 0,
            "partial prefix read failed");
    require(read_dispatch(&pair.server, received.data() + 7,
                          received.size() - 7) == 0,
            "partial suffix read failed");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  write_all(&pair.client, {payload});
  reader.join();
  require(received == payload, "partial read payload mismatch");
}

void test_truncated_read_clears_direct_destination() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);
  std::vector<unsigned char> guarded(48, 0xa5);
  const std::string prefix = "truncated";
  int read_result = 0;
  std::thread reader([&] {
    read_result = read_dispatch(&pair.server, guarded.data() + 8, 32);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  write_all(&pair.client, {prefix});
  rpc_http2_destroy(&pair.client);
  require(shutdown(pair.client.connfd, LUPINE_TEST_SHUT_WR) == 0,
          "truncated writer shutdown failed");
  reader.join();
  require(read_result == -1, "truncated read unexpectedly succeeded");
  require(std::memcmp(guarded.data() + 8, prefix.data(), prefix.size()) == 0,
          "truncated read lost received prefix");
  for (size_t i = 0; i < guarded.size(); ++i) {
    if (i >= 8 && i < 8 + prefix.size()) {
      continue;
    }
    require(guarded[i] == 0xa5, "truncated read wrote outside prefix");
  }
}

void test_shutdown_wakes_idle_reader() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  int32_t lane = rpc_http2_lane_stream(&pair.client, 501);
  require(lane > 0 && rpc_http2_accept_stream(&pair.server) == lane,
          "idle reader lane setup failed");
  int lane_result = 0;
  std::thread lane_reader([&] {
    char byte;
    lane_result = rpc_http2_read_stream(&pair.client, lane, &byte, 1);
  });
  int result = 0;
  std::thread reader([&] {
    char byte;
    result = read_dispatch(&pair.client, &byte, sizeof(byte));
  });
  // Keep the peer alive and silent while the local socket reader blocks.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  rpc_shutdown_transport_socket(&pair.client);
  reader.join();
  lane_reader.join();
  require(lane_result == -1, "shutdown did not wake the idle lane reader");
  require(result == -1, "shutdown did not wake the idle HTTP/2 reader");
  require(pair.client.connfd != LUPINE_INVALID_SOCKET,
          "shutdown closed the socket before transport teardown");
}

void test_destroy_drains_pending_output() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  std::string payload(256 * 1024 + 17, '\0');
  fill_lcg(payload, 37);
  write_all(&pair.server, {payload});
  // Destroy the transport while its socket remains open. Cancelling Windows
  // receives must not discard the writer's queued frames or encoder tail.
  rpc_http2_destroy(&pair.server);
  require(read_string(&pair.client, payload.size()) == payload,
          "transport teardown discarded pending output");
}

void test_close_already_failed_transport_socket() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  // Transport readers mark the logical connection closed before the owner
  // performs descriptor cleanup. That state must not suppress shutdown: a
  // peer can otherwise retain its per-connection resources indefinitely.
  pair.client.closed = 1;
  rpc_close_transport_socket(&pair.client);
  require(pair.client.connfd == LUPINE_INVALID_SOCKET,
          "failed transport socket was not claimed");

  char buffer[4096];
  ssize_t received = 0;
  do {
    received = recv(pair.server.connfd, buffer, sizeof(buffer), 0);
  } while (received > 0);
  require(received == 0 ||
              (received < 0 && lupine_test_socket_error_is_reset()),
          "failed transport socket did not notify peer");

  // Cleanup can race the dispatch thread and the library destructor.
  rpc_close_transport_socket(&pair.client);
  require(pair.client.connfd == LUPINE_INVALID_SOCKET,
          "transport socket close was not idempotent");
}

void test_abort_failed_transport_with_queued_data() {
  lupine_socket_t listener = socket(AF_INET, SOCK_STREAM, 0);
  require(listener != LUPINE_INVALID_SOCKET,
          "queued close listener socket failed");

  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = 0;
  require(bind(listener, reinterpret_cast<sockaddr *>(&address),
               sizeof(address)) == 0,
          "queued close bind failed");
  socklen_t address_size = sizeof(address);
  require(getsockname(listener, reinterpret_cast<sockaddr *>(&address),
                      &address_size) == 0,
          "queued close getsockname failed");
  require(listen(listener, 1) == 0, "queued close listen failed");

  conn_t connection = {};
  connection.connfd = socket(AF_INET, SOCK_STREAM, 0);
  require(connection.connfd != LUPINE_INVALID_SOCKET,
          "queued close client socket failed");
  require(lupine_socket_apply_transport_options(connection.connfd) == 0,
          "queued close transport setup failed");
#ifdef TCP_USER_TIMEOUT
  int user_timeout = 0;
  socklen_t user_timeout_size = sizeof(user_timeout);
  require(getsockopt(connection.connfd, IPPROTO_TCP, TCP_USER_TIMEOUT,
                     &user_timeout, &user_timeout_size) == 0 &&
              user_timeout == 105000,
          "unacknowledged transport data has no dead-peer timeout");
#endif
  const int buffer_size = 4096;
  require(lupine_test_setsockopt_int(connection.connfd, SOL_SOCKET, SO_SNDBUF,
                                     buffer_size) == 0,
          "queued close send buffer setup failed");
  require(connect(connection.connfd, reinterpret_cast<sockaddr *>(&address),
                  sizeof(address)) == 0,
          "queued close connect failed");
  lupine_socket_t peer = accept(listener, nullptr, nullptr);
  require(peer != LUPINE_INVALID_SOCKET, "queued close accept failed");
  require(
      lupine_test_setsockopt_int(peer, SOL_SOCKET, SO_RCVBUF, buffer_size) == 0,
      "queued close receive buffer setup failed");

  require(lupine_test_set_nonblocking(connection.connfd),
          "queued close nonblocking setup failed");
  std::array<char, 64 * 1024> payload = {};
  size_t queued = 0;
  for (;;) {
    ssize_t sent = send(connection.connfd, payload.data(), payload.size(),
                        LUPINE_TEST_MSG_NOSIGNAL);
    if (sent > 0) {
      queued += static_cast<size_t>(sent);
      continue;
    }
    require(sent < 0 && lupine_test_socket_error_is_would_block(),
            "queued close fill failed");
    break;
  }
  require(queued != 0, "queued close did not queue data");

  connection.closed = 1;
  rpc_close_transport_socket(&connection);

  // XNU can silently drop the reset, so the peer probes as keepalive would.
  using namespace std::chrono_literals;
  const auto deadline = std::chrono::steady_clock::now() + 20s;
  bool probed = false;
  ssize_t received = 0;
  for (;;) {
    if (!lupine_test_wait_readable(peer, 100)) {
      require(std::chrono::steady_clock::now() < deadline,
              "queued transport close never reset the peer");
      if (!probed) {
        const char probe = 0;
        received = send(peer, &probe, 1, LUPINE_TEST_MSG_NOSIGNAL);
        if (received < 0) {
          break;
        }
        probed = true;
      }
      continue;
    }
    received = recv(peer, payload.data(), payload.size(), 0);
    if (received <= 0) {
      break;
    }
  }
  require(received < 0 && lupine_test_socket_error_is_reset(),
          "queued transport close was not abortive");

  lupine_socket_close(peer);
  lupine_socket_close(listener);
}

void test_independent_stream_lanes() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  int32_t client_first = rpc_http2_lane_stream(&pair.client, 101);
  int32_t client_second = rpc_http2_lane_stream(&pair.client, 202);
  require(client_first > 0 && client_second > 0 &&
              client_first != client_second,
          "client lanes did not get distinct HTTP/2 streams");
  int32_t server_first = rpc_http2_accept_stream(&pair.server);
  int32_t server_second = rpc_http2_accept_stream(&pair.server);
  require(server_first == client_first && server_second == client_second,
          "server accepted the wrong HTTP/2 lane streams");

  const std::string blocked_request = "leave this lane unread";
  const std::string independent_request = "second lane still progresses";
  require(write_stream_bytes(&pair.client, client_first, blocked_request.data(),
                             blocked_request.size()) == 0,
          "first lane request write failed");
  require(write_stream_bytes(&pair.client, client_second,
                             independent_request.data(),
                             independent_request.size()) == 0,
          "second lane request write failed");
  std::string received_request(independent_request.size(), '\0');
  require(rpc_http2_read_stream(&pair.server, server_second,
                                received_request.data(),
                                received_request.size()) == 0,
          "second lane request was blocked by the first lane");
  require(received_request == independent_request,
          "second lane request payload mismatch");

  const std::string blocked_response = "leave this response unread";
  const std::string independent_response = "second response still progresses";
  require(write_stream_bytes(&pair.server, server_first,
                             blocked_response.data(),
                             blocked_response.size()) == 0,
          "first lane response write failed");
  require(write_stream_bytes(&pair.server, server_second,
                             independent_response.data(),
                             independent_response.size()) == 0,
          "second lane response write failed");
  std::string received_response(independent_response.size(), '\0');
  require(rpc_http2_read_stream(&pair.client, client_second,
                                received_response.data(),
                                received_response.size()) == 0,
          "second lane response was blocked by the first lane");
  require(received_response == independent_response,
          "second lane response payload mismatch");
}

#ifdef __GLIBC__
size_t heap_in_use() {
  struct mallinfo2 info = mallinfo2();
  return info.uordblks + info.hblkhd;
}

// Every exited client thread leaves a closed lane on both peers; a lane that
// once carried a large message must not keep its buffers after it closes.
void test_closed_lanes_release_buffers() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  std::vector<unsigned char> payload(4 * 1024 * 1024);
  fill_lcg(payload, 29);
  std::vector<unsigned char> received(payload.size());
  size_t baseline = 0;
  for (uint64_t lane_id = 1; lane_id <= 50; ++lane_id) {
    int32_t client_lane = rpc_http2_lane_stream(&pair.client, lane_id);
    require(client_lane > 0 &&
                rpc_http2_accept_stream(&pair.server) == client_lane,
            "released lane setup failed");
    require(write_stream_bytes(&pair.client, client_lane, payload.data(),
                               payload.size()) == 0 &&
                rpc_http2_read_stream(&pair.server, client_lane,
                                      received.data(), received.size()) >= 0,
            "released lane request failed");
    require(write_stream_bytes(&pair.server, client_lane, payload.data(),
                               payload.size()) == 0 &&
                rpc_http2_read_stream(&pair.client, client_lane,
                                      received.data(), received.size()) >= 0,
            "released lane response failed");
    unsigned char byte = 0;
    require(rpc_write_lane_termination(&pair.client, lane_id) == 0 &&
                rpc_http2_read_stream(&pair.server, client_lane, &byte, 1) ==
                    LUPINE_RPC_HTTP2_STREAM_END &&
                rpc_http2_end_stream(&pair.server, client_lane) == 0 &&
                rpc_http2_read_stream(&pair.client, client_lane, &byte, 1) ==
                    LUPINE_RPC_HTTP2_STREAM_END,
            "released lane close failed");
    if (lane_id == 1) {
      baseline = heap_in_use();
    }
  }
  size_t retained = heap_in_use() - std::min(baseline, heap_in_use());
  require(retained < 32 * 1024 * 1024, "closed lanes retained their buffers");
}

// A peer that credits its 64 KiB default window as data arrives never lets the
// sender's compressed backlog drain to empty mid-transfer.
void test_flow_controlled_backlog_stays_bounded() {
  h2_pair pair;
  init_pair_sockets(&pair);
  raw_h2_peer server(pair.server.connfd, true);
  require(rpc_http2_client_init(&pair.client) == 0, "client init");
  server.receive_headers(1);
  int32_t lane = rpc_http2_lane_stream(&pair.client, 1);
  require(lane > 0, "lane open");
  server.receive_headers(2);

  std::vector<unsigned char> payload(128 * 1024 * 1024);
  fill_lcg(payload, 31);
  std::thread peer([&] {
    std::array<unsigned char, 65536> data;
    for (;;) {
      ssize_t size = server.receive(data.data(), data.size());
      if (size <= 0 ||
          nghttp2_session_mem_recv(server.session, data.data(), size) != size ||
          nghttp2_session_send(server.session) != 0) {
        return;
      }
    }
  });
  size_t baseline = heap_in_use();
  require(write_stream_bytes(&pair.client, lane, payload.data(),
                             payload.size()) == 0,
          "flow-controlled lane write failed");
  size_t in_use = heap_in_use();
  size_t retained = in_use - std::min(baseline, in_use);
  shutdown(pair.server.connfd, LUPINE_TEST_SHUT_RDWR);
  peer.join();
  require(retained < 64 * 1024 * 1024,
          "flow-controlled backlog kept every compressed byte");
}
#endif

void test_socket_reader_hands_off_between_streams() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  int32_t client_lane = rpc_http2_lane_stream(&pair.client, 404);
  int32_t server_lane = rpc_http2_accept_stream(&pair.server);
  require(client_lane > 0 && server_lane == client_lane,
          "reader handoff lane setup failed");

  char dispatch_value = '\0';
  char lane_value = '\0';
  std::thread dispatch_reader([&] {
    require(read_dispatch(&pair.client, &dispatch_value, 1) == 0,
            "dispatch stream handoff read failed");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  std::thread lane_reader([&] {
    require(rpc_http2_read_stream(&pair.client, client_lane, &lane_value, 1) ==
                0,
            "lane handoff read failed");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  require(write_stream_bytes(&pair.server, server_lane, "l", 1) == 0,
          "lane handoff write failed");
  // The dispatch byte is written only after the lane read completes, so a
  // reader that kept recv from the waiting lane hangs here.
  lane_reader.join();
  write_all(&pair.server, {"d"});
  dispatch_reader.join();
  require(lane_value == 'l' && dispatch_value == 'd',
          "reader handoff payload mismatch");
}

void exchange_settings(h2_pair *pair) {
  std::string request = "x";
  std::string response = "y";
  std::string received_request;
  std::thread reader(
      [&] { received_request = read_string(&pair->server, request.size()); });
  write_all(&pair->client, {request});
  reader.join();
  require(received_request == request, "settings exchange request mismatch");

  write_all(&pair->server, {response});
  require(read_string(&pair->client, response.size()) == response,
          "settings exchange response mismatch");
}

void test_large_payload() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  std::string payload(2 * 1024 * 1024, '\0');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>('a' + (i % 26));
  }

  size_t midpoint = payload.size() / 2;
  std::string received;
  std::thread reader(
      [&] { received = read_string(&pair.server, payload.size()); });
  write_all(&pair.client,
            {payload.substr(0, midpoint), payload.substr(midpoint)});
  reader.join();
  require(received == payload, "large payload mismatch");
  require(rpc_http2_end_stream(&pair.client,
                               rpc_http2_dispatch_stream(&pair.client)) == 0,
          "large payload stream end failed");
  char extra;
  require(read_dispatch(&pair.server, &extra, 1) == LUPINE_RPC_HTTP2_STREAM_END,
          "reader did not observe the end of the payload stream");
}

void test_payload_larger_than_flow_control_window() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  // Flow control counts compressed bytes. Cross the current server window
  // with incompressible data; a multi-GiB zero mapping compresses below the
  // window while still allowing gigabytes of decoded staging in the receiver.
  constexpr size_t payload_size =
      LUPINE_FF_STAGING_WINDOW_BYTES + 64 * 1024 + 1;
  std::vector<unsigned char> payload(payload_size);
  fill_lcg(payload, 53);

  std::atomic<bool> read_failed{false};
  size_t received = 0;
  std::thread server_reader([&] {
    std::array<unsigned char, 64 * 1024> buffer = {};
    while (received < payload_size) {
      size_t chunk = std::min(buffer.size(), payload_size - received);
      if (read_dispatch(&pair.server, buffer.data(), chunk) != 0) {
        read_failed = true;
        break;
      }
      if (memcmp(buffer.data(), payload.data() + received, chunk) != 0) {
        read_failed = true;
        break;
      }
      received += chunk;
    }
  });

  // Production connections always have an RPC dispatch thread reading control
  // frames. It does not receive application bytes here, but processing the
  // peer's WINDOW_UPDATE frames is what lets a large write make progress.
  std::thread client_control_reader([&] {
    unsigned char unused = 0;
    (void)read_dispatch(&pair.client, &unused, sizeof(unused));
  });

  int write_result = write_bytes(&pair.client, payload.data(), payload.size());
  if (write_result != 0) {
    rpc_shutdown_transport_socket(&pair.client);
    rpc_shutdown_transport_socket(&pair.server);
  }
  server_reader.join();
  rpc_shutdown_transport_socket(&pair.client);
  client_control_reader.join();

  require(write_result == 0, "flow-controlled write failed before completion");
  require(!read_failed, "flow-controlled read failed");
  require(received == payload_size, "flow-controlled payload was truncated");
}

void test_reset_wakes_flow_controlled_writer() {
  h2_pair pair;
  init_raw_server_peer(&pair);

  // Shrink the peer's stream window so the writer pauses once 8 MiB of output
  // sit behind it, rather than requiring a multi-gigabyte test payload.
  std::array<unsigned char, 15> settings = {};
  settings[2] = 6;
  settings[3] = NGHTTP2_SETTINGS;
  settings[10] = NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE;
  settings[13] = settings[14] = 0xff;
  require(raw_write_all(pair.server.connfd, settings.data(), settings.size()),
          "failed to send reduced-window SETTINGS");
  bool received_ack = false;
  while (!received_ack) {
    std::array<unsigned char, 9> header = {};
    require(raw_read_frame(pair.server.connfd, &header),
            "failed to read SETTINGS acknowledgement");
    received_ack =
        header[3] == NGHTTP2_SETTINGS && (header[4] & NGHTTP2_FLAG_ACK) != 0;
  }

  std::atomic<bool> reset_failed{false};
  std::thread server_reset([&] {
    std::array<unsigned char, 64 * 1024> buffer = {};
    size_t received = 0;
    bool reset_sent = false;
    for (;;) {
      ssize_t chunk =
          lupine_socket_recv(pair.server.connfd, buffer.data(), buffer.size());
      if (chunk < 0 && lupine_socket_error_is_intr()) {
        continue;
      }
      if (chunk <= 0) {
        break;
      }
      received += static_cast<size_t>(chunk);
      if (!reset_sent && received >= 32 * 1024) {
        std::array<unsigned char, 13> reset = {};
        reset[2] = 4;
        reset[3] = NGHTTP2_RST_STREAM;
        reset[8] = 1;
        reset[12] = NGHTTP2_CANCEL;
        reset_sent =
            raw_write_all(pair.server.connfd, reset.data(), reset.size());
        if (!reset_sent) {
          reset_failed = true;
          break;
        }
      }
    }
    if (!reset_sent) {
      reset_failed = true;
    }
  });

  std::string payload(12 * 1024 * 1024, '\0');
  fill_lcg(payload, 29);
  int write_result = write_bytes(&pair.client, payload.data(), payload.size());
  shutdown(pair.client.connfd, LUPINE_TEST_SHUT_RDWR);
  shutdown(pair.server.connfd, LUPINE_TEST_SHUT_RDWR);
  server_reset.join();

  require(write_result < 0,
          "reset flow-controlled write unexpectedly succeeded");
  require(!reset_failed, "failed to deliver RST_STREAM");
}

// The transport encodes the complete HTTP/2 body, including small RPC fields
// and large transfer data spread across several caller-owned cursors.
void check_lane_round_trip(bool hairpin) {
  h2_pair pair;
  init_pair(&pair, hairpin);
  require(rpc_http2_client_await_ready(&pair.client) == 0,
          "zstd handshake failed");
  int32_t stream = rpc_http2_lane_stream(&pair.client, 919);
  require(stream > 0 && rpc_http2_accept_stream(&pair.server) == stream,
          "zstd lane missing");
  std::vector<unsigned char> payload(3 * 256 * 1024 + 17);
  fill_lcg(payload, 913);
  std::fill_n(payload.begin(), 256 * 1024, 0);
  std::vector<unsigned char> received(payload.size());
  // A stream closed by both ends drops unread data, so the response is read
  // before the server ends it.
  std::promise<void> response_read;
  std::future<void> response_read_done = response_read.get_future();
  std::thread server([&] {
    require(rpc_http2_read_stream(&pair.server, stream, received.data(),
                                  received.size()) == 0,
            "zstd request decode failed");
    require(received == payload, "zstd request mismatch");
    unsigned char byte;
    require(rpc_http2_read_stream(&pair.server, stream, &byte, 1) ==
                LUPINE_RPC_HTTP2_STREAM_END,
            "zstd request terminator missing");
    require(write_stream_bytes(&pair.server, stream, received.data(),
                               received.size()) == 0,
            "zstd response write failed");
    response_read_done.wait();
    require(rpc_http2_end_stream(&pair.server, stream) == 0,
            "zstd response end failed");
  });
  require(write_stream_bytes(&pair.client, stream, payload.data(),
                             payload.size()) == 0,
          "zstd request write failed");
  require(rpc_http2_end_stream(&pair.client, stream) == 0,
          "zstd request end failed");
  std::vector<unsigned char> response(payload.size());
  require(rpc_http2_read_stream(&pair.client, stream, response.data(),
                                response.size()) == 0,
          "zstd response decode failed");
  response_read.set_value();
  server.join();
  require(response == payload, "zstd response mismatch");
  unsigned char byte;
  require(rpc_http2_read_stream(&pair.client, stream, &byte, 1) ==
              LUPINE_RPC_HTTP2_STREAM_END,
          "zstd response terminator missing");
}

void test_zstd_lane_round_trip() { check_lane_round_trip(false); }

void test_identity_lane_round_trip() { check_lane_round_trip(true); }

// Ending an identity stream after its buffered bytes have already flushed (or
// with no payload at all) still has to emit an empty END_STREAM DATA frame.
void test_identity_end_stream_after_flush() {
  h2_pair pair;
  init_pair(&pair, true);
  require(rpc_http2_client_await_ready(&pair.client) == 0,
          "identity handshake failed");

  int32_t flushed = rpc_http2_lane_stream(&pair.client, 920);
  require(flushed > 0 && rpc_http2_accept_stream(&pair.server) == flushed,
          "flushed identity lane missing");
  const unsigned char message[] = "already-flushed";
  unsigned char received[sizeof(message)] = {};
  require(write_stream_bytes(&pair.client, flushed, message, sizeof(message)) ==
              0,
          "identity write failed");
  require(rpc_http2_read_stream(&pair.server, flushed, received,
                                sizeof(received)) == 0,
          "identity read before end_stream failed");
  require(std::memcmp(received, message, sizeof(message)) == 0,
          "identity payload mismatch");
  require(rpc_http2_end_stream(&pair.client, flushed) == 0,
          "identity end_stream after flush failed");
  unsigned char extra = 0;
  require(rpc_http2_read_stream(&pair.server, flushed, &extra, 1) ==
              LUPINE_RPC_HTTP2_STREAM_END,
          "identity END_STREAM after flush missing");

  int32_t empty = rpc_http2_lane_stream(&pair.client, 921);
  require(empty > 0 && rpc_http2_accept_stream(&pair.server) == empty,
          "empty identity lane missing");
  require(rpc_http2_end_stream(&pair.client, empty) == 0,
          "empty identity end_stream failed");
  require(rpc_http2_read_stream(&pair.server, empty, &extra, 1) ==
              LUPINE_RPC_HTTP2_STREAM_END,
          "empty identity END_STREAM missing");
}

void check_content_encoding_round_trip(bool hairpin) {
  h2_pair pair;
  init_pair(&pair, hairpin);
  exchange_settings(&pair);

  std::string prefix = "head";
  std::string suffix = "tail";
  std::vector<char> payload(2 * LUPINE_RPC_TRANSFER_CHUNK_BYTES + 123457);
  for (size_t i = 0; i < payload.size() / 2; ++i) {
    payload[i] = static_cast<char>(i % 7);
  }
  fill_lcg(payload, 42, payload.size() / 2);

  std::string received_prefix;
  std::string received_suffix;
  std::vector<char> received(payload.size());
  std::thread reader([&] {
    received_prefix = read_string(&pair.server, prefix.size());
    size_t first = LUPINE_RPC_TRANSFER_CHUNK_BYTES;
    require(read_dispatch(&pair.server, received.data(), first) == 0,
            "Zstd read part 1 failed");
    require(read_dispatch(&pair.server, received.data() + first,
                          received.size() - first) == 0,
            "Zstd read part 2 failed");
    received_suffix = read_string(&pair.server, suffix.size());
  });

  std::vector<rpc_write_cursor> cursors = {
      rpc_write_cursor(prefix.data(), prefix.size()),
      rpc_write_cursor(payload.data(), payload.size()),
      rpc_write_cursor(suffix.data(), suffix.size())};
  require(write_dispatch(&pair.client, cursors) == 0, "Zstd write failed");
  reader.join();
  require(received_prefix == prefix, "Zstd prefix mismatch");
  require(received == payload, "Zstd payload mismatch");
  require(received_suffix == suffix, "Zstd suffix mismatch");
}

void test_zstd_content_encoding_round_trip() {
  check_content_encoding_round_trip(false);
}

// Short identity writes wait for the write thread's flush.
void test_identity_content_encoding_round_trip() {
  check_content_encoding_round_trip(true);
}

struct refill_chunks {
  std::vector<std::string> chunks;
  size_t index = 0;
  size_t calls = 0;
};

int refill_next_chunk(void *opaque, rpc_write_cursor *cursor) {
  auto *source = static_cast<refill_chunks *>(opaque);
  ++source->calls;
  if (source->index == source->chunks.size()) {
    return 0;
  }
  const std::string &chunk = source->chunks[source->index++];
  cursor->data = reinterpret_cast<const unsigned char *>(chunk.data());
  cursor->size = chunk.size();
  return 1;
}

void test_refillable_cursor_round_trip() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  refill_chunks source;
  source.chunks = {
      "first", std::string(LUPINE_RPC_TRANSFER_CHUNK_BYTES + 17, 'x'), "last"};
  std::string expected = "prefix";
  for (const auto &chunk : source.chunks) {
    expected += chunk;
  }
  expected += "suffix";

  std::string received;
  std::thread reader(
      [&] { received = read_string(&pair.server, expected.size()); });
  std::string prefix = "prefix";
  std::string suffix = "suffix";
  std::vector<rpc_write_cursor> cursors = {
      rpc_write_cursor(prefix.data(), prefix.size()),
      rpc_write_cursor(refill_next_chunk, &source),
      rpc_write_cursor(suffix.data(), suffix.size())};
  require(write_dispatch(&pair.client, cursors) == 0,
          "refillable cursor write failed");
  reader.join();

  require(received == expected, "refillable cursor payload mismatch");
  require(source.calls == source.chunks.size() + 1,
          "refillable cursor did not reach EOF exactly once");
}

void test_refillable_cursor_across_flow_control_window() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  refill_chunks source;
  constexpr size_t chunk_size = LUPINE_FF_STAGING_WINDOW_BYTES / 2;
  source.chunks.resize(3, std::string(chunk_size, '\0'));
  uint32_t seed = 91;
  for (auto &chunk : source.chunks) {
    for (char &byte : chunk) {
      seed = seed * 1664525u + 1013904223u;
      byte = static_cast<char>(seed >> 24);
    }
  }

  std::string received;
  std::thread reader([&] {
    received = read_string(&pair.server, chunk_size * source.chunks.size());
  });
  rpc_write_cursor cursor(refill_next_chunk, &source);
  std::vector<rpc_write_cursor> cursors = {cursor};
  require(write_dispatch(&pair.client, cursors) == 0,
          "flow-controlled refillable cursor write failed");
  reader.join();

  for (size_t index = 0; index < source.chunks.size(); ++index) {
    require(received.compare(index * chunk_size, chunk_size,
                             source.chunks[index]) == 0,
            "flow-controlled refillable cursor payload mismatch");
  }
  require(source.calls == source.chunks.size() + 1,
          "flow-controlled refillable cursor did not reach EOF exactly once");
}

#ifndef __SANITIZE_THREAD__
struct repeated_chunk {
  std::vector<unsigned char> chunk;
  size_t remaining = 0;
};

int refill_repeated_chunk(void *opaque, rpc_write_cursor *cursor) {
  auto *source = static_cast<repeated_chunk *>(opaque);
  if (source->remaining == 0) {
    return 0;
  }
  --source->remaining;
  cursor->data = source->chunk.data();
  cursor->size = source->chunk.size();
  return 1;
}

// One span of 2 GiB or more is how a deferred pinned DtoH reaches the client.
void test_read_larger_than_int_max() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  repeated_chunk source;
  source.chunk.resize(1024 * 1024);
  for (size_t i = 0; i < source.chunk.size(); ++i) {
    source.chunk[i] = static_cast<unsigned char>(i % 251);
  }
  source.remaining = 2112;
  const size_t total = source.chunk.size() * source.remaining;
  std::vector<unsigned char> received(total);

  int read_result = 0;
  std::thread reader([&] {
    read_result = rpc_http2_read_stream(&pair.server,
                                        rpc_http2_dispatch_stream(&pair.server),
                                        received.data(), received.size());
  });
  rpc_write_cursor cursor(refill_repeated_chunk, &source);
  require(rpc_http2_write_stream(&pair.client,
                                 rpc_http2_dispatch_stream(&pair.client),
                                 &cursor, 1) == 0,
          ">INT_MAX write failed");
  reader.join();
  require(read_result == 0, ">INT_MAX read reported failure");
  for (size_t offset = 0; offset < total; offset += source.chunk.size()) {
    require(memcmp(received.data() + offset, source.chunk.data(),
                   source.chunk.size()) == 0,
            ">INT_MAX payload mismatch");
  }
}
#endif

void test_rpc_write_queue_grows() {
  conn_t zero_length = {};
  require(rpc_write(&zero_length, nullptr, 0) == 0,
          "zero-length rpc_write failed");
  require(zero_length.write_queue.empty(),
          "zero-length write consumed a queue entry");

  h2_pair pair;
  init_pair(&pair);

  constexpr int kCount = 300;
  constexpr int kOp = 77;
  std::vector<int> values(kCount);
  for (int i = 0; i < kCount; ++i) {
    values[i] = i;
  }

  std::vector<int> received(kCount, -1);
  std::thread reader([&] {
    bind_accepted_stream(&pair.server, "large queue stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == kOp,
            "large queue dispatch failed");
    for (int i = 0; i < kCount; ++i) {
      require(rpc_read(&pair.server, &received[i], sizeof(received[i])) == 0,
              "large queue payload read failed");
    }
    require(rpc_read_end(&pair.server) > 0, "large queue read_end failed");
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, kOp) == 0,
          "large queue request start failed");
  for (int i = 0; i < kCount; ++i) {
    require(rpc_write(&pair.client, &values[i], sizeof(values[i])) == 0,
            "large queue rpc_write failed");
  }
  require(pair.client.write_queue.size() == kCount + 2,
          "large queue count mismatch");
  require(rpc_write_end(&pair.client) > 0, "large queue write_end failed");
  reader.join();
  require(received == values, "large queue payload mismatch");
}

void test_rpc_write_buffer_uses_fixed_allocation() {
  h2_pair pair;
  init_pair(&pair);
  require(rpc_write_start_response(&pair.client, 21) == 0,
          "buffered response start failed");
  uint8_t first = 17;
  uint64_t second = 19;
  uint32_t third = 23;
  require(rpc_write_buffer(&pair.client, sizeof(first), alignof(uint8_t)) ==
              nullptr,
          "rpc_write_buffer accepted data without a reservation");
  require(rpc_copy_alloc(&pair.client, 20) == 0,
          "fixed copy allocation failed");
  require(rpc_copy_alloc(&pair.client, sizeof(first)) < 0,
          "rpc_copy_alloc replaced an active reservation");
  auto *first_buffer = static_cast<uint8_t *>(
      rpc_write_buffer(&pair.client, sizeof(first), alignof(uint8_t)));
  require(first_buffer != nullptr, "fixed first buffer failed");
  *first_buffer = first;
  auto *second_buffer = static_cast<uint64_t *>(
      rpc_write_buffer(&pair.client, sizeof(second), alignof(uint64_t)));
  require(second_buffer != nullptr, "fixed second buffer failed");
  *second_buffer = second;
  auto *direct = static_cast<uint32_t *>(
      rpc_write_buffer(&pair.client, sizeof(third), alignof(uint32_t)));
  require(direct != nullptr, "direct write buffer allocation failed");
  *direct = third;
  require(rpc_write_buffer(&pair.client, 1, alignof(uint8_t)) == nullptr,
          "rpc_write_buffer exceeded its fixed allocation");
  require(pair.client.write_queue.size() == 5,
          "fixed copy queue count mismatch");
  require(pair.client.write_copy_offset == 20, "fixed copy cursor mismatch");
  require(pair.client.write_queue[2].data == pair.client.write_copy_buffer &&
              pair.client.write_queue[3].data ==
                  pair.client.write_copy_buffer + 8 &&
              pair.client.write_queue[4].data ==
                  pair.client.write_copy_buffer + 16,
          "fixed copy queued the wrong spans");
  require(*pair.client.write_queue[2].data == first &&
              *reinterpret_cast<const uint64_t *>(
                  pair.client.write_queue[3].data) == second &&
              *reinterpret_cast<const uint32_t *>(
                  pair.client.write_queue[4].data) == third,
          "fixed copy changed buffered values");
  require(rpc_write_end(&pair.client) == 21, "fixed response write end failed");
  require(pair.client.write_copy_buffer == nullptr,
          "rpc_write_end retained the copy buffer");

  require(rpc_copy_alloc(&pair.client, 32) == 0,
          "stale copy allocation failed");
  require(rpc_write_start_response(&pair.client, 22) == 0,
          "response start after abort failed");
  require(pair.client.write_copy_buffer == nullptr,
          "response reset retained a stale copy buffer");
  require(rpc_copy_alloc(&pair.client, sizeof(second)) == 0,
          "copy allocation after reset failed");
  require(rpc_write_end(&pair.client) == 22, "reset response write end failed");
}

void test_rpc_write_buffer_cleans_up_on_transport_failure_and_destroy() {
  {
    h2_pair pair;
    init_pair(&pair);
    require(rpc_write_start_response(&pair.client, 25) == 0,
            "failed transport response start failed");
    int value = 23;
    require(rpc_copy_alloc(&pair.client, sizeof(value)) == 0,
            "failed transport copy allocation failed");
    auto *buffer = static_cast<int *>(
        rpc_write_buffer(&pair.client, sizeof(value), alignof(int)));
    require(buffer != nullptr, "failed transport buffer allocation failed");
    *buffer = value;
    rpc_close_transport_socket(&pair.client);
    require(rpc_write_end(&pair.client) < 0,
            "failed transport unexpectedly sent copied data");
    require(pair.client.write_copy_buffer == nullptr,
            "transport failure retained the copy buffer");
  }

  conn_t conn = {};
  rpc_conn_init(&conn, LUPINE_INVALID_SOCKET, 0);
  require(rpc_copy_alloc(&conn, 64) == 0, "destroy copy allocation failed");
  rpc_conn_destroy(&conn);
  require(conn.write_copy_buffer == nullptr && conn.write_copy_capacity == 0 &&
              conn.write_copy_offset == 0,
          "rpc_conn_destroy retained the copy buffer");
}

void test_rpc_small_payload_round_trip() {
  h2_pair pair;
  init_pair(&pair);

  std::string prefix = "before";
  std::string suffix = "after";
  constexpr int kOp = 79;
  std::vector<char> payload(1024);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>(i % 13);
  }

  std::string received_prefix(prefix.size(), '\0');
  std::string received_suffix(suffix.size(), '\0');
  std::vector<char> received(payload.size());
  std::thread reader([&] {
    bind_accepted_stream(&pair.server, "payload stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == kOp, "payload dispatch failed");
    require(rpc_read(&pair.server, received_prefix.data(),
                     received_prefix.size()) == 0,
            "payload prefix read failed");
    require(rpc_read(&pair.server, received.data(), received.size()) == 0,
            "payload read failed");
    require(rpc_read(&pair.server, received_suffix.data(),
                     received_suffix.size()) == 0,
            "payload suffix read failed");
    require(rpc_read_end(&pair.server) > 0, "payload read_end failed");
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, kOp) == 0,
          "payload request start failed");
  require(rpc_write(&pair.client, prefix.data(), prefix.size()) == 0,
          "payload prefix write failed");
  require(rpc_write(&pair.client, payload.data(), payload.size()) == 0,
          "payload write failed");
  const rpc_write_cursor &payload_cursor = pair.client.write_queue.back();
  require(payload_cursor.data ==
                  reinterpret_cast<const unsigned char *>(payload.data()) &&
              payload_cursor.size == payload.size(),
          "small payload cursor did not reference its bytes");
  require(rpc_write(&pair.client, suffix.data(), suffix.size()) == 0,
          "payload suffix write failed");
  require(rpc_write_end(&pair.client) > 0, "payload write_end failed");
  reader.join();

  require(received_prefix == prefix, "payload prefix mismatch");
  require(received == payload, "payload mismatch");
  require(received_suffix == suffix, "payload suffix mismatch");
}

void test_rpc_repeated_responses_on_lane() {
  h2_pair pair;
  init_pair(&pair);

  constexpr int kOp = 81;
  constexpr int kChunkCount = 2;
  std::vector<char> payload(LUPINE_RPC_TRANSFER_CHUNK_BYTES, '\0');
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<char>(i % 17);
  }

  std::thread server([&] {
    bind_accepted_stream(&pair.server, "repeated response stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == kOp,
            "repeated response dispatch failed");
    int request_id = rpc_read_end(&pair.server);
    require(request_id > 0, "repeated response request end failed");

    for (int chunk = 0; chunk < kChunkCount; ++chunk) {
      require(rpc_write_start_response(&pair.server, request_id) == 0,
              "repeated response start failed");
      require(rpc_write(&pair.server, &chunk, sizeof(chunk)) == 0,
              "repeated response index write failed");
      require(rpc_write(&pair.server, payload.data(), payload.size()) == 0,
              "repeated response payload write failed");
      require(rpc_write_end(&pair.server) == request_id,
              "repeated response write end failed");
    }
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, kOp) == 0,
          "repeated response request start failed");
  int request_id = rpc_write_end(&pair.client);
  require(request_id > 0, "repeated response request write failed");
  require(lupine_handoff_pause_requests(&pair.client) == 0,
          "checkpoint waited for replies held by the surviving client");
  auto next_call = std::async(std::launch::async, [&] {
    int result = rpc_write_start_request(&pair.client, kOp);
    return result == 0 ? rpc_write_end(&pair.client) : -1;
  });
  require(next_call.wait_for(std::chrono::milliseconds(20)) ==
              std::future_status::timeout,
          "new client request entered while checkpointing");
  for (int expected = 0; expected < kChunkCount; ++expected) {
    require(rpc_read_start(&pair.client, request_id) == 0,
            "repeated response read start failed");
    int chunk = -1;
    std::vector<char> received(payload.size());
    require(rpc_read(&pair.client, &chunk, sizeof(chunk)) == 0,
            "repeated response index read failed");
    require(rpc_read(&pair.client, received.data(), received.size()) == 0,
            "repeated response payload read failed");
    require(rpc_read_end(&pair.client) == request_id,
            "repeated response read end failed");
    require(chunk == expected, "repeated response index mismatch");
    require(received == payload, "repeated response payload mismatch");
  }
  lupine_handoff_resume_requests(&pair.client);
  require(next_call.get() > 0,
          "client request did not resume after checkpointing");
  server.join();
}

void test_rpc_request_nested_in_response_builder() {
  h2_pair pair;
  init_pair(&pair);

  constexpr int kOuterOp = 83;
  constexpr int kNestedOp = 85;
  constexpr int kBefore = 101;
  constexpr int kNestedValue = 202;
  constexpr int kNestedResponse = 203;
  constexpr int kAfter = 303;

  std::thread client_dispatch([&] {
    require(rpc_dispatch(&pair.client, 1) == kNestedOp,
            "nested request dispatch failed");
    int nested_value = 0;
    require(rpc_read(&pair.client, &nested_value, sizeof(nested_value)) == 0,
            "nested request payload read failed");
    require(nested_value == kNestedValue, "nested request payload mismatch");
    int nested_id = rpc_read_end(&pair.client);
    require(nested_id > 0, "nested request read end failed");
    require(rpc_write_start_response(&pair.client, nested_id) == 0,
            "nested response start failed");
    require(
        rpc_write(&pair.client, &kNestedResponse, sizeof(kNestedResponse)) == 0,
        "nested response payload write failed");
    require(rpc_write_end(&pair.client) == nested_id,
            "nested response write end failed");
  });

  std::thread server([&] {
    bind_accepted_stream(&pair.server, "outer response stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == kOuterOp,
            "outer request dispatch failed");
    int outer_id = rpc_read_end(&pair.server);
    require(outer_id > 0, "outer request read end failed");

    require(rpc_write_start_response(&pair.server, outer_id) == 0,
            "outer response start failed");
    require(rpc_copy_alloc(&pair.server, 2 * sizeof(int)) == 0,
            "outer response copy allocation failed");
    auto *before = static_cast<int *>(
        rpc_write_buffer(&pair.server, sizeof(int), alignof(int)));
    require(before != nullptr, "outer response first buffer failed");
    *before = kBefore;

    require(rpc_write_start_request(&pair.server, kNestedOp) == 0,
            "request nested in response start failed");
    require(rpc_copy_alloc(&pair.server, sizeof(int)) == 0,
            "nested request copy allocation failed");
    auto *nested_value = static_cast<int *>(
        rpc_write_buffer(&pair.server, sizeof(int), alignof(int)));
    require(nested_value != nullptr, "nested request buffer failed");
    *nested_value = kNestedValue;
    require(rpc_wait_for_response(&pair.server) == 0,
            "nested request response wait failed");
    int nested_response = 0;
    require(rpc_read(&pair.server, &nested_response, sizeof(nested_response)) ==
                0,
            "nested response payload read failed");
    require(nested_response == kNestedResponse,
            "nested response payload mismatch");
    require(rpc_read_end(&pair.server) > 0, "nested response read end failed");

    auto *after = static_cast<int *>(
        rpc_write_buffer(&pair.server, sizeof(int), alignof(int)));
    require(after != nullptr, "outer response second buffer failed");
    *after = kAfter;
    require(rpc_write_end(&pair.server) == outer_id,
            "outer response write end failed");
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, kOuterOp) == 0,
          "outer request start failed");
  int outer_id = rpc_write_end(&pair.client);
  require(outer_id > 0, "outer request write end failed");
  require(rpc_read_start(&pair.client, outer_id) == 0,
          "outer response read start failed");
  int before = 0;
  int after = 0;
  require(rpc_read(&pair.client, &before, sizeof(before)) == 0,
          "outer response first payload read failed");
  require(rpc_read(&pair.client, &after, sizeof(after)) == 0,
          "outer response second payload read failed");
  require(rpc_read_end(&pair.client) == outer_id,
          "outer response read end failed");
  require(before == kBefore && after == kAfter,
          "outer response payload mismatch");

  server.join();
  client_dispatch.join();
}

void test_rpc_response_completed_hook() {
  h2_pair pair;
  init_pair(&pair);
  constexpr int kOp = 97;
  constexpr int kResponse = 1234;

  std::thread server([&] {
    bind_accepted_stream(&pair.server, "response-hook stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == kOp,
            "response-hook dispatch failed");
    int request_id = rpc_read_end(&pair.server);
    require(request_id > 0, "response-hook request end failed");
    require(rpc_write_start_response(&pair.server, request_id) == 0,
            "response-hook response start failed");
    require(rpc_write(&pair.server, &kResponse, sizeof(kResponse)) == 0,
            "response-hook payload write failed");
    require(rpc_write_end(&pair.server) == request_id,
            "response-hook response end failed");
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, kOp) == 0,
          "response-hook request start failed");
  int request_id = rpc_write_end(&pair.client);
  require(request_id > 0, "response-hook request write failed");
  require(rpc_read_start(&pair.client, request_id) == 0,
          "response-hook response start failed");
  int response = 0;
  require(rpc_read(&pair.client, &response, sizeof(response)) == 0,
          "response-hook payload read failed");
  require(response == kResponse, "response-hook payload mismatch");

  expected_response_conn = &pair.client;
  response_payload_consumed = true;
  expect_response_completed_hook = true;
  require(rpc_read_end(&pair.client) == request_id,
          "response-hook response end failed");
  expect_response_completed_hook = false;
  require(response_completed_hook_calls == 1,
          "response-completed hook did not run exactly once");
  expected_response_conn = nullptr;
  response_payload_consumed = false;
  server.join();
}

// The message names what a hang here is waiting for.
void wait_async_flag(const std::atomic<bool> &flag, const char *) {
  while (!flag.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

void test_async_prefix_allows_overlap_and_joins_holes() {
  h2_pair pair;
  init_pair(&pair);
  std::atomic<bool> a_running{false}, b_done{false}, release_a{false};
  std::atomic<bool> waiting{false}, joined{false};
  std::thread a([&] {
    require(rpc_async_sequence_begin(&pair.server, 0) == 0, "A begin");
    a_running = true;
    wait_async_flag(release_a, "A was not released");
    rpc_async_sequence_end(&pair.server);
  });
  wait_async_flag(a_running, "A did not begin");
  std::thread b([&] {
    require(rpc_async_sequence_begin(&pair.server, 1) == 0, "B begin");
    rpc_async_sequence_end(&pair.server);
    b_done = true;
  });
  wait_async_flag(b_done, "overlapping B could not complete before A");
  std::thread consumer([&] {
    waiting = true;
    require(rpc_async_sequence_wait(&pair.server, 2) == 0, "prefix wait");
    joined = true;
  });
  wait_async_flag(waiting, "consumer did not start");
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  require(!joined, "later completion skipped the unfinished prefix");
  release_a = true;
  a.join();
  b.join();
  consumer.join();
  require(joined, "prefix did not advance through the completed hole");
}

// The lane loop ends every dispatch, so end must complete only a claimed
// ticket, and only once.
void test_async_prefix_end_completes_only_claimed_ticket() {
  h2_pair pair;
  init_pair(&pair);
  rpc_async_sequence_end(&pair.server);
  require(pair.server.serving_async_sequence == 0,
          "end without a claim completed ticket 0");
  require(rpc_async_sequence_begin(&pair.server, 0) == 0, "claim failed");
  rpc_async_sequence_end(&pair.server);
  rpc_async_sequence_end(&pair.server);
  require(pair.server.serving_async_sequence == 1 &&
              pair.server.completed_async_sequences.empty(),
          "a claimed ticket did not complete exactly once");
}

// A connection-wide request leads with a marker for every earlier ticket.
void test_async_prefix_connection_wide_marker() {
  h2_pair pair;
  init_pair(&pair);
  for (int i = 0; i < 2; ++i) {
    require(rpc_write_start_request(&pair.client, 101) == 0 &&
                rpc_write_end(&pair.client) > 0 &&
                pair.client.write_ticket == uint64_t(i),
            "enqueue failed");
  }
  int32_t lane = rpc_http2_accept_stream(&pair.server);
  for (int i = 0; i < 2; ++i) {
    int header[2];
    uint64_t value;
    require(i == 0 || (rpc_http2_read_stream(&pair.server, lane, header,
                                             sizeof(header)) == 0 &&
                       header[0] == 0 && header[1] == 0 &&
                       rpc_http2_read_stream(&pair.server, lane, &value,
                                             sizeof(value)) == 0 &&
                       value == uint64_t(i)),
            "request missed the earlier ticket");
    require(rpc_http2_read_stream(&pair.server, lane, header, sizeof(header)) ==
                    0 &&
                header[0] >= 2 && header[1] == 101 &&
                rpc_http2_read_stream(&pair.server, lane, &value,
                                      sizeof(value)) == 0 &&
                value == uint64_t(i),
            "request lost its ticket");
  }
}

// A request takes its dependencies once it holds the builder, so one that
// overlapped another producer still waits for it. Scoped requests wait only
// for an object's newest ticket, and that ticket must cover every request
// that returned before a later one started.
void test_async_prefix_builder_wait_orders_overlap() {
  h2_pair pair;
  init_pair(&pair);
  pthread_mutex_lock(&pair.client.write_mutex);
  std::thread caller([&] {
    require(rpc_write_start_request(&pair.client, 101) == 0,
            "blocked request start failed");
    require(pair.client.write_dependency == 1,
            "a request that waited for the builder missed the overlap");
    require(rpc_write_end(&pair.client) > 0 && pair.client.write_ticket == 1,
            "blocked request enqueue failed");
    require(rpc_write_start_request(&pair.client, 102) == 0 &&
                rpc_write_end(&pair.client) > 0,
            "following request enqueue failed");
  });
  // The caller has acquired call_mutex, but cannot start its builder until
  // this test releases write_mutex.
  while (pthread_mutex_trylock(&pair.client.call_mutex) == 0) {
    pthread_mutex_unlock(&pair.client.call_mutex);
    std::this_thread::yield();
  }
  // Simulate another producer publishing sequence 0 during the overlap.
  pair.client.issued_async_sequence = 1;
  pthread_mutex_unlock(&pair.client.write_mutex);
  caller.join();
  int32_t lane = rpc_http2_accept_stream(&pair.server);
  int marker[2];
  uint64_t published = 0;
  int header[2];
  uint64_t ticket = 0;
  require(rpc_http2_read_stream(&pair.server, lane, marker, sizeof(marker)) ==
                  0 &&
              marker[0] == 0 && marker[1] == 0 &&
              rpc_http2_read_stream(&pair.server, lane, &published,
                                    sizeof(published)) == 0 &&
              published == 1,
          "blocked request does not wait for the overlapping producer");
  require(
      rpc_http2_read_stream(&pair.server, lane, header, sizeof(header)) == 0 &&
          header[0] >= 2 && header[1] == 101 &&
          rpc_http2_read_stream(&pair.server, lane, &ticket, sizeof(ticket)) ==
              0 &&
          ticket == 1,
      "blocked request lost its ticket");
  require(rpc_http2_read_stream(&pair.server, lane, marker, sizeof(marker)) ==
                  0 &&
              marker[0] == 0 && marker[1] == 0 &&
              rpc_http2_read_stream(&pair.server, lane, &published,
                                    sizeof(published)) == 0 &&
              published == 2,
          "following request does not wait for both earlier tickets");
  require(
      rpc_http2_read_stream(&pair.server, lane, header, sizeof(header)) == 0 &&
          header[0] >= 2 && header[1] == 102 &&
          rpc_http2_read_stream(&pair.server, lane, &ticket, sizeof(ticket)) ==
              0 &&
          ticket == 2,
      "following request lost its ticket");
}

void test_async_prefix_wait_preserves_flow_control() {
  h2_pair pair;
  init_pair(&pair);
  require(rpc_write_start_request(&pair.client, 101) == 0 &&
              rpc_write_end(&pair.client) > 0,
          "producer enqueue");
  int32_t producer_lane = rpc_http2_accept_stream(&pair.server);
  // Dispatch claims the producer's ticket; it stays open until ended below.
  require(rpc_bind_http2_stream(&pair.server, producer_lane) == 0 &&
              rpc_dispatch(&pair.server, 0) == 101 &&
              !rpc_request_awaited(&pair.server) &&
              rpc_read_end(&pair.server) > 0,
          "producer dispatch");
  // Twice the window: the sender finishes only if the server keeps crediting.
  std::vector<unsigned char> payload(2 * LUPINE_FF_STAGING_WINDOW_BYTES);
  fill_lcg(payload, 53);
  std::atomic<bool> sent{false};
  std::thread sender([&] {
    rpc_write_cursor cursor(payload.data(), payload.size());
    require(rpc_write_start_request(&pair.client, 102) == 0 &&
                rpc_write_cursors(&pair.client, &cursor, 1) == 0 &&
                rpc_write_end(&pair.client) > 0,
            "consumer enqueue");
    sent = true;
  });
  int32_t consumer_lane = rpc_http2_accept_stream(&pair.server);
  std::atomic<bool> consumed{false};
  std::thread consumer([&] {
    require(rpc_bind_http2_stream(&pair.server, consumer_lane) == 0 &&
                rpc_dispatch(&pair.server, 0) == 102,
            "consumer dispatch");
    std::vector<unsigned char> received(payload.size());
    require(rpc_read(&pair.server, received.data(), received.size()) >= 0 &&
                received == payload && rpc_read_end(&pair.server) > 0,
            "consumer payload corrupted");
    consumed = true;
    rpc_unbind_http2_stream(&pair.server);
  });
  wait_async_flag(sent, "prefix wait stopped flow-control progress");
  require(!consumed, "consumer skipped its unfinished prerequisite");
  rpc_async_sequence_end(&pair.server);
  rpc_unbind_http2_stream(&pair.server);
  sender.join();
  consumer.join();
}

void test_async_prefix_shutdown_wakes_waiters() {
  for (bool peer_failure : {false, true}) {
    h2_pair pair;
    init_pair(&pair);
    exchange_settings(&pair);
    std::atomic<bool> waiting{false}, finished{false};
    std::thread waiter([&] {
      waiting = true;
      require(rpc_async_sequence_wait(&pair.server, 1) == -1,
              "transport failure did not cancel the prefix wait");
      finished = true;
    });
    wait_async_flag(waiting, "prefix waiter did not start");
    if (peer_failure) {
      rpc_close_transport_socket(&pair.client);
    } else {
      rpc_shutdown_transport_socket(&pair.server);
    }
    wait_async_flag(finished, "shutdown stranded a prefix waiter");
    waiter.join();
  }
}

// A server lane that gives up on its connection must fail the client's waiters
// even while another lane, blocked in a handler, keeps the socket open.
void test_server_shutdown_fails_client_waiters() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);

  int32_t lane = rpc_http2_lane_stream(&pair.client, 601);
  require(lane > 0 && rpc_http2_accept_stream(&pair.server) == lane,
          "waiter lane setup failed");
  std::atomic<bool> waiting{false}, finished{false};
  int result = 0;
  std::thread waiter([&] {
    char byte;
    waiting = true;
    result = rpc_http2_read_stream(&pair.client, lane, &byte, 1);
    finished = true;
  });
  wait_async_flag(waiting, "client waiter did not start");
  rpc_shutdown_transport_socket(&pair.server);
  wait_async_flag(finished, "server shutdown left the client waiting");
  waiter.join();
  require(result == -1, "client waiter did not fail");
}

// Handlers start request chains without their own null checks; an unreachable
// server (null route conn) or a failed connection must fail the chain here
// instead of dereferencing the conn.
void test_request_start_rejects_null_and_closed_conn() {
  require(rpc_write_start_request(nullptr, 42) == -1,
          "null conn request start did not fail");
  conn_t closed = {};
  closed.closed = 1;
  require(rpc_write_start_request(&closed, 42) == -1,
          "closed conn request start did not fail");
}

// Threads that wait for answers on the shared host-writes lane each read
// their own: a flush settle and a bulk copy to host memory can overlap.
void test_rpc_host_writes_awaited_answers() {
  h2_pair pair;
  init_pair(&pair);
  exchange_settings(&pair);
  static constexpr int kThreads = 4;
  static constexpr int kPerThread = 300;
  std::thread server([&] {
    bind_accepted_stream(&pair.server, "host-writes lane bind failed");
    for (int i = 0; i < kThreads * kPerThread; ++i) {
      int payload = 0;
      require(rpc_dispatch(&pair.server, 0) == 106 &&
                  rpc_read(&pair.server, &payload, sizeof(payload)) == 0,
              "host-writes request read failed");
      int request_id = rpc_read_end(&pair.server);
      require(request_id > 0 &&
                  rpc_write_start_response(&pair.server, request_id) == 0 &&
                  rpc_write(&pair.server, &payload, sizeof(payload)) == 0 &&
                  rpc_write_end(&pair.server) == request_id,
              "host-writes answer failed");
    }
    rpc_unbind_http2_stream(&pair.server);
  });
  std::vector<std::thread> callers;
  for (int t = 0; t < kThreads; ++t) {
    callers.emplace_back([&pair, t] {
      for (int i = 0; i < kPerThread; ++i) {
        int payload = t * kPerThread + i;
        int answer = -1;
        require(rpc_write_start_request_on(&pair.client, 106,
                                           RPC_SCOPE_HOST_WRITES) == 0 &&
                    rpc_write(&pair.client, &payload, sizeof(payload)) == 0 &&
                    rpc_wait_for_response(&pair.client) == 0 &&
                    rpc_read(&pair.client, &answer, sizeof(answer)) == 0 &&
                    rpc_read_end(&pair.client) > 0,
                "a host-writes caller lost its answer");
        require(answer == payload,
                "a host-writes caller read another's answer");
      }
    });
  }
  for (auto &caller : callers) {
    caller.join();
  }
  server.join();
}

// TSan supports only narrow application VA bands and owns these fixed test
// addresses itself. CUDA targets are not TSan-instrumented in this project.
#if defined(MAP_FIXED_NOREPLACE) && !defined(__SANITIZE_THREAD__) &&           \
    !defined(_WIN32)
void test_rpc_read_uses_w_offset() {
  long configured_page_size = sysconf(_SC_PAGESIZE);
  require(configured_page_size > 0, "page size lookup failed");
  size_t page_size = static_cast<size_t>(configured_page_size);

  char path[] = "/tmp/lupine-rpc-alias-XXXXXX";
  int fd = mkstemp(path);
  require(fd >= 0, "shared alias file creation failed");
  unlink(path);
  require(ftruncate(fd, static_cast<off_t>(page_size)) == 0,
          "shared alias file resize failed");

  uintptr_t server_address =
      LUPINE_HOST_ALLOCATION_SERVER_BASE + UINT64_C(0x200000);
  uintptr_t read_address = server_address + LUPINE_HOST_ALLOCATION_R_OFFSET;
  uintptr_t write_address = server_address + LUPINE_HOST_ALLOCATION_W_OFFSET;
  void *read_view =
      mmap(reinterpret_cast<void *>(read_address), page_size,
           PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, fd, 0);
  void *write_view =
      mmap(reinterpret_cast<void *>(write_address), page_size,
           PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, fd, 0);
  close(fd);
  require(read_view == reinterpret_cast<void *>(read_address) &&
              write_view == reinterpret_cast<void *>(write_address),
          "fixed shared alias mapping failed");
  require(mprotect(read_view, page_size, PROT_NONE) == 0,
          "read view protection failed");

  h2_pair pair;
  init_pair(&pair);
  pair.client.w_offset = LUPINE_HOST_ALLOCATION_W_OFFSET;
  constexpr int kOp = 83;
  const std::array<unsigned char, 8> expected = {3, 1, 4, 1, 5, 9, 2, 6};
  std::thread server([&] {
    bind_accepted_stream(&pair.server, "alias response stream bind failed");
    require(rpc_dispatch(&pair.server, 0) == kOp,
            "alias response dispatch failed");
    int request_id = rpc_read_end(&pair.server);
    require(request_id > 0, "alias request read end failed");
    require(rpc_write_start_response(&pair.server, request_id) == 0,
            "alias response write start failed");
    require(rpc_write(&pair.server, expected.data(), expected.size()) == 0,
            "alias response write failed");
    require(rpc_write_end(&pair.server) == request_id,
            "alias response write end failed");
    rpc_unbind_http2_stream(&pair.server);
  });

  require(rpc_write_start_request(&pair.client, kOp) == 0,
          "alias request write start failed");
  int request_id = rpc_write_end(&pair.client);
  require(request_id > 0, "alias request write end failed");
  require(rpc_read_start(&pair.client, request_id) == 0,
          "alias response read start failed");
  require(rpc_read(&pair.client, read_view, expected.size()) == 0,
          "alias response read failed");
  require(rpc_read_end(&pair.client) == request_id,
          "alias response read end failed");
  server.join();

  require(memcmp(read_view, expected.data(), expected.size()) == 0,
          "read view did not observe the writable alias");
  require(pair.client.host_allocation_writes.size() == 1 &&
              pair.client.host_allocation_writes[0].start == read_address &&
              pair.client.host_allocation_writes[0].size == expected.size(),
          "alias response write was not tracked");
  require(pair.client.host_allocation_writes_pending != 0,
          "alias response write was not marked pending");

  munmap(read_view, page_size);
  munmap(write_view, page_size);
}
#endif

} // namespace

#ifdef __linux__
void init_shm_pair(h2_pair *pair) {
  init_pair(pair);
  int fd = lupine_shm_lanes_server_create(&pair->server);
  require(fd >= 0 && lupine_shm_lanes_client_attach(
                         &pair->client, fd, lupine_shm_lanes_region_bytes()),
          "shared-memory lanes did not attach");
  close(fd);
  lupine_shm_lanes_serve(&pair->server);
}

void test_hairpin_encoding() {
  // The shared-host response arrives on a stream already committed to zstd.
  // The host-writes lane always uses HTTP/2, even with shared rings attached.
  h2_pair pair;
  init_pair_sockets(&pair);
  require(rpc_http2_client_init(&pair.client) == 0, "client init");
  raw_h2_peer server(pair.server.connfd, true);
  server.receive_headers(1);
  require(rpc_http2_client_await_ready(&pair.client) == 0, "handshake");
  int fd = lupine_shm_lanes_server_create(&pair.server);
  require(fd >= 0 && lupine_shm_lanes_client_attach(
                         &pair.client, fd, lupine_shm_lanes_region_bytes()),
          "shared-memory lanes did not attach");
  close(fd);
  require(pair.client.hairpin, "shared namespace was not detected");
  require(rpc_http2_lane_stream(&pair.client, ~uint64_t{0}) > 0, "lane open");
  server.receive_headers(2);
  require(server.encodings == std::vector<std::string>({"zstd"}) &&
              server.accepted == std::vector<std::string>({"zstd", "identity"}),
          "unexpected dispatch or hairpin lane encoding");
}

void test_shm_without_hairpin() {
  // Simulate an older worker's zero padding and a different namespace.
  for (uint64_t inode : {uint64_t{0}, UINT64_MAX}) {
    h2_pair pair;
    init_pair_sockets(&pair);
    int fd = lupine_shm_lanes_server_create(&pair.server);
    constexpr off_t netns_offset = 24;
    require(fd >= 0 && pwrite(fd, &inode, sizeof(inode), netns_offset) ==
                           sizeof(inode),
            "set test namespace");
    require(lupine_shm_lanes_client_attach(&pair.client, fd,
                                           lupine_shm_lanes_region_bytes()),
            "namespace mismatch should not disable shared memory");
    close(fd);
    require(!pair.client.hairpin, "unexpected hairpin");
  }
}

void test_mixed_lane_encoders() {
  h2_pair pair;
  init_shm_pair(&pair);
  int32_t lane = rpc_http2_lane_stream(&pair.client, ~uint64_t{0});
  require(lane > 0 && rpc_http2_accept_stream(&pair.server) == lane,
          "missing HTTP/2 lane");
  // Start both dispatch encoders only after the identity headers arrive.
  exchange_settings(&pair);
  char byte = 0;
  require(write_stream_bytes(&pair.client, lane, "a", 1) == 0 &&
              rpc_http2_read_stream(&pair.server, lane, &byte, 1) == 0 &&
              byte == 'a' &&
              write_stream_bytes(&pair.server, lane, "b", 1) == 0 &&
              rpc_http2_read_stream(&pair.client, lane, &byte, 1) == 0 &&
              byte == 'b',
          "identity lane exchange");
}

template <typename T>
void read_value(conn_t *conn, int32_t lane, T expected, const char *message) {
  T value{};
  require(rpc_http2_read_stream(conn, lane, &value, sizeof(value)) == 0 &&
              value == expected,
          message);
}

void read_marker(conn_t *conn, int32_t lane, int kind, uint64_t value,
                 const char *message) {
  read_value(conn, lane, 0, message);
  read_value(conn, lane, kind, message);
  read_value(conn, lane, value, message);
}

void read_request(conn_t *conn, int32_t lane, int op, uint64_t ticket,
                  const std::vector<unsigned char> &payload,
                  const char *message) {
  int header[2] = {};
  require(rpc_http2_read_stream(conn, lane, header, sizeof(header)) == 0 &&
              header[0] >= 2 && header[1] == op,
          message);
  read_value(conn, lane, ticket, message);
  std::vector<unsigned char> body(payload.size());
  require(body.empty() || (rpc_http2_read_stream(conn, lane, body.data(),
                                                 body.size()) == 0 &&
                           body == payload),
          message);
}

// An oversized request stays on its lane: that thread holds its context.
void test_shm_lane_keeps_large_requests_in_order() {
  h2_pair pair;
  init_shm_pair(&pair);
  std::vector<unsigned char> small(64), big(3 << 20);
  fill_lcg(small, 3);
  fill_lcg(big, 4);
  const std::vector<unsigned char> *payloads[] = {&small, &big, &small};
  for (int i = 0; i < 3; ++i) {
    require(rpc_write_start_request(&pair.client, 101 + i) == 0 &&
                rpc_write(&pair.client, payloads[i]->data(),
                          payloads[i]->size()) == 0 &&
                rpc_write_end(&pair.client) > 0 &&
                lupine_shm_lane_stream(pair.client.write_stream_id),
            "request did not go on the shared-memory lane");
  }
  int32_t lane = rpc_http2_accept_stream(&pair.server);
  require(lupine_shm_lane_stream(lane), "server was not offered the slot");
  read_request(&pair.server, lane, 101, 0, small, "first request");
  read_marker(&pair.server, lane, 0, 1, "second request lost its fence");
  read_request(&pair.server, lane, 102, 1, big, "request past the ring");
  read_marker(&pair.server, lane, 0, 2, "last request lost its fence");
  read_request(&pair.server, lane, 103, 2, small, "last request");
  // Ending the lane waits for what is still queued.
  require(rpc_write_start_request(&pair.client, 104) == 0 &&
              rpc_write(&pair.client, big.data(), big.size()) == 0 &&
              rpc_write_end(&pair.client) > 0,
          "queued request failed");
  // A thread's lane id is its thread id's hash.
  rpc_write_lane_termination(
      &pair.client, std::hash<std::thread::id>{}(std::this_thread::get_id()));
  read_marker(&pair.server, lane, 0, 3, "queued request lost its fence");
  read_request(&pair.server, lane, 104, 3, big, "lane ended before its bytes");
  unsigned char byte = 0;
  require(rpc_http2_read_stream(&pair.server, lane, &byte, 1) ==
              LUPINE_RPC_HTTP2_STREAM_END,
          "lane did not end after its queued bytes");
}

// Bytes cross the ring's end intact, and answers wait for room.
void test_shm_lane_wraps_and_waits_for_room() {
  h2_pair pair;
  init_shm_pair(&pair);
  int32_t lane = lupine_shm_lane_for(&pair.client, 9);
  require(lane >= 0 && lupine_shm_lane_for(&pair.client, 9) == lane,
          "lane did not keep its slot");
  require(lupine_shm_lane_for(&pair.client, ~uint64_t{0}) < 0,
          "the host-writes lane must stay on HTTP/2");
  require(rpc_http2_accept_stream(&pair.server) == lane,
          "server was not offered the slot");
  std::vector<unsigned char> sent(3 << 20);
  fill_lcg(sent, 5);
  std::thread writer([&] {
    size_t offset = 0;
    for (size_t step = 1; offset < sent.size(); step = step * 7 % 65521 + 1) {
      size_t size = std::min(step, sent.size() - offset);
      rpc_write_cursor cursor(sent.data() + offset, size);
      require(rpc_http2_write_stream(&pair.client, lane, &cursor, 1) == 0,
              "client write failed");
      offset += size;
    }
  });
  std::vector<unsigned char> received(sent.size() + 4096);
  size_t offset = 0;
  while (offset < sent.size()) {
    size_t size = std::min<size_t>(1000, sent.size() - offset);
    size_t ahead = std::min<size_t>(4096, sent.size() - offset - size);
    require(rpc_http2_read_stream(&pair.server, lane, received.data() + offset,
                                  size, &ahead) == 0,
            "server read failed");
    offset += size + ahead;
  }
  writer.join();
  received.resize(sent.size());
  require(received == sent, "bytes changed crossing the ring");

  std::vector<unsigned char> answer(1 << 20);
  fill_lcg(answer, 6);
  std::thread server([&] {
    rpc_write_cursor cursor(answer.data(), answer.size());
    require(rpc_http2_write_stream(&pair.server, lane, &cursor, 1) == 0,
            "server answer larger than the ring failed");
  });
  std::vector<unsigned char> got(answer.size());
  require(rpc_http2_read_stream(&pair.client, lane, got.data(), got.size()) ==
                  0 &&
              got == answer,
          "client read of a large answer failed");
  server.join();
}

// An ended lane's slot is reused under a stream id the old one cannot reach.
void test_shm_lane_end_and_reuse() {
  h2_pair pair;
  init_shm_pair(&pair);
  int32_t lanes[64];
  for (uint64_t i = 0; i < 64; ++i) {
    lanes[i] = lupine_shm_lane_for(&pair.client, 100 + i);
    require(lanes[i] >= 0, "slot open failed");
  }
  require(lupine_shm_lane_for(&pair.client, 200) < 0,
          "a lane past the last slot must use HTTP/2");
  rpc_write_lane_termination(&pair.client, 100);
  unsigned char byte = 0;
  require(rpc_http2_read_stream(&pair.server, lanes[0], &byte, 1) ==
              LUPINE_RPC_HTTP2_STREAM_END,
          "server did not see the lane end");
  require(rpc_http2_end_stream(&pair.server, lanes[0]) == 0 &&
              rpc_http2_read_stream(&pair.client, lanes[0], &byte, 1) ==
                  LUPINE_RPC_HTTP2_STREAM_END,
          "client did not see the answer stream end");
  require(lupine_shm_lane_for(&pair.client, 200) < 0,
          "a lane on HTTP/2 moved to a freed slot");
  int32_t reused = lupine_shm_lane_for(&pair.client, 300);
  require(reused >= 0 && reused != lanes[0], "slot was not reused");
  require(rpc_http2_read_stream(&pair.server, lanes[0], &byte, 1) < 0,
          "a stale stream id still reached its old slot");
  rpc_write_cursor cursor(&byte, 1);
  byte = 42;
  require(rpc_http2_write_stream(&pair.client, reused, &cursor, 1) == 0,
          "write on the reused slot failed");
  byte = 0;
  require(rpc_http2_read_stream(&pair.server, reused, &byte, 1) == 0 &&
              byte == 42,
          "reused slot kept the old stream's state");
}

// A failed transport releases readers blocked on shared memory.
void test_shm_lane_transport_failure_wakes_readers() {
  h2_pair pair;
  init_shm_pair(&pair);
  int32_t lane = lupine_shm_lane_for(&pair.client, 7);
  require(rpc_http2_accept_stream(&pair.server) == lane, "slot not offered");
  std::promise<int> result;
  std::thread reader([&] {
    unsigned char byte;
    result.set_value(rpc_http2_read_stream(&pair.server, lane, &byte, 1));
  });
  rpc_shutdown_transport_socket(&pair.client);
  auto done = result.get_future();
  require(done.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
              done.get() < 0,
          "reader stayed blocked after the transport failed");
  reader.join();
  require(lupine_shm_lane_for(&pair.client, 8) < 0,
          "a closed region handed out a lane");
}
#endif

int main() {
  RUN_CASE(test_writer_poll_learns_short_arrivals());
  RUN_CASE(test_writer_poll_decays_and_recovers());
  RUN_CASE(test_writer_poll_ceiling());
  const rpc_lifecycle_hooks hooks = {nullptr, nullptr,
                                     test_response_completed_hook, nullptr,
                                     test_host_allocation_alias_hook};
  require(rpc_set_lifecycle_hooks(&hooks) == 0,
          "failed to install RPC test lifecycle hooks");
  RUN_CASE(test_server_rejects_unsupported_request_encoding());
  RUN_CASE(test_client_rejects_unsupported_response_encoding());
  RUN_CASE(test_client_reports_rejected_handshake_status());
  RUN_CASE(test_client_identity_encoding_headers());
  RUN_CASE(test_server_honors_identity_accept_encoding());
  RUN_CASE(test_client_request_scheme(false));
#ifdef LUPINE_TLS_OPENSSL
  RUN_CASE(test_client_request_scheme(true));
#endif
  RUN_CASE(test_zstd_frame_validation());
  RUN_CASE(test_profile_hash_compatibility());
  RUN_CASE(test_async_prefix_allows_overlap_and_joins_holes());
  RUN_CASE(test_async_prefix_end_completes_only_claimed_ticket());
  RUN_CASE(test_async_prefix_connection_wide_marker());
#ifdef __linux__
  RUN_CASE(test_hairpin_encoding());
  RUN_CASE(test_shm_without_hairpin());
  RUN_CASE(test_mixed_lane_encoders());
  RUN_CASE(test_shm_lane_keeps_large_requests_in_order());
  RUN_CASE(test_shm_lane_wraps_and_waits_for_room());
  RUN_CASE(test_shm_lane_end_and_reuse());
  RUN_CASE(test_shm_lane_transport_failure_wakes_readers());
#endif
  RUN_CASE(test_async_prefix_builder_wait_orders_overlap());
  RUN_CASE(test_async_prefix_wait_preserves_flow_control());
  RUN_CASE(test_async_prefix_shutdown_wakes_waiters());
  RUN_CASE(test_server_shutdown_fails_client_waiters());
  RUN_CASE(test_request_start_rejects_null_and_closed_conn());
#if defined(MAP_FIXED_NOREPLACE) && !defined(__SANITIZE_THREAD__) &&           \
    !defined(_WIN32)
  RUN_CASE(test_rpc_read_uses_w_offset());
#endif
  RUN_CASE(test_rpc_write_queue_grows());
  RUN_CASE(test_rpc_write_buffer_uses_fixed_allocation());
  RUN_CASE(test_rpc_write_buffer_cleans_up_on_transport_failure_and_destroy());
  RUN_CASE(test_rpc_small_payload_round_trip());
  RUN_CASE(test_rpc_repeated_responses_on_lane());
  RUN_CASE(test_rpc_request_nested_in_response_builder());
  RUN_CASE(test_rpc_response_completed_hook());
  RUN_CASE(test_rpc_host_writes_awaited_answers());
  RUN_CASE(test_process_control_preserves_queued_output());
  RUN_CASE(test_response_wait_sends_transport_heartbeat());
  RUN_CASE(test_data_provider_frame_sizing());
  RUN_CASE(test_client_to_server());
  RUN_CASE(test_server_receives_workload_id());
  RUN_CASE(test_server_to_client_after_request_headers());
  RUN_CASE(test_head_probe_cuda_version_metadata(LUPINE_CUDA_VERSION));
  RUN_CASE(test_head_probe_cuda_version_metadata(nullptr));
#if !defined(_WIN32) && !defined(__APPLE__)
  RUN_CASE(test_client_retries_va_conflict_on_same_connection());
#endif
  RUN_CASE(test_client_await_ready_reports_bulk_token(true));
  RUN_CASE(test_client_await_ready_reports_bulk_token(false));
  RUN_CASE(test_client_await_ready_reports_bulk_token(false, true));
  RUN_CASE(test_client_metadata_report());
  RUN_CASE(test_client_metadata_report(true, "job:old-server"));
  RUN_CASE(test_client_metadata_report(false, "job:worker-1"));
  RUN_CASE(test_client_metadata_report(false, std::string(256, 'x')));
  RUN_CASE(test_client_metadata_report(false, std::string(257, 'x')));
  RUN_CASE(test_client_metadata_report(false, std::string("\xc0\xaf")));
  lupine_test_unsetenv("LUPINE_WORKLOAD_ID");
  RUN_CASE(test_client_await_ready_reports_va_window());
  RUN_CASE(test_va_window_and_aliases_are_disjoint());
  RUN_CASE(test_va_claim_bumps_within_arena());
  RUN_CASE(test_va_claim_is_disjoint_under_contention());
  RUN_CASE(test_va_free_list_reuse_and_coalescing());
  RUN_CASE(test_vmm_failed_free_preserves_metadata());
  RUN_CASE(test_vmm_context_teardown_order());
#if !defined(_WIN32) && !defined(__APPLE__)
  RUN_CASE(test_out_of_arena_host_alias_read());
#endif
  RUN_CASE(test_fragmented_cursors());
  RUN_CASE(test_fragmented_frames_direct());
  RUN_CASE(test_partial_read_stages_only_overflow());
  RUN_CASE(test_truncated_read_clears_direct_destination());
  RUN_CASE(test_shutdown_wakes_idle_reader());
  RUN_CASE(test_destroy_drains_pending_output());
  RUN_CASE(test_close_already_failed_transport_socket());
  RUN_CASE(test_abort_failed_transport_with_queued_data());
  RUN_CASE(test_independent_stream_lanes());
  RUN_CASE(test_socket_reader_hands_off_between_streams());
#ifdef __GLIBC__
  RUN_CASE(test_closed_lanes_release_buffers());
  RUN_CASE(test_flow_controlled_backlog_stays_bounded());
#endif
  RUN_CASE(test_large_payload());
  RUN_CASE(test_zstd_content_encoding_round_trip());
  RUN_CASE(test_identity_content_encoding_round_trip());
  RUN_CASE(test_zstd_lane_round_trip());
  RUN_CASE(test_identity_lane_round_trip());
  RUN_CASE(test_identity_end_stream_after_flush());
  RUN_CASE(test_refillable_cursor_round_trip());
#ifndef _WIN32
  RUN_CASE(test_refillable_cursor_across_flow_control_window());
#endif
  RUN_CASE(test_payload_larger_than_flow_control_window());
#ifndef __SANITIZE_THREAD__
  RUN_CASE(test_read_larger_than_int_max());
#endif
  RUN_CASE(test_reset_wakes_flow_controlled_writer());
  RUN_CASE(test_va_provider_supplies_window());
  RUN_CASE(test_va_provider_negotiation_collision_claim_and_release());
  std::cout << "h2_test: PASS" << std::endl;
  return 0;
}

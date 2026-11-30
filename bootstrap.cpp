// Both ends of the bootstrap connection (bootstrap.h), each an nghttp2
// session. The server's end reads the client's frames one at a time, so it
// never consumes the fresh preface the RPC session reads, and it sends nothing
// once its response's last frame is out.

#include "bootstrap.h"

#include "client_bundle.h"
#include "lupine_log.h"

#include <nghttp2/nghttp2.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace {

constexpr char kPreface[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
constexpr size_t kPrefaceLength = sizeof(kPreface) - 1;
constexpr size_t kFrameHeaderLength = 9;
// The server never raises SETTINGS_MAX_FRAME_SIZE, so no frame it receives is
// longer, and every frame's first byte is zero: a fresh preface, which starts
// with 'P', is told apart from the frames before it by its first byte.
constexpr size_t kMaxFrameLength = 16384;
constexpr size_t kMaxBody = size_t{1} << 30;
// For each read or write of the request and response.
constexpr int kExchangeSeconds = 30;
// For the client to be loaded, which first unpacks and verifies its bundle.
constexpr int kStartOverSeconds = 120;

uint32_t be24(const unsigned char *p) {
  return static_cast<uint32_t>(p[0]) << 16 | static_cast<uint32_t>(p[1]) << 8 |
         p[2];
}

uint32_t be32(const unsigned char *p) {
  return static_cast<uint32_t>(p[0]) << 24 | be24(p + 1);
}

bool read_exact(lupine_socket_t fd, unsigned char *data, size_t size) {
  while (size > 0) {
    ssize_t received = lupine_socket_recv(fd, data, size);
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

// One frame, its header and payload, as it came.
bool read_frame(lupine_socket_t fd, std::vector<unsigned char> *frame) {
  frame->resize(kFrameHeaderLength);
  if (!read_exact(fd, frame->data(), kFrameHeaderLength)) {
    return false;
  }
  size_t length = be24(frame->data());
  if (length > kMaxFrameLength) {
    return false;
  }
  frame->resize(kFrameHeaderLength + length);
  return read_exact(fd, frame->data() + kFrameHeaderLength, length);
}

std::vector<nghttp2_nv> nv(const lupine_bootstrap_headers &headers) {
  std::vector<nghttp2_nv> fields;
  for (const auto &header : headers) {
    fields.push_back(
        {reinterpret_cast<uint8_t *>(const_cast<char *>(header.first.data())),
         reinterpret_cast<uint8_t *>(const_cast<char *>(header.second.data())),
         header.first.size(), header.second.size(), NGHTTP2_NV_FLAG_NONE});
  }
  return fields;
}

std::string text(const uint8_t *data, size_t size) {
  return std::string(reinterpret_cast<const char *>(data), size);
}

// The server's end: one request, answered.
struct server_state {
  const rpc_http2_server_metadata *metadata = nullptr;
  int32_t stream = 0;
  std::string method, path, if_none_match;
  // The body being sent, and how far.
  const lupine_client_bundle_payload *bundle = nullptr;
  size_t chunk = 0;
  size_t offset = 0;
  int status = 0;
  // The response's last frame is out.
  bool responded = false;
  // The client gave up first: a GOAWAY, or the request's stream reset.
  bool abandoned = false;
};

int on_request_header(nghttp2_session *, const nghttp2_frame *frame,
                      const uint8_t *name, size_t name_length,
                      const uint8_t *value, size_t value_length, uint8_t,
                      void *user) {
  auto *state = static_cast<server_state *>(user);
  if (frame->hd.type != NGHTTP2_HEADERS ||
      frame->headers.cat != NGHTTP2_HCAT_REQUEST) {
    return 0;
  }
  if (state->stream == 0) {
    state->stream = frame->hd.stream_id;
  }
  // A bootstrap connection carries one request.
  if (frame->hd.stream_id != state->stream) {
    return NGHTTP2_ERR_CALLBACK_FAILURE;
  }
  std::string field = text(name, name_length);
  if (field == ":method") {
    state->method = text(value, value_length);
  } else if (field == ":path") {
    state->path = text(value, value_length);
  } else if (field == "if-none-match") {
    state->if_none_match = text(value, value_length);
  }
  return 0;
}

ssize_t read_bundle(nghttp2_session *, int32_t, uint8_t *buffer, size_t length,
                    uint32_t *flags, nghttp2_data_source *, void *user) {
  auto *state = static_cast<server_state *>(user);
  const lupine_client_bundle_payload &bundle = *state->bundle;
  size_t copied = 0;
  while (copied < length && state->chunk < bundle.chunk_count) {
    const lupine_client_bundle_chunk &part = bundle.chunks[state->chunk];
    size_t take = std::min(length - copied, part.size - state->offset);
    memcpy(buffer + copied, part.data + state->offset, take);
    copied += take;
    state->offset += take;
    if (state->offset == part.size) {
      ++state->chunk;
      state->offset = 0;
    }
  }
  if (state->chunk == bundle.chunk_count) {
    *flags |= NGHTTP2_DATA_FLAG_EOF;
  }
  return static_cast<ssize_t>(copied);
}

// Once the request has all arrived, answers it as serve_client_bundle
// answers the same request over HTTP/1.1.
int on_request_frame(nghttp2_session *session, const nghttp2_frame *frame,
                     void *user) {
  auto *state = static_cast<server_state *>(user);
  if (frame->hd.type == NGHTTP2_GOAWAY) {
    state->abandoned = true;
    return 0;
  }
  if (state->stream == 0 || frame->hd.stream_id != state->stream ||
      (frame->hd.flags & NGHTTP2_FLAG_END_STREAM) == 0) {
    return 0;
  }
  const lupine_client_bundle_payload *bundle = nullptr;
  state->status = lupine_client_bundle_answer(
      state->method, state->path, state->if_none_match,
      state->metadata == nullptr ? nullptr : state->metadata->client_bundles,
      &bundle);
  lupine_bootstrap_headers response = {
      {":status", std::to_string(state->status)}};
  if (state->status == 405) {
    response.emplace_back("allow", "GET, HEAD");
  }
  if (bundle != nullptr) {
    response.emplace_back("etag", bundle->etag);
    response.emplace_back("content-digest", bundle->content_digest);
    response.emplace_back("cache-control", "no-cache");
  }
  if (state->status == 200) {
    response.emplace_back("content-type",
                          "application/vnd.lupine.client-bundle.v1+zip");
    response.emplace_back("content-length", std::to_string(bundle->size));
  }
  const rpc_http2_server_metadata *metadata = state->metadata;
  if (metadata != nullptr && metadata->backend_version != nullptr &&
      metadata->backend_version[0] != '\0') {
    response.emplace_back("x-lupine-cuda-version", metadata->backend_version);
  }
  nghttp2_data_provider provider = {};
  provider.read_callback = read_bundle;
  bool body =
      state->status == 200 && state->method != "HEAD" && bundle->size > 0;
  state->bundle = body ? bundle : nullptr;
  std::vector<nghttp2_nv> fields = nv(response);
  return nghttp2_submit_response(session, state->stream, fields.data(),
                                 fields.size(), body ? &provider : nullptr) == 0
             ? 0
             : NGHTTP2_ERR_CALLBACK_FAILURE;
}

int on_response_frame_sent(nghttp2_session *, const nghttp2_frame *frame,
                           void *user) {
  auto *state = static_cast<server_state *>(user);
  if (state->stream != 0 && frame->hd.stream_id == state->stream &&
      (frame->hd.flags & NGHTTP2_FLAG_END_STREAM) != 0) {
    state->responded = true;
  }
  return 0;
}

int on_request_closed(nghttp2_session *, int32_t stream, uint32_t, void *user) {
  auto *state = static_cast<server_state *>(user);
  if (stream == state->stream && !state->responded) {
    state->abandoned = true;
  }
  return 0;
}

// Once the response is sent: discards what the client sends until it starts
// the connection over, leaving its fresh preface unread.
int await_start_over(lupine_socket_t fd) {
  lupine_socket_set_timeout(fd, kStartOverSeconds);
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(kStartOverSeconds);
  std::vector<unsigned char> frame;
  for (;;) {
    unsigned char next[kPrefaceLength];
    ssize_t received = lupine_socket_peek(fd, next, sizeof(next));
    if (received < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (received <= 0) {
      return received == 0 ? 1 : -1;
    }
    if (next[0] == kPreface[0]) {
      if (memcmp(next, kPreface, static_cast<size_t>(received)) != 0 ||
          std::chrono::steady_clock::now() > deadline) {
        return -1;
      }
      if (static_cast<size_t>(received) == kPrefaceLength) {
        lupine_socket_set_timeout(fd, 0);
        return 0;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    if (!read_frame(fd, &frame)) {
      return -1;
    }
    if (frame[3] == NGHTTP2_GOAWAY) {
      return 1;
    }
  }
}

struct fetch_state {
  int32_t stream = -1;
  lupine_bootstrap_response *response = nullptr;
  bool closed = false;
  uint32_t error = 0;
};

int on_response_header(nghttp2_session *, const nghttp2_frame *frame,
                       const uint8_t *name, size_t name_length,
                       const uint8_t *value, size_t value_length, uint8_t,
                       void *user) {
  auto *state = static_cast<fetch_state *>(user);
  if (frame->hd.type != NGHTTP2_HEADERS ||
      frame->hd.stream_id != state->stream) {
    return 0;
  }
  std::string field = text(name, name_length);
  if (field == ":status") {
    state->response->status = atoi(text(value, value_length).c_str());
  } else if (field == "etag") {
    state->response->etag = text(value, value_length);
  }
  return 0;
}

int on_response_data(nghttp2_session *, uint8_t, int32_t stream,
                     const uint8_t *data, size_t length, void *user) {
  auto *state = static_cast<fetch_state *>(user);
  if (stream != state->stream) {
    return 0;
  }
  std::string &body = state->response->body;
  if (body.size() + length > kMaxBody) {
    return NGHTTP2_ERR_CALLBACK_FAILURE;
  }
  body.append(reinterpret_cast<const char *>(data), length);
  return 0;
}

int on_response_closed(nghttp2_session *, int32_t stream, uint32_t error,
                       void *user) {
  auto *state = static_cast<fetch_state *>(user);
  if (stream == state->stream) {
    state->closed = true;
    state->error = error;
  }
  return 0;
}

} // namespace

int lupine_bootstrap_check(const unsigned char *data, size_t size) {
  if (size < kPrefaceLength + kFrameHeaderLength) {
    return -1;
  }
  const unsigned char *settings = data + kPrefaceLength;
  size_t length = be24(settings);
  if (settings[3] != NGHTTP2_SETTINGS ||
      (settings[4] & NGHTTP2_FLAG_ACK) != 0 ||
      (be32(settings + 5) & 0x7fffffff) != 0 || length % 6 != 0 ||
      length > kMaxFrameLength) {
    return 0;
  }
  if (size < kPrefaceLength + kFrameHeaderLength + length) {
    return -1;
  }
  for (size_t i = 0; i < length; i += 6) {
    const unsigned char *setting = settings + kFrameHeaderLength + i;
    if ((setting[0] << 8 | setting[1]) == LUPINE_H2_SETTINGS_BOOTSTRAP &&
        be32(setting + 2) == 1) {
      return 1;
    }
  }
  return 0;
}

int lupine_bootstrap_serve(lupine_socket_t fd,
                           const rpc_http2_server_metadata *metadata) {
  server_state state;
  state.metadata = metadata;
  nghttp2_session_callbacks *callbacks = nullptr;
  if (nghttp2_session_callbacks_new(&callbacks) != 0) {
    return -1;
  }
  nghttp2_session_callbacks_set_on_header_callback(callbacks,
                                                   on_request_header);
  nghttp2_session_callbacks_set_on_frame_recv_callback(callbacks,
                                                       on_request_frame);
  nghttp2_session_callbacks_set_on_frame_send_callback(callbacks,
                                                       on_response_frame_sent);
  nghttp2_session_callbacks_set_on_stream_close_callback(callbacks,
                                                         on_request_closed);
  nghttp2_session *session = nullptr;
  int created = nghttp2_session_server_new(&session, callbacks, &state);
  nghttp2_session_callbacks_del(callbacks);
  if (created != 0) {
    return -1;
  }

  lupine_socket_set_timeout(fd, kExchangeSeconds);
  // The server's connection preface is an empty SETTINGS frame.
  std::vector<unsigned char> input(kPrefaceLength);
  bool ok =
      nghttp2_submit_settings(session, NGHTTP2_FLAG_NONE, nullptr, 0) == 0 &&
      read_exact(fd, input.data(), input.size()) &&
      nghttp2_session_mem_recv(session, input.data(), input.size()) ==
          static_cast<ssize_t>(input.size());
  while (ok && !state.responded && !state.abandoned) {
    // Each call returns one frame, already reported sent: once the response's
    // last frame is written, nothing after it is.
    for (;;) {
      const uint8_t *data = nullptr;
      ssize_t length = nghttp2_session_mem_send(session, &data);
      if (length <= 0) {
        ok = length == 0;
        break;
      }
      if (!lupine_socket_send_all(fd, data, static_cast<size_t>(length))) {
        ok = false;
        break;
      }
      if (state.responded) {
        break;
      }
    }
    if (!ok || state.responded || state.abandoned) {
      break;
    }
    ok = nghttp2_session_want_read(session) != 0 && read_frame(fd, &input) &&
         nghttp2_session_mem_recv(session, input.data(), input.size()) ==
             static_cast<ssize_t>(input.size());
  }
  nghttp2_session_del(session);
  if (!ok) {
    return -1;
  }
  if (state.abandoned) {
    return 1;
  }
  LUPINE_LOG_DEBUG("Answered a bootstrap " << state.method << " " << state.path
                                           << " with " << state.status);
  return await_start_over(fd);
}

bool lupine_bootstrap_fetch(conn_t *conn, const std::string &authority,
                            const std::string &path,
                            const lupine_bootstrap_headers &headers,
                            lupine_bootstrap_response *response) {
  *response = {};
  fetch_state state;
  state.response = response;
  nghttp2_session_callbacks *callbacks = nullptr;
  if (nghttp2_session_callbacks_new(&callbacks) != 0) {
    return false;
  }
  nghttp2_session_callbacks_set_on_header_callback(callbacks,
                                                   on_response_header);
  nghttp2_session_callbacks_set_on_data_chunk_recv_callback(callbacks,
                                                            on_response_data);
  nghttp2_session_callbacks_set_on_stream_close_callback(callbacks,
                                                         on_response_closed);
  nghttp2_session *session = nullptr;
  int created = nghttp2_session_client_new(&session, callbacks, &state);
  nghttp2_session_callbacks_del(callbacks);
  if (created != 0) {
    return false;
  }

  // Windows that never close, so the bundle arrives without window updates.
  const nghttp2_settings_entry settings[] = {
      {NGHTTP2_SETTINGS_ENABLE_PUSH, 0},
      {NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE, NGHTTP2_MAX_WINDOW_SIZE},
      {NGHTTP2_SETTINGS_MAX_FRAME_SIZE, 1 << 20},
      {LUPINE_H2_SETTINGS_BOOTSTRAP, 1},
  };
  lupine_bootstrap_headers request = {
      {":method", "GET"},
      {":scheme", conn->tls.session != nullptr ? "https" : "http"},
      {":authority", authority},
      {":path", path},
  };
  request.insert(request.end(), headers.begin(), headers.end());
  std::vector<nghttp2_nv> fields = nv(request);
  bool ok =
      nghttp2_submit_settings(session, NGHTTP2_FLAG_NONE, settings,
                              sizeof(settings) / sizeof(settings[0])) == 0 &&
      nghttp2_session_set_local_window_size(session, NGHTTP2_FLAG_NONE, 0,
                                            NGHTTP2_MAX_WINDOW_SIZE) == 0;
  if (ok) {
    state.stream = nghttp2_submit_request(session, nullptr, fields.data(),
                                          fields.size(), nullptr, nullptr);
    ok = state.stream > 0;
  }

  lupine_socket_set_timeout(conn->connfd, kExchangeSeconds);
  std::vector<unsigned char> buffer(64 * 1024);
  std::vector<unsigned char> output;
  while (ok) {
    // Every frame nghttp2 has ready, in one write.
    output.clear();
    for (;;) {
      const uint8_t *data = nullptr;
      ssize_t length = nghttp2_session_mem_send(session, &data);
      if (length <= 0) {
        ok = length == 0;
        break;
      }
      output.insert(output.end(), data, data + length);
    }
    if (ok && !output.empty()) {
      ok = lupine_conn_write_all(conn, output.data(), output.size());
    }
    // The server sends nothing after the response, so this reads nothing past
    // it.
    if (!ok || state.closed) {
      break;
    }
    long received = lupine_conn_read(conn, buffer.data(), buffer.size());
    ok = received > 0 &&
         nghttp2_session_mem_recv(session, buffer.data(),
                                  static_cast<size_t>(received)) == received;
  }
  lupine_socket_set_timeout(conn->connfd, 0);
  nghttp2_session_del(session);
  return ok && state.closed && state.error == 0 && response->status > 0;
}

long lupine_conn_read(conn_t *conn, void *buffer, size_t size) {
  if (conn->tls.session != nullptr) {
    for (;;) {
      long received = conn->tls.read(conn->tls.session, buffer, size);
      if (received != LUPINE_IO_WANT_READ && received != LUPINE_IO_WANT_WRITE) {
        return received;
      }
      if (lupine_socket_wait(conn->connfd, received == LUPINE_IO_WANT_WRITE,
                             kExchangeSeconds * 1000) <= 0) {
        return LUPINE_IO_FAILED;
      }
    }
  }
  ssize_t received;
  do {
    received = lupine_socket_recv(conn->connfd, buffer, size);
  } while (received < 0 && lupine_socket_error_is_intr());
  return received;
}

bool lupine_conn_write_all(conn_t *conn, const void *data, size_t size) {
  if (conn->tls.session == nullptr) {
    return lupine_socket_send_all(conn->connfd, data, size);
  }
  const auto *next = static_cast<const unsigned char *>(data);
  while (size > 0) {
    long sent = conn->tls.write(conn->tls.session, next, size);
    if (sent == LUPINE_IO_WANT_READ || sent == LUPINE_IO_WANT_WRITE) {
      // Retried with the same data and size, as TLS requires.
      if (lupine_socket_wait(conn->connfd, sent == LUPINE_IO_WANT_WRITE,
                             kExchangeSeconds * 1000) <= 0) {
        return false;
      }
      continue;
    }
    if (sent <= 0) {
      return false;
    }
    next += sent;
    size -= static_cast<size_t>(sent);
  }
  return true;
}

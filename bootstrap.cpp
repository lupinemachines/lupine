// Both ends of the bootstrap connection (bootstrap.h). The server's end is a
// small HTTP/2 responder rather than an nghttp2 session, so that after its one
// response it provably sends nothing more, and it reads the client's frames
// one at a time, so that it never consumes the fresh preface the RPC session
// reads. The client's end, which a client loader runs, is an nghttp2 session.

#include "bootstrap.h"

#include "client_bundle.h"
#include "lupine_log.h"

#include <nghttp2/nghttp2.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

#ifndef _WIN32
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif

namespace {

constexpr char kPreface[] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
constexpr size_t kPrefaceLength = sizeof(kPreface) - 1;
constexpr size_t kFrameHeaderLength = 9;
// The server never raises SETTINGS_MAX_FRAME_SIZE, so no frame it receives is
// longer, and every frame's first byte is zero: a fresh preface, which starts
// with 'P', is told apart from the frames before it by its first byte.
constexpr size_t kMaxFrameLength = 16384;
constexpr uint32_t kDefaultWindow = 65535;
constexpr uint32_t kMaxWindow = 0x7fffffff;
constexpr size_t kMaxHeaderBlock = 64 * 1024;
constexpr size_t kMaxBody = size_t{1} << 30;
// For each read or write of the request and response.
constexpr int kExchangeSeconds = 30;
// For the client to be loaded, which first unpacks and verifies its bundle.
constexpr int kStartOverSeconds = 120;

constexpr uint8_t kData = 0x0;
constexpr uint8_t kHeaders = 0x1;
constexpr uint8_t kRstStream = 0x3;
constexpr uint8_t kSettings = 0x4;
constexpr uint8_t kPushPromise = 0x5;
constexpr uint8_t kPing = 0x6;
constexpr uint8_t kGoaway = 0x7;
constexpr uint8_t kWindowUpdate = 0x8;
constexpr uint8_t kContinuation = 0x9;
constexpr uint8_t kEndStream = 0x1; // DATA and HEADERS
constexpr uint8_t kAck = 0x1;       // SETTINGS and PING
constexpr uint8_t kEndHeaders = 0x4;
constexpr uint8_t kPadded = 0x8;
constexpr uint8_t kPriority = 0x20;

uint16_t be16(const unsigned char *p) {
  return static_cast<uint16_t>(p[0] << 8 | p[1]);
}

uint32_t be24(const unsigned char *p) {
  return static_cast<uint32_t>(p[0]) << 16 | static_cast<uint32_t>(p[1]) << 8 |
         p[2];
}

uint32_t be32(const unsigned char *p) {
  return static_cast<uint32_t>(p[0]) << 24 | be24(p + 1);
}

// Read and write deadlines for the socket, or none for 0.
void set_timeout(lupine_socket_t fd, int seconds) {
#ifdef _WIN32
  DWORD timeout = static_cast<DWORD>(seconds) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO,
             reinterpret_cast<const char *>(&timeout), sizeof(timeout));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO,
             reinterpret_cast<const char *>(&timeout), sizeof(timeout));
#else
  timeval timeout = {seconds, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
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

bool send_all(lupine_socket_t fd, const unsigned char *data, size_t size) {
  while (size > 0) {
    struct iovec chunk = {const_cast<unsigned char *>(data), size};
    ssize_t sent = lupine_socket_sendv(fd, &chunk, 1);
    if (sent < 0 && lupine_socket_error_is_intr()) {
      continue;
    }
    if (sent <= 0) {
      return false;
    }
    data += sent;
    size -= static_cast<size_t>(sent);
  }
  return true;
}

void frame_header(unsigned char *header, size_t length, uint8_t type,
                  uint8_t flags, uint32_t stream) {
  header[0] = static_cast<unsigned char>(length >> 16);
  header[1] = static_cast<unsigned char>(length >> 8);
  header[2] = static_cast<unsigned char>(length);
  header[3] = type;
  header[4] = flags;
  header[5] = static_cast<unsigned char>(stream >> 24);
  header[6] = static_cast<unsigned char>(stream >> 16);
  header[7] = static_cast<unsigned char>(stream >> 8);
  header[8] = static_cast<unsigned char>(stream);
}

bool send_frame(lupine_socket_t fd, uint8_t type, uint8_t flags,
                uint32_t stream, const unsigned char *payload, size_t length) {
  std::vector<unsigned char> frame(kFrameHeaderLength + length);
  frame_header(frame.data(), length, type, flags, stream);
  if (length > 0) {
    memcpy(frame.data() + kFrameHeaderLength, payload, length);
  }
  return send_all(fd, frame.data(), frame.size());
}

struct frame {
  uint8_t type = 0;
  uint8_t flags = 0;
  uint32_t stream = 0;
  std::vector<unsigned char> payload;
};

bool read_frame(lupine_socket_t fd, frame *out) {
  unsigned char header[kFrameHeaderLength];
  if (!read_exact(fd, header, sizeof(header))) {
    return false;
  }
  size_t length = be24(header);
  if (length > kMaxFrameLength) {
    return false;
  }
  out->type = header[3];
  out->flags = header[4];
  out->stream = be32(header + 5) & 0x7fffffff;
  out->payload.resize(length);
  return length == 0 || read_exact(fd, out->payload.data(), length);
}

// The server's view of the connection while it answers.
struct responder {
  lupine_socket_t fd = LUPINE_INVALID_SOCKET;
  int64_t connection_window = kDefaultWindow;
  int64_t stream_window = kDefaultWindow;
  uint32_t initial_window = kDefaultWindow;
  uint32_t max_frame = kMaxFrameLength;
  uint32_t stream = 0;
  // The client gave up: a GOAWAY, or an RST_STREAM of the request.
  bool abandoned = false;
};

// Applies a frame other than the request's: settings, window updates, pings,
// or the client giving up. False on a protocol error.
bool apply_control(responder &r, const frame &f) {
  switch (f.type) {
  case kSettings:
    if (f.stream != 0) {
      return false;
    }
    if ((f.flags & kAck) != 0) {
      return f.payload.empty();
    }
    if (f.payload.size() % 6 != 0) {
      return false;
    }
    for (size_t i = 0; i < f.payload.size(); i += 6) {
      uint16_t id = be16(&f.payload[i]);
      uint32_t value = be32(&f.payload[i + 2]);
      if (id == NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE) {
        if (value > kMaxWindow) {
          return false;
        }
        r.stream_window += static_cast<int64_t>(value) - r.initial_window;
        r.initial_window = value;
      } else if (id == NGHTTP2_SETTINGS_MAX_FRAME_SIZE) {
        if (value < kMaxFrameLength || value > 0xffffff) {
          return false;
        }
        r.max_frame = value;
      }
    }
    return send_frame(r.fd, kSettings, kAck, 0, nullptr, 0);
  case kWindowUpdate: {
    if (f.payload.size() != 4) {
      return false;
    }
    uint32_t increment = be32(f.payload.data()) & 0x7fffffff;
    if (increment == 0) {
      return false;
    }
    if (f.stream == 0) {
      r.connection_window += increment;
    } else if (f.stream == r.stream) {
      r.stream_window += increment;
    }
    return r.connection_window <= kMaxWindow && r.stream_window <= kMaxWindow;
  }
  case kPing:
    if (f.stream != 0 || f.payload.size() != 8) {
      return false;
    }
    return (f.flags & kAck) != 0 ||
           send_frame(r.fd, kPing, kAck, 0, f.payload.data(), 8);
  case kGoaway:
    r.abandoned = true;
    return true;
  case kRstStream:
    r.abandoned = r.abandoned || (r.stream != 0 && f.stream == r.stream);
    return true;
  case kData:
  case kHeaders:
  case kPushPromise:
  case kContinuation:
    return false;
  default:
    // PRIORITY, and frame types this end doesn't know.
    return true;
  }
}

// Reads the request's header block: one HEADERS frame and its CONTINUATION
// frames, with the client's other frames applied around them. Returns 1 with
// the block, 0 when the client gave up first, and -1 on a protocol error.
int read_request(responder &r, std::string *block) {
  for (;;) {
    frame f;
    if (!read_frame(r.fd, &f)) {
      return -1;
    }
    if (r.stream == 0 && f.type != kHeaders) {
      if (!apply_control(r, f)) {
        return -1;
      }
      if (r.abandoned) {
        return 0;
      }
      continue;
    }
    size_t offset = 0;
    size_t padding = 0;
    if (r.stream == 0) {
      // The request's HEADERS, whose END_STREAM says it has no body.
      if (f.stream == 0 || f.stream % 2 == 0 || (f.flags & kEndStream) == 0) {
        return -1;
      }
      r.stream = f.stream;
      if ((f.flags & kPadded) != 0) {
        if (f.payload.empty()) {
          return -1;
        }
        padding = f.payload[0];
        offset = 1;
      }
      if ((f.flags & kPriority) != 0) {
        offset += 5;
      }
    } else if (f.type != kContinuation || f.stream != r.stream) {
      // A header block continues in its stream's CONTINUATION frames only.
      return -1;
    }
    if (offset + padding > f.payload.size() ||
        block->size() + f.payload.size() > kMaxHeaderBlock) {
      return -1;
    }
    block->append(f.payload.begin() + offset, f.payload.end() - padding);
    if ((f.flags & kEndHeaders) != 0) {
      return 1;
    }
  }
}

bool decode_headers(const std::string &block,
                    lupine_bootstrap_headers *headers) {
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
      nghttp2_hd_inflate_end_headers(inflater);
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

bool encode_headers(const lupine_bootstrap_headers &headers,
                    std::vector<unsigned char> *block) {
  nghttp2_hd_deflater *deflater = nullptr;
  if (nghttp2_hd_deflate_new(&deflater, NGHTTP2_DEFAULT_HEADER_TABLE_SIZE) !=
      0) {
    return false;
  }
  std::vector<nghttp2_nv> fields;
  for (const auto &header : headers) {
    fields.push_back(
        {reinterpret_cast<uint8_t *>(const_cast<char *>(header.first.data())),
         reinterpret_cast<uint8_t *>(const_cast<char *>(header.second.data())),
         header.first.size(), header.second.size(), NGHTTP2_NV_FLAG_NONE});
  }
  block->resize(
      nghttp2_hd_deflate_bound(deflater, fields.data(), fields.size()));
  ssize_t length = nghttp2_hd_deflate_hd(deflater, block->data(), block->size(),
                                         fields.data(), fields.size());
  nghttp2_hd_deflate_del(deflater);
  if (length < 0) {
    return false;
  }
  block->resize(static_cast<size_t>(length));
  return true;
}

// Sends the bundle in DATA frames as the client's windows allow, reading its
// window updates whenever one is spent.
bool send_body(responder &r, const lupine_client_bundle_payload &bundle) {
  size_t chunk = 0;
  size_t offset = 0;
  uint64_t remaining = bundle.size;
  std::vector<unsigned char> data;
  while (remaining > 0) {
    while (r.connection_window <= 0 || r.stream_window <= 0) {
      frame f;
      if (!read_frame(r.fd, &f) || !apply_control(r, f) || r.abandoned) {
        return false;
      }
    }
    size_t length = static_cast<size_t>(std::min<uint64_t>(
        {remaining, r.max_frame, static_cast<uint64_t>(r.connection_window),
         static_cast<uint64_t>(r.stream_window)}));
    data.resize(kFrameHeaderLength + length);
    frame_header(data.data(), length, kData,
                 length == remaining ? kEndStream : 0, r.stream);
    for (size_t copied = 0; copied < length;) {
      const lupine_client_bundle_chunk &part = bundle.chunks[chunk];
      size_t take = std::min(length - copied, part.size - offset);
      memcpy(data.data() + kFrameHeaderLength + copied, part.data + offset,
             take);
      copied += take;
      offset += take;
      if (offset == part.size) {
        ++chunk;
        offset = 0;
      }
    }
    if (!send_all(r.fd, data.data(), data.size())) {
      return false;
    }
    r.connection_window -= static_cast<int64_t>(length);
    r.stream_window -= static_cast<int64_t>(length);
    remaining -= length;
  }
  return true;
}

// Once the response is sent: discards what the client sends until it starts
// the connection over, leaving its fresh preface unread.
int await_start_over(responder &r) {
  set_timeout(r.fd, kStartOverSeconds);
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(kStartOverSeconds);
  for (;;) {
    unsigned char next[kPrefaceLength];
    ssize_t received = peek_bytes(r.fd, next, sizeof(next));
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
        set_timeout(r.fd, 0);
        return 0;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    frame f;
    if (!read_frame(r.fd, &f)) {
      return -1;
    }
    if (f.type == kGoaway) {
      return 1;
    }
  }
}

struct fetch_state {
  int32_t stream = -1;
  int status = -1;
  lupine_bootstrap_headers *headers = nullptr;
  std::string *body = nullptr;
  bool closed = false;
  uint32_t error = 0;
};

int on_fetch_header(nghttp2_session *, const nghttp2_frame *frame,
                    const uint8_t *name, size_t name_length,
                    const uint8_t *value, size_t value_length, uint8_t,
                    void *user) {
  auto *state = static_cast<fetch_state *>(user);
  if (frame->hd.type != NGHTTP2_HEADERS ||
      frame->hd.stream_id != state->stream) {
    return 0;
  }
  std::string field(reinterpret_cast<const char *>(name), name_length);
  std::string text(reinterpret_cast<const char *>(value), value_length);
  if (field == ":status") {
    state->status = atoi(text.c_str());
  } else {
    state->headers->emplace_back(std::move(field), std::move(text));
  }
  return 0;
}

int on_fetch_data(nghttp2_session *, uint8_t, int32_t stream,
                  const uint8_t *data, size_t length, void *user) {
  auto *state = static_cast<fetch_state *>(user);
  if (stream != state->stream) {
    return 0;
  }
  if (state->body->size() + length > kMaxBody) {
    return NGHTTP2_ERR_CALLBACK_FAILURE;
  }
  state->body->append(reinterpret_cast<const char *>(data), length);
  return 0;
}

int on_fetch_close(nghttp2_session *, int32_t stream, uint32_t error,
                   void *user) {
  auto *state = static_cast<fetch_state *>(user);
  if (stream == state->stream) {
    state->closed = true;
    state->error = error;
  }
  return 0;
}

bool wait_socket(lupine_socket_t fd, bool writable) {
#ifdef _WIN32
  WSAPOLLFD descriptor = {};
  descriptor.fd = fd;
  descriptor.events = writable ? POLLWRNORM : POLLRDNORM;
  return WSAPoll(&descriptor, 1, kExchangeSeconds * 1000) > 0;
#else
  pollfd descriptor = {};
  descriptor.fd = fd;
  descriptor.events = writable ? POLLOUT : POLLIN;
  return poll(&descriptor, 1, kExchangeSeconds * 1000) > 0;
#endif
}

long conn_read(conn_t *conn, unsigned char *buffer, size_t size) {
  if (conn->tls.session != nullptr) {
    for (;;) {
      long received = conn->tls.read(conn->tls.session, buffer, size);
      if (received != LUPINE_IO_WANT_READ && received != LUPINE_IO_WANT_WRITE) {
        return received;
      }
      if (!wait_socket(conn->connfd, received == LUPINE_IO_WANT_WRITE)) {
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

bool conn_write_all(conn_t *conn, const unsigned char *data, size_t size) {
  while (size > 0) {
    long sent;
    if (conn->tls.session != nullptr) {
      sent = conn->tls.write(conn->tls.session, data, size);
      if (sent == LUPINE_IO_WANT_READ || sent == LUPINE_IO_WANT_WRITE) {
        // Retried with the same data and size, as TLS requires.
        if (!wait_socket(conn->connfd, sent == LUPINE_IO_WANT_WRITE)) {
          return false;
        }
        continue;
      }
    } else {
      struct iovec chunk = {const_cast<unsigned char *>(data), size};
      sent = lupine_socket_sendv(conn->connfd, &chunk, 1);
      if (sent < 0 && lupine_socket_error_is_intr()) {
        continue;
      }
    }
    if (sent <= 0) {
      return false;
    }
    data += sent;
    size -= static_cast<size_t>(sent);
  }
  return true;
}

} // namespace

int lupine_bootstrap_check(const unsigned char *data, size_t size) {
  if (size < kPrefaceLength + kFrameHeaderLength) {
    return -1;
  }
  const unsigned char *settings = data + kPrefaceLength;
  size_t length = be24(settings);
  if (settings[3] != kSettings || (settings[4] & kAck) != 0 ||
      (be32(settings + 5) & 0x7fffffff) != 0 || length % 6 != 0 ||
      length > kMaxFrameLength) {
    return 0;
  }
  if (size < kPrefaceLength + kFrameHeaderLength + length) {
    return -1;
  }
  for (size_t i = 0; i < length; i += 6) {
    const unsigned char *setting = settings + kFrameHeaderLength + i;
    if (be16(setting) == LUPINE_H2_SETTINGS_BOOTSTRAP &&
        be32(setting + 2) == 1) {
      return 1;
    }
  }
  return 0;
}

int lupine_bootstrap_serve(lupine_socket_t fd,
                           const rpc_http2_server_metadata *metadata) {
  set_timeout(fd, kExchangeSeconds);
  responder r;
  r.fd = fd;
  unsigned char preface[kPrefaceLength];
  std::string block;
  // The server's connection preface is an empty SETTINGS frame.
  if (!read_exact(fd, preface, sizeof(preface)) ||
      memcmp(preface, kPreface, kPrefaceLength) != 0 ||
      !send_frame(fd, kSettings, 0, 0, nullptr, 0)) {
    return -1;
  }
  int request = read_request(r, &block);
  lupine_bootstrap_headers fields;
  if (request <= 0) {
    return request == 0 ? 1 : -1;
  }
  if (!decode_headers(block, &fields)) {
    return -1;
  }
  std::string method, path, if_none_match;
  for (const auto &field : fields) {
    if (field.first == ":method") {
      method = field.second;
    } else if (field.first == ":path") {
      path = field.second;
    } else if (field.first == "if-none-match") {
      if_none_match = field.second;
    }
  }

  // As serve_client_bundle answers the same request over HTTP/1.1.
  bool head = method == "HEAD";
  std::string platform;
  const lupine_client_bundle_payload *bundle = nullptr;
  int status;
  lupine_bootstrap_headers response = {{":status", ""}};
  if (!head && method != "GET") {
    status = 405;
    response.emplace_back("allow", "GET, HEAD");
  } else if (!lupine_client_bundle_request_platform(path, &platform)) {
    status = 404;
  } else if ((bundle = lupine_client_bundle_lookup(
                  metadata == nullptr ? nullptr : metadata->client_bundles,
                  platform)) == nullptr) {
    status = 503;
  } else {
    response.emplace_back("etag", bundle->etag);
    response.emplace_back("content-digest", bundle->content_digest);
    response.emplace_back("cache-control", "no-cache");
    if (if_none_match == bundle->etag) {
      status = 304;
    } else {
      status = 200;
      response.emplace_back("content-type",
                            "application/vnd.lupine.client-bundle.v1+zip");
      response.emplace_back("content-length", std::to_string(bundle->size));
    }
  }
  response.front().second = std::to_string(status);
  if (metadata != nullptr && metadata->backend_version != nullptr &&
      metadata->backend_version[0] != '\0') {
    response.emplace_back("x-lupine-cuda-version", metadata->backend_version);
  }
  bool body = status == 200 && !head && bundle->size > 0;
  std::vector<unsigned char> encoded;
  if (!encode_headers(response, &encoded) || encoded.size() > r.max_frame ||
      !send_frame(fd, kHeaders, kEndHeaders | (body ? 0 : kEndStream), r.stream,
                  encoded.data(), encoded.size())) {
    return -1;
  }
  if (body && !send_body(r, *bundle)) {
    return r.abandoned ? 1 : -1;
  }
  LUPINE_LOG_DEBUG("Answered a bootstrap " << method << " " << path << " with "
                                           << status);
  return await_start_over(r);
}

bool lupine_bootstrap_fetch(conn_t *conn, const std::string &authority,
                            const std::string &path,
                            const lupine_bootstrap_headers &headers,
                            int *status, lupine_bootstrap_headers *response,
                            std::string *body) {
  fetch_state state;
  state.headers = response;
  state.body = body;
  response->clear();
  body->clear();
  *status = -1;

  nghttp2_session_callbacks *callbacks = nullptr;
  if (nghttp2_session_callbacks_new(&callbacks) != 0) {
    return false;
  }
  nghttp2_session_callbacks_set_on_header_callback(callbacks, on_fetch_header);
  nghttp2_session_callbacks_set_on_data_chunk_recv_callback(callbacks,
                                                            on_fetch_data);
  nghttp2_session_callbacks_set_on_stream_close_callback(callbacks,
                                                         on_fetch_close);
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
  std::vector<nghttp2_nv> fields;
  for (const auto &header : request) {
    fields.push_back(
        {reinterpret_cast<uint8_t *>(const_cast<char *>(header.first.data())),
         reinterpret_cast<uint8_t *>(const_cast<char *>(header.second.data())),
         header.first.size(), header.second.size(), NGHTTP2_NV_FLAG_NONE});
  }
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

  set_timeout(conn->connfd, kExchangeSeconds);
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
      ok = conn_write_all(conn, output.data(), output.size());
    }
    // Nothing more comes once the response ends: the server sends nothing
    // after it, so this reads nothing past it.
    if (!ok || state.closed) {
      break;
    }
    long received = conn_read(conn, buffer.data(), buffer.size());
    ok = received > 0 &&
         nghttp2_session_mem_recv(session, buffer.data(),
                                  static_cast<size_t>(received)) == received;
  }
  set_timeout(conn->connfd, 0);
  nghttp2_session_del(session);
  *status = state.status;
  return ok && state.closed && state.error == 0 && state.status > 0;
}

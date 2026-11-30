#pragma once

// The connection a client loader (client_loader.cpp) hands the client it
// loaded: the one it fetched that client on (bootstrap.h), still open to the
// server that served it, so that server serves the client's calls too. A
// loader and the client it loads come from different builds, so this is a
// fixed ABI: change it only by adding a _v2.

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// What a stream's read or write returns when it moved no bytes: retry once the
// socket is readable (WANT_READ) or writable (WANT_WRITE), or give up (FAILED).
#define LUPINE_IO_WANT_READ (-1)
#define LUPINE_IO_WANT_WRITE (-2)
#define LUPINE_IO_FAILED (-3)

struct lupine_client_connection_v1 {
  // The connected socket, which the client closes once it takes it.
  int fd;
  // The server the connection reaches, as the client names its first server:
  // LUPINE_SERVER's first entry, else its connection library's.
  const char *server;
  // The connection's TLS, which the loader's own TLS library runs: read and
  // write move bytes as SSL_read and SSL_write do, returning a count, 0 at the
  // end of the stream (read only), or a LUPINE_IO_ code; a write retried
  // after one passes the same data and size. The client never calls them
  // concurrently, and calls release, which frees the TLS but leaves the socket,
  // when it closes the connection. read is null for a plaintext connection.
  void *stream;
  long (*read)(void *stream, void *buffer, size_t size);
  long (*write)(void *stream, const void *data, size_t size);
  void (*release)(void *stream);
};

#if defined(__linux__)
// Implemented by a client: takes the connection for its first connection to
// that server, on which it starts an HTTP/2 connection with a fresh preface.
// Returns 0 once it owns the connection, else nonzero, and the caller keeps it.
__attribute__((visibility("default"))) int lupine_client_adopt_connection_v1(
    const struct lupine_client_connection_v1 *connection);
#endif

#ifdef __cplusplus
}
#endif

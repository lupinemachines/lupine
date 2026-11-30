#ifndef LUPINE_BOOTSTRAP_H
#define LUPINE_BOOTSTRAP_H

// The bootstrap connection: a client loader (client_loader.cpp) fetches its
// client with one HTTP/2 request on the connection that client then speaks RPC
// on, so the server that served the client serves its calls too. The loader's
// first SETTINGS frame sets LUPINE_H2_SETTINGS_BOOTSTRAP to 1. The server
// answers the connection's one request and then sends nothing more; the loader
// hands the connection to the client it loaded, which starts it over with a
// fresh connection preface, and the server discards whatever the loader sent
// in between. A gateway in front of the server routes the connection on its
// first request's headers, as it routes any other, and then splices it.

#include "lupine_platform.h"
#include "rpc.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// A private SETTINGS identifier: a peer that doesn't know it ignores it
// (RFC 9113 section 6.5.2).
constexpr uint16_t LUPINE_H2_SETTINGS_BOOTSTRAP = 0x4c42;

// From a connection's first bytes, which begin with the HTTP/2 client preface:
// 1 when the SETTINGS frame after it asks for a bootstrap connection, 0 when it
// doesn't (or the frame isn't a SETTINGS frame, which the RPC session then
// refuses), and -1 when that frame hasn't all arrived.
int lupine_bootstrap_check(const unsigned char *data, size_t size);

// Serves a bootstrap connection whose preface is still unread. Returns 0 when
// the connection starts over, with its fresh preface left unread for the RPC
// session, 1 when the client closed it instead, and -1 when it failed.
int lupine_bootstrap_serve(lupine_socket_t fd,
                           const rpc_http2_server_metadata *metadata);

using lupine_bootstrap_headers =
    std::vector<std::pair<std::string, std::string>>;

struct lupine_bootstrap_response {
  int status = -1;
  std::string etag;
  std::string body;
};

// Sends a bootstrap request, a GET of path with headers, on conn, which is
// connected and has carried nothing yet, and reads the response. Returns false
// when no complete response came. conn is then ready to start over with a
// fresh preface.
bool lupine_bootstrap_fetch(conn_t *conn, const std::string &authority,
                            const std::string &path,
                            const lupine_bootstrap_headers &headers,
                            lupine_bootstrap_response *response);

// A blocking read from, or write of all of data to, a connection, through its
// TLS when it has some. The read returns as recv does.
long lupine_conn_read(conn_t *conn, void *buffer, size_t size);
bool lupine_conn_write_all(conn_t *conn, const void *data, size_t size);

#endif

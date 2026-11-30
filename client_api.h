#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#ifndef _WIN32
// Implemented by a connection library, which owns the client's connections the
// way an embedding application owns the server's through
// lupine_server_serve_connection_v1. When LUPINE_CONNECTION_LIBRARY names one,
// the client calls this wherever it would dial a LUPINE_SERVER entry, passing
// the entry as written. The library dials, secures, authenticates, and places
// the connection however its server requires, and returns a connected stream
// socket that carries the client's HTTP/2 in plaintext, or -1. The client owns
// the returned socket, and asks again to reconnect.
__attribute__((visibility("default"))) int
lupine_client_connect_v1(const char *server);
#endif

#ifdef __cplusplus
}
#endif

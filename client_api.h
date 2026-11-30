#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#ifndef _WIN32
// Implemented by a connection library, which adds what a service in front of
// its servers needs to the client's connections, while the client still dials
// and secures them and speaks HTTP/2 on them. When LUPINE_CONNECTION_LIBRARY
// names one, the client calls this before each connection with the server it
// is for (a LUPINE_SERVER entry as written, or a redirect's Location), and the
// library adds headers with add. Once the connection is up, the client sends
// them in a CONNECT request, with the connection's x-lupine-workload-id, as
// Go's Transport sends a proxy the headers of GetProxyConnectHeader. On a 2xx
// response it speaks HTTP/2 on the connection, and it follows a 307 or 308 to
// its Location. Returns 0, or nonzero to fail the connection.
__attribute__((visibility("default"))) int lupine_client_connect_headers_v1(
    const char *server,
    void (*add)(void *request, const char *name, const char *value),
    void *request);
#endif

#ifdef __cplusplus
}
#endif

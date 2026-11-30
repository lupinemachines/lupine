#ifndef LUPINE_TRANSPORT_H
#define LUPINE_TRANSPORT_H

#include "bootstrap.h"
#include "rpc.h"

#include <string>

#if defined(__GNUC__) && !defined(_WIN32)
#define LUPINE_TRANSPORT_INTERNAL __attribute__((visibility("hidden")))
#else
#define LUPINE_TRANSPORT_INTERNAL
#endif

enum class lupine_client_dial_policy {
  single_attempt,
  bounded_retry,
};

struct lupine_client_endpoint {
  std::string host;
  std::string port;
  std::string label;
  bool tls = false;
  // The LUPINE_SERVER entry as written, the workload ID its connections
  // identify themselves with, and the LUPINE_CONNECTION_LIBRARY function that
  // gives their CONNECT headers (client_api.h), if one is set.
  std::string entry;
  std::string workload_id;
  int (*connect_headers)(const char *server,
                         void (*add)(void *, const char *, const char *),
                         void *request) = nullptr;
};

// Extra connections to one server for striping large transfers. Each carries
// one stream that the caller writes raw RPC frames to while holding mutex.
constexpr unsigned int LUPINE_BULK_CONNECTIONS_MAX = 8;
struct lupine_bulk_lanes {
  pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
  unsigned int count = 0;
  bool failed = false;
  conn_t *conn[LUPINE_BULK_CONNECTIONS_MAX] = {};
  int32_t stream[LUPINE_BULK_CONNECTIONS_MAX] = {};
};

struct lupine_client_transport_config {
  lupine_client_dial_policy dial_policy =
      lupine_client_dial_policy::bounded_retry;
  bool strict_endpoints = false;
  bool log_missing_server = false;
  void *(*dispatch)(void *conn) = nullptr;
  void (*connection_opened)(conn_t *conn) = nullptr;
  void (*connection_closed)(conn_t *conn) = nullptr;
  const char *connection_kind = nullptr;
  intptr_t w_offset = 0;
  void (*checkpoint_begin)() = nullptr;
  void (*checkpoint_end)() = nullptr;
};

// Each API shim links its own hidden copy of this transport, so one pool per
// linked image keeps CUDA, NVML, and HIP state isolated without instance
// plumbing at every call site.
LUPINE_TRANSPORT_INTERNAL int
lupine_client_transport_open(const lupine_client_transport_config &config,
                             const char *servers = nullptr);
// The server the client connects to first, with the connection library's
// header function and the workload ID: LUPINE_SERVER's first entry, else the
// connection library's. False when there is none.
LUPINE_TRANSPORT_INTERNAL bool
lupine_client_transport_first_endpoint(lupine_client_endpoint *endpoint);
// Sends a client loader's bootstrap request (bootstrap.h), a GET of path with
// headers, to endpoint, on a connection dialed as the client dials it: through
// the connection library's CONNECT when one is set, naming the workload ID.
// False when no response came. After one, the connection stays open in
// connection, for the client the loader loads to adopt; its server is
// endpoint's entry, so endpoint must outlive it.
LUPINE_TRANSPORT_INTERNAL bool
lupine_client_transport_bootstrap(const lupine_client_endpoint &endpoint,
                                  const std::string &path,
                                  const lupine_bootstrap_headers &headers,
                                  lupine_bootstrap_response *response,
                                  lupine_client_connection_v1 *connection);
// Closes a connection lupine_client_transport_bootstrap left open.
LUPINE_TRANSPORT_INTERNAL void lupine_client_transport_close_bootstrap(
    lupine_client_connection_v1 *connection);
LUPINE_TRANSPORT_INTERNAL void lupine_client_transport_close();
LUPINE_TRANSPORT_INTERNAL void
lupine_client_transport_close_connection(conn_t *conn);
LUPINE_TRANSPORT_INTERNAL void
lupine_client_transport_shutdown_bulk(conn_t *conn);
LUPINE_TRANSPORT_INTERNAL unsigned int lupine_client_transport_size();
LUPINE_TRANSPORT_INTERNAL conn_t *
lupine_client_transport_connection(unsigned int index);
LUPINE_TRANSPORT_INTERNAL const lupine_client_endpoint *
lupine_client_transport_endpoint(unsigned int index);
LUPINE_TRANSPORT_INTERNAL void
lupine_client_transport_retire_lane(uint64_t lane_id);
// The bulk lanes for a connection's server, dialed on first use. Null when the
// server does not route bulk connections, LUPINE_BULK_CONNECTIONS is 0, the
// endpoint uses TLS, or a lane has failed.
LUPINE_TRANSPORT_INTERNAL lupine_bulk_lanes *
lupine_client_transport_bulk_lanes(conn_t *conn);

#undef LUPINE_TRANSPORT_INTERNAL

#endif

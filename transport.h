#ifndef LUPINE_TRANSPORT_H
#define LUPINE_TRANSPORT_H

#include "rpc.h"

#include <string>
#include <vector>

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
// one stream that the caller writes raw RPC frames to while holding mutex, or,
// with a server that accepts raw bulk connections, is a raw socket (fd).
constexpr unsigned int LUPINE_BULK_CONNECTIONS_MAX = 64;
struct lupine_bulk_crew;
struct lupine_bulk_lanes {
  pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
  unsigned int count = 0;
  bool failed = false;
  bool raw = false;
  bool tunneled = false;
  bool extended() const { return raw || tunneled; }
  conn_t *conn[LUPINE_BULK_CONNECTIONS_MAX] = {};
  int32_t stream[LUPINE_BULK_CONNECTIONS_MAX] = {};
  lupine_socket_t fd[LUPINE_BULK_CONNECTIONS_MAX] = {};
  // The raw connection the device-to-host push receiver reads on.
  lupine_socket_t push_fd = LUPINE_INVALID_SOCKET;
  lupine_bulk_crew *crew = nullptr;
};

// Runs work(lane) once for each of the first `used` lanes at the same time,
// lane 0 on the caller and the rest on threads kept for the lanes, and returns
// when all are done. The caller holds lanes->mutex.
LUPINE_TRANSPORT_INTERNAL void
lupine_bulk_lanes_run(lupine_bulk_lanes *lanes, unsigned used,
                      void (*work)(void *, unsigned), void *context);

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
LUPINE_TRANSPORT_INTERNAL void lupine_client_transport_close();
LUPINE_TRANSPORT_INTERNAL void
lupine_client_transport_close_connection(conn_t *conn);
LUPINE_TRANSPORT_INTERNAL void
lupine_client_transport_shutdown_bulk(conn_t *conn);
// Marks `lanes` failed (caller holds lanes->mutex), updating the observable
// bulk-lane health summary and bumping the transport state generation.
LUPINE_TRANSPORT_INTERNAL void
lupine_client_transport_note_bulk_failed(lupine_bulk_lanes *lanes);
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
// True while the shared-host channel opened at connection time is up.
LUPINE_TRANSPORT_INTERNAL bool
lupine_client_transport_shared_host(conn_t *conn);
// The memfd behind the server's page-locked allocation at `address`, or -1.
LUPINE_TRANSPORT_INTERNAL int
lupine_client_transport_shared_host_fd(conn_t *conn, uintptr_t address,
                                       size_t bytes);

// Point-in-time snapshot of one configured server in the transport pool.
// Holds pure value fields (no raw conn_t* pointers) captured under the
// transport mutex; conn_index is -1 for endpoints that failed to dial.
struct lupine_client_server_snapshot {
  unsigned int index = 0; // 0-based configured server order
  int conn_index = -1;    // Active connection slot, or -1 if dial failed
  lupine_client_endpoint endpoint;
  bool closed = true;
  bool tls_enabled = false;
  std::string tls_version;
  bool shm_lanes_attached = false;
  bool hairpin = false;
  bool shared_host_active = false;
  bool bulk_failed = false;
  bool bulk_raw = false;
  bool bulk_tunneled = false;
  unsigned int bulk_lane_count = 0;
  size_t va_arena_bytes = 0;
  rpc_http2_connection_info h2;
};

// Monotonic counter incremented when the transport fleet opens or closes.
LUPINE_TRANSPORT_INTERNAL uint64_t lupine_client_transport_open_generation();
// Monotonic counter incremented after fleet open, close, connection drop, or
// bulk-lane failure transitions are published.
LUPINE_TRANSPORT_INTERNAL uint64_t lupine_client_transport_state_generation();
// Captures a consistent snapshot of all configured servers (including endpoints
// that failed to dial under non-strict open).
LUPINE_TRANSPORT_INTERNAL std::vector<lupine_client_server_snapshot>
lupine_client_transport_snapshot_servers();
// Pins an active connection slot against concurrent teardown while a caller
// runs a metadata probe. Release every non-null return with unpin.
LUPINE_TRANSPORT_INTERNAL conn_t *
lupine_client_transport_pin_connection(unsigned int conn_index);
LUPINE_TRANSPORT_INTERNAL void lupine_client_transport_unpin_connection();

#undef LUPINE_TRANSPORT_INTERNAL

#endif

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define LUPINE_CLIENT_API
#else
#define LUPINE_CLIENT_API __attribute__((visibility("default")))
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
LUPINE_CLIENT_API int lupine_client_connect_headers_v1(
    const char *server,
    void (*add)(void *request, const char *name, const char *value),
    void *request);

// Optionally implemented by a connection library: the servers the client
// connects to when LUPINE_SERVER isn't set, as LUPINE_SERVER would name them.
// The string must stay valid while the library is loaded.
LUPINE_CLIENT_API const char *lupine_client_servers_v1(void);
#endif

// ============================================================================
// Session topology, negotiated capabilities, and server health API (v1)
//
// Snapshot semantics:
//   Each call to lupine_session_info_capture_v1() returns an immutable,
//   point-in-time snapshot of the process's virtual device topology,
//   negotiated server capabilities, and coarse connection/drain health.
//   The snapshot never mutates after capture. Call capture again after a
//   reconnect, drain, or topology change and compare `generation` to detect
//   updates. Release every returned snapshot with lupine_session_info_free_v1().
//
// Security / sanitization:
//   Sensitive infrastructure details — including auth tokens, URL userinfo
//   credentials, query/fragment parameters, bulk session tokens, tunnel
//   tokens, internal shared-memory socket paths, workload IDs, redirect
//   targets, and raw virtual-address arena pointers — are intentionally
//   omitted from snapshots.
// ============================================================================

#define LUPINE_SESSION_INFO_ABI_VERSION_1 1u

// Locality of a server or virtual device relative to the client process.
typedef enum lupine_locality_v1 {
  LUPINE_LOCALITY_UNKNOWN = 0,
  LUPINE_LOCALITY_LOCAL = 1,      // Local native GPU (no Lupine RPC)
  LUPINE_LOCALITY_SAME_HOST = 2,  // Same host via shared memory / local IPC
  LUPINE_LOCALITY_REMOTE = 3,     // Remote server over network
} lupine_locality_v1;

// Coarse health state of a server connection or overall session.
typedef enum lupine_health_state_v1 {
  LUPINE_HEALTH_UNKNOWN = 0,
  LUPINE_HEALTH_HEALTHY = 1,
  LUPINE_HEALTH_DEGRADED = 2,
  LUPINE_HEALTH_DRAINING = 3,
  LUPINE_HEALTH_DISCONNECTED = 4,
} lupine_health_state_v1;

// Coarse drain / checkpoint handoff state of a server connection.
typedef enum lupine_drain_state_v1 {
  LUPINE_DRAIN_NONE = 0,
  LUPINE_DRAIN_DRAINING = 1,
  LUPINE_DRAIN_CLOSED = 2,
} lupine_drain_state_v1;

// Negotiated protocol capability flags (bitmask in server.capabilities).
enum lupine_capability_flags_v1 {
  LUPINE_CAP_TLS = 1ULL << 0,
  LUPINE_CAP_ZSTD = 1ULL << 1,
  LUPINE_CAP_IDENTITY_ENCODING = 1ULL << 2,
  LUPINE_CAP_VA_ARENA = 1ULL << 3,
  LUPINE_CAP_CONCURRENT_MANAGED_ACCESS = 1ULL << 4,
  LUPINE_CAP_SHM_LANES = 1ULL << 5,
  LUPINE_CAP_SHARED_HOST_MEMORY = 1ULL << 6,
  LUPINE_CAP_BULK_LANES = 1ULL << 7,
  LUPINE_CAP_RAW_BULK = 1ULL << 8,
  LUPINE_CAP_TUNNELED_BULK = 1ULL << 9,
  LUPINE_CAP_CHECKPOINT_HANDOFF = 1ULL << 10,
};

// Flags passed to lupine_session_info_capture_v1().
enum lupine_session_info_flags_v1 {
  // Default: lazily initializes connections and device table (matching CUDA).
  LUPINE_SESSION_INFO_DEFAULT = 0u,
  // Inspect only already-open state without dialing new server connections.
  LUPINE_SESSION_INFO_NO_CONNECT = 1u << 0,
};

typedef struct lupine_server_info_v1 {
  uint32_t struct_size;
  uint32_t index;               // 0-based logical server index
  const char *label;            // Sanitized endpoint label (host or host:port)
  const char *host;             // Sanitized host/IP (no userinfo/credentials)
  uint16_t port;                // TCP port
  uint8_t connected;            // 1 if transport is open (healthy/degraded/draining)
  uint8_t tls_enabled;          // 1 if TLS is active on this connection
  uint32_t locality;            // lupine_locality_v1 (SAME_HOST or REMOTE)
  const char *tls_version;      // Negotiated TLS version (e.g. "TLSv1.3") or ""
  const char *protocol;         // Transport protocol ("http2", "shm+http2")
  const char *content_encoding; // Negotiated HTTP/2 coding ("zstd" / "identity")
  const char *backend_version;  // Server backend/CUDA version header or ""
  int32_t driver_version;       // Server CUDA driver version (e.g. 13000) or 0
  int32_t http_status;          // Last HTTP/2 handshake status (e.g. 200) or 0
  uint32_t health;              // lupine_health_state_v1
  uint32_t drain_state;         // lupine_drain_state_v1
  uint32_t device_count;        // Visible virtual devices routed to this server
  uint32_t bulk_lane_count;     // Currently active bulk lanes (0 if not dialed)
  uint64_t capabilities;        // Bitmask of lupine_capability_flags_v1
  uint64_t va_arena_bytes;      // Negotiated VA arena size in bytes (0 if none)
} lupine_server_info_v1;

typedef struct lupine_device_info_v1 {
  uint32_t struct_size;
  uint32_t virtual_index;           // Virtual CUDA ordinal (0..device_count-1)
  int32_t server_index;             // Index into servers[], or -1 if local GPU
  int32_t backend_device_index;     // Device ordinal on owning server or local GPU
  uint32_t locality;                // lupine_locality_v1 (LOCAL/SAME_HOST/REMOTE)
  int32_t compute_capability_major; // CUDA SM major version, or 0 if unavailable
  int32_t compute_capability_minor; // CUDA SM minor version, or 0 if unavailable
  uint32_t reserved0;
  uint64_t total_memory_bytes;      // Total GPU memory in bytes
  const char *name;                 // GPU model name (e.g. "NVIDIA GeForce RTX 4090")
  const char *uuid;                 // Canonical UUID ("GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx")
  const char *pci_bus_id;           // PCI bus ID (e.g. "0000:01:00.0") or ""
  const char *server_label;         // Owning server sanitized label, or "local"
} lupine_device_info_v1;

typedef struct lupine_session_info_v1 {
  uint32_t struct_size;
  uint32_t abi_version;             // LUPINE_SESSION_INFO_ABI_VERSION_1
  uint64_t generation;              // Monotonic topology/connection generation
  int64_t captured_at_unix_ms;      // UTC Unix timestamp (ms) of snapshot capture
  uint32_t health;                  // Coarse overall lupine_health_state_v1
  uint8_t local_cuda_available;     // 1 if local native CUDA driver is available
  uint8_t visible_devices_filtered; // 1 if CUDA_VISIBLE_DEVICES is set
  uint8_t devices_span_routes;      // 1 if visible devices span multiple routes
  uint8_t reserved0;
  const char *snapshot_semantics;   // "point_in_time_snapshot"
  uint32_t server_count;
  uint32_t device_count;
  const lupine_server_info_v1 *servers;
  const lupine_device_info_v1 *devices;
} lupine_session_info_v1;

// Captures a point-in-time snapshot of the Lupine session topology, negotiated
// server capabilities, and coarse health/drain state.
// Returns 0 on success and populates *out_info (must be freed via
// lupine_session_info_free_v1). Returns a negative error code on invalid
// arguments (-EINVAL) or allocation failure (-ENOMEM).
LUPINE_CLIENT_API int
lupine_session_info_capture_v1(uint32_t flags,
                               lupine_session_info_v1 **out_info);

// Frees a snapshot returned by lupine_session_info_capture_v1(). Safe on NULL.
LUPINE_CLIENT_API void lupine_session_info_free_v1(lupine_session_info_v1 *info);

#ifdef __cplusplus
}
#endif

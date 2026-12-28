#ifndef LUPINE_SHM_LANES_H
#define LUPINE_SHM_LANES_H

#include <cstddef>
#include <cstdint>

struct conn_t;
struct rpc_write_cursor;

// RPC lanes to a server on the same host, as byte rings in shared memory.

// Stream ids at or above this name a slot; HTTP/2 never gets this far.
constexpr int32_t LUPINE_SHM_LANE_STREAM_BASE = 0x7f000000;
// Page-locked allocations are page-aligned, so this names nothing else.
constexpr uintptr_t LUPINE_SHM_LANES_ADDRESS = 1;

inline bool lupine_shm_lane_stream(int32_t stream_id) {
  return stream_id >= LUPINE_SHM_LANE_STREAM_BASE;
}

size_t lupine_shm_lanes_region_bytes();

// Server: a memfd of a fresh region for the client, or -1.
int lupine_shm_lanes_server_create(conn_t *conn);
// Server: offers the lanes the client opens to rpc_http2_accept_stream.
void lupine_shm_lanes_serve(conn_t *conn);
// Client: maps the server's region; the fd stays the caller's.
bool lupine_shm_lanes_client_attach(conn_t *conn, int fd, size_t bytes);
// Fails every wait on the region, at both ends.
void lupine_shm_lanes_wake(conn_t *conn);
// Wakes and stops offering lanes; the region stays mapped.
void lupine_shm_lanes_stop(conn_t *conn);
// Once nothing, the transport's threads included, uses the lanes.
void lupine_shm_lanes_destroy(conn_t *conn);

// Client: the lane's slot stream, or -1 for HTTP/2; fixed, as its server
// thread holds the lane's current context.
int32_t lupine_shm_lane_for(conn_t *conn, uint64_t lane_id);
// Client: ends the lane's slot stream once what it sent is in the ring.
void lupine_shm_lane_terminate(conn_t *conn, uint64_t lane_id);

// As rpc_http2_read_stream and rpc_http2_write_stream.
int lupine_shm_lane_read(conn_t *conn, int32_t stream_id, void *data,
                         size_t size, size_t *ahead);
int lupine_shm_lane_write(conn_t *conn, int32_t stream_id,
                          rpc_write_cursor *cursors, size_t count);
// Server: ends the answer stream and frees the slot for reuse.
int lupine_shm_lane_end(conn_t *conn, int32_t stream_id);
// Server: rejects the lane (e.g. quota exceeded) and frees the slot for reuse.
int lupine_shm_lane_reject(conn_t *conn, int32_t stream_id);

#endif

#ifndef LUPINE_CUDA_SERVER_H
#define LUPINE_CUDA_SERVER_H

#include "rpc.h"
#include "rpc_server.h"

bool lupine_server_initialize_connection(conn_t *conn);
void lupine_server_cleanup_connection(conn_t *conn);
void lupine_server_cleanup_identity_allocations(conn_t *conn);
RequestHandler lupine_cuda_quota_handler_lookup(int op);
bool lupine_cuda_op_exempt_from_request_quota(int op);
void lupine_cuda_note_async_quota_error(conn_t *conn);
// Fails every copy still waiting for chunks: a lost bulk connection can never
// deliver them.
void lupine_server_bulk_connection_lost();
void lupine_server_tunnel_ready();
// Serves a raw bulk connection (LUPINE_BULK_RAW_PREAMBLE_MAGIC) until it ends.
void lupine_server_serve_raw_bulk(int fd);
// Waits until the device-to-host deliveries already numbered have been sent,
// so a handoff does not park them.
void lupine_dtoh_drain(conn_t *conn);
// Wakes every wait on the connection's deliveries once it is shut down.
void lupine_dtoh_wake(conn_t *conn);
void lupine_server_cleanup_log_callbacks(conn_t *conn);

#endif

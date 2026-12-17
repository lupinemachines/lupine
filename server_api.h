#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __linux__
// Run one connection in the caller's isolated worker process. Owns the
// connected stream socket and returns 0 after clean disconnect, nonzero on
// failure. The caller manages listening, process isolation, and
// checkpoint/restore. For non-checkpointed sessions the caller can set
// LUPINE_SERVER_BULK_FD to a private SOCK_SEQPACKET descriptor. Queue a random
// 32-character hex token before entry. Its packet may carry a listening
// AF_UNIX SOCK_SEQPACKET fd via SCM_RIGHTS for shared memory. Bind it as
// shm-<32 lowercase hex digits> in a private session directory exposed to
// the client read-only at /var/lib/lupine-shm. The supervisor unlinks the
// socket. Deliver each authenticated HTTP/2 lane for this session and token as
// a one-byte packet with a connected fd via SCM_RIGHTS, including the original
// HTTP/2 opening frames on the stream. The worker owns the fds.
__attribute__((visibility("default"))) int
lupine_server_serve_connection_v1(int connected_fd);
#endif

#ifdef __cplusplus
}
#endif

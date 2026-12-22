#ifndef LUPINE_RELAY_H
#define LUPINE_RELAY_H

#include <cstdint>

// The private requests between a client and two servers on one host that copy
// to each other through a file both map; see cuda_server_relay.cpp.

#define LUPINE_RELAY_NAME_BYTES 32

struct lupine_relay_open_request {
  void *context;
  // Random hex digits the client picks for the file.
  char name[LUPINE_RELAY_NAME_BYTES + 1];
  // The source creates the file. The destination only finds it when the two
  // share a host.
  uint8_t source;
};
struct lupine_relay_open_response {
  uint64_t handle;
  int32_t result;
};
struct lupine_relay_copy_request {
  uint64_t handle;
  uint64_t pointer;
  uint64_t bytes;
  // Null for the relay's own.
  void *stream;
  // Whether the caller's stream is the source's.
  uint8_t source_leads;
};

#endif

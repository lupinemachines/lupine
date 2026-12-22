#ifndef LUPINE_RELAY_H
#define LUPINE_RELAY_H

#include <cstdint>

// The private requests between a client and two servers on one host that copy
// to each other through memory both map; see cuda_server_relay.cpp.

#define LUPINE_RELAY_NAME_BYTES 32

// Taken in this order, which only works when the servers share a host.
enum lupine_relay_step : uint8_t {
  // The destination waits under the name,
  LUPINE_RELAY_LISTEN,
  // the source sends its memory there,
  LUPINE_RELAY_OFFER,
  // and the destination takes it, or stops waiting.
  LUPINE_RELAY_JOIN,
};

struct lupine_relay_open_request {
  void *context;
  // Random hex digits the client picks.
  char name[LUPINE_RELAY_NAME_BYTES + 1];
  uint8_t step;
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

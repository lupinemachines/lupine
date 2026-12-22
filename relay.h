#ifndef LUPINE_RELAY_H
#define LUPINE_RELAY_H

#include <cstdint>

// The private requests between a client and two servers on one host that copy
// to each other through memory both map; see cuda_server_relay.cpp.

#define LUPINE_RELAY_NAME_BYTES 32

// Opening takes the first three in order, and works only on one host.
enum lupine_relay_step : uint8_t {
  // The destination waits under the name,
  LUPINE_RELAY_LISTEN,
  // the source sends its memory there,
  LUPINE_RELAY_OFFER,
  // and the destination takes it, or stops waiting.
  LUPINE_RELAY_JOIN,
  // Succeeds once the source has finished every copy.
  LUPINE_RELAY_REUSE,
};

struct lupine_relay_open_request {
  void *context;
  // The ring to reuse.
  uint64_t handle;
  // What the source's memory is known by on that host, for the destination to
  // take nothing else.
  uint64_t memory;
  // Random hex digits the client picks.
  char name[LUPINE_RELAY_NAME_BYTES + 1];
  lupine_relay_step step;
  // Whether callers' streams are the source's.
  bool source_leads;
};
struct lupine_relay_open_response {
  uint64_t handle;
  uint64_t memory;
  int32_t result;
};
struct lupine_relay_copy_request {
  uint64_t handle;
  uint64_t pointer;
  uint64_t bytes;
  // Null for the relay's own.
  void *stream;
};

#endif

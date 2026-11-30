// The LUPINE_CONNECTION_LIBRARY transport_test loads: it gives every
// connection a credential header, unless LUPINE_TEST_DECLINE is set, and a
// workload ID, and records the servers it was asked about.
#include "client_api.h"

#include <stdlib.h>
#include <string>

static std::string requested;

extern "C" __attribute__((visibility("default"))) const char *
transport_test_requested() {
  return requested.c_str();
}

int lupine_client_connect_headers_v1(const char *server,
                                     void (*add)(void *request,
                                                 const char *name,
                                                 const char *value),
                                     void *request) {
  requested += server;
  requested += ";";
  if (getenv("LUPINE_TEST_DECLINE") != nullptr) {
    return 1;
  }
  add(request, "Proxy-Authorization", "Bearer token-1");
  add(request, "Bad\r\nHeader", "dropped");
  return 0;
}

const char *lupine_client_workload_id_v1(void) {
  return "workload-from-library";
}

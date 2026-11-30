// The LUPINE_CONNECTION_LIBRARY transport_test loads: it gives every
// connection a credential header, unless LUPINE_TEST_DECLINE is set, records
// the servers it was asked about, and names LUPINE_TEST_SERVERS as the servers
// to connect to without LUPINE_SERVER.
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

const char *lupine_client_servers_v1() { return getenv("LUPINE_TEST_SERVERS"); }

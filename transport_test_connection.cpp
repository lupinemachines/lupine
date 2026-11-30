// The LUPINE_CONNECTION_LIBRARY transport_test loads: it connects every entry
// to the loopback port in LUPINE_TEST_CONNECT_PORT and records the entries it
// was asked for.
#include "client_api.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdlib.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

static std::string requested;

extern "C" __attribute__((visibility("default"))) const char *
transport_test_requested() {
  return requested.c_str();
}

int lupine_client_connect_v1(const char *server) {
  requested += server;
  requested += ";";
  const char *port = getenv("LUPINE_TEST_CONNECT_PORT");
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(port ? atoi(port) : 0));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (fd >= 0 && connect(fd, reinterpret_cast<sockaddr *>(&address),
                         sizeof(address)) == 0) {
    return fd;
  }
  if (fd >= 0) {
    close(fd);
  }
  return -1;
}

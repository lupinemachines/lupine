// Transport coverage that runs on every platform the client ships for. The
// existing CPU tests are Unix-only because they pair sockets with socketpair(),
// so nothing exercised the Windows dial path until a server was in front of it:
// the client never started Winsock, and every connect failed at runtime while
// CI stayed green. Everything here goes over loopback TCP for that reason.
#include "dispatch.h"
#include "lupine_log.h"
#include "process_handoff.h"
#include "rpc.h"
#include "test_platform.h"
#include "transport.h"

#include <atomic>
#include <chrono>
#include <future>
#include <stdio.h>
#include <string>
#include <thread>
#include <utility>

#ifdef LUPINE_TEST_CONNECTION_LIBRARY
#include <dlfcn.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  printf("%-5s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) {
    ++failures;
  }
}

// A listening loopback socket plus the port it landed on. Port 0 lets the OS
// pick, so concurrent CI jobs never collide.
struct listener {
  lupine_socket_t fd = LUPINE_INVALID_SOCKET;
  std::string port;
};

bool open_listener(listener *out, int backlog = 4, int family = AF_INET) {
  if (lupine_socket_init() < 0) {
    return false;
  }
  lupine_socket_t fd = socket(family, SOCK_STREAM, 0);
  if (fd == LUPINE_INVALID_SOCKET) {
    return false;
  }
  sockaddr_storage address = {};
  socklen_t length = sizeof(sockaddr_in);
  auto *v4 = reinterpret_cast<sockaddr_in *>(&address);
  auto *v6 = reinterpret_cast<sockaddr_in6 *>(&address);
  if (family == AF_INET6) {
    v6->sin6_family = AF_INET6;
    v6->sin6_addr = in6addr_loopback;
    length = sizeof(*v6);
  } else {
    v4->sin_family = AF_INET;
    v4->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  }
  if (bind(fd, reinterpret_cast<sockaddr *>(&address), length) != 0 ||
      listen(fd, backlog) != 0 ||
      getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) != 0) {
    lupine_socket_close(fd);
    return false;
  }
  out->fd = fd;
  out->port =
      std::to_string(ntohs(family == AF_INET6 ? v6->sin6_port : v4->sin_port));
  return true;
}

// The regression this file exists for: on Windows nothing had started Winsock
// by the time a client dialed, so the connect failed however healthy the peer.
void test_client_dial_starts_the_socket_layer() {
  listener server;
  if (!open_listener(&server)) {
    check(false, "loopback listener");
    return;
  }
  lupine_socket_t dialed =
      lupine_tcp_connect("127.0.0.1", server.port.c_str(), 0);
  check(dialed != LUPINE_INVALID_SOCKET,
        "lupine_tcp_connect reaches a loopback listener");
  // Only accept once the dial succeeded. Accepting unconditionally would block
  // forever on exactly the failure this test exists to report.
  if (dialed != LUPINE_INVALID_SOCKET) {
    lupine_socket_t accepted = accept(server.fd, nullptr, nullptr);
    check(accepted != LUPINE_INVALID_SOCKET,
          "listener accepts the dialed socket");
    if (accepted != LUPINE_INVALID_SOCKET) {
      lupine_socket_close(accepted);
    }
    lupine_socket_close(dialed);
  }
  lupine_socket_close(server.fd);
}

// A peer that hangs up mid-session must not leave the other side stuck in
// teardown. Bounded so a regression fails the run instead of hanging CI.
void test_teardown_completes_after_an_abrupt_peer_close() {
  listener server;
  if (!open_listener(&server)) {
    check(false, "loopback listener");
    return;
  }
  lupine_socket_t dialed =
      lupine_tcp_connect("127.0.0.1", server.port.c_str(), 0);
  if (dialed == LUPINE_INVALID_SOCKET) {
    check(false, "connected pair for teardown");
    lupine_socket_close(server.fd);
    return;
  }
  lupine_socket_t accepted = accept(server.fd, nullptr, nullptr);
  lupine_socket_close(server.fd);
  if (accepted == LUPINE_INVALID_SOCKET) {
    check(false, "connected pair for teardown");
    lupine_socket_close(dialed);
    return;
  }

  conn_t peer = {};
  rpc_conn_init(&peer, accepted, 1);
  // Drop the dialing side without a graceful shutdown, the way a client that
  // refuses its peer mid-handshake does.
  lupine_socket_close(dialed);

  auto done = std::async(std::launch::async, [&peer] {
    rpc_conn_destroy(&peer);
    return true;
  });
  check(done.wait_for(std::chrono::seconds(20)) == std::future_status::ready,
        "conn teardown finishes after the peer hangs up");
  if (done.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    (void)done.get();
  } else {
    // Leaked on purpose: joining a stuck teardown would hang the run.
    done.wait_for(std::chrono::seconds(0));
    std::exit(1);
  }
}

struct mock_server {
  listener sock;
  rpc_http2_server_metadata meta = {};
  conn_t peer = {}, bulk[LUPINE_BULK_CONNECTIONS_MAX] = {};
  unsigned int nbulk = 0;
  bool inited = false;
  std::atomic<bool> accepted{false}, stop{false};
  std::thread worker;
  // With tunnel, the first connection's CONNECT request, which tunnel answers;
  // HTTP/2 follows only a 200.
  std::string tunnel_request;

  explicit mock_server(const char *tok = nullptr,
                       std::atomic<bool> *gate = nullptr, int family = AF_INET,
                       const char *tunnel = nullptr) {
    meta.bulk_token = tok;
    if (!open_listener(&sock, LUPINE_BULK_CONNECTIONS_MAX + 1, family))
      return;
    worker = std::thread([this, gate, tunnel]() {
      lupine_socket_t fd = accept(sock.fd, nullptr, nullptr);
      if (fd == LUPINE_INVALID_SOCKET)
        return;
      if (tunnel != nullptr) {
        char byte;
        while (tunnel_request.find("\r\n\r\n") == std::string::npos &&
               lupine_socket_recv(fd, &byte, 1) == 1)
          tunnel_request.push_back(byte);
        send(fd, tunnel, static_cast<int>(strlen(tunnel)),
             LUPINE_TEST_MSG_NOSIGNAL);
        // Interim (1xx) answers may come first: the tunnel opens if the
        // script's final answer is a 200.
        if (strstr(tunnel, "HTTP/1.1 200 ") == nullptr) {
          accepted = true;
          lupine_socket_close(fd);
          return;
        }
      }
      rpc_conn_init(&peer, fd, 1);
      inited = accepted = true;
      while (gate && !*gate)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      if (rpc_http2_server_init_with_metadata(&peer, &meta) != 0 ||
          !meta.bulk_token)
        return;
      while (!stop && nbulk < LUPINE_BULK_CONNECTIONS_MAX) {
        if (!lupine_test_wait_readable(sock.fd, 10))
          continue;
        lupine_socket_t bfd = accept(sock.fd, nullptr, nullptr);
        char pre[LUPINE_BULK_PREAMBLE_BYTES];
        size_t n = 0;
        while (bfd != LUPINE_INVALID_SOCKET && n < sizeof(pre)) {
          ssize_t r = lupine_socket_recv(bfd, pre + n, sizeof(pre) - n);
          if (r <= 0)
            break;
          n += static_cast<size_t>(r);
        }
        if (bfd == LUPINE_INVALID_SOCKET)
          break;
        if (n != sizeof(pre))
          lupine_socket_close(bfd);
        else {
          rpc_conn_init(&bulk[nbulk], bfd, 1);
          rpc_http2_server_init_with_metadata(&bulk[nbulk], &meta) == 0
              ? (void)++nbulk
              : rpc_conn_destroy(&bulk[nbulk]);
        }
      }
    });
  }
  ~mock_server() {
    stop = true;
    if (worker.joinable())
      worker.join();
    while (nbulk > 0)
      rpc_conn_destroy(&bulk[--nbulk]);
    if (inited)
      rpc_conn_destroy(&peer);
    if (sock.fd != LUPINE_INVALID_SOCKET)
      lupine_socket_close(sock.fd);
  }
};

void test_fleet_publication_and_bulk_lanes() {
  lupine_client_transport_config cfg;
  cfg.dial_policy = lupine_client_dial_policy::single_attempt;
  cfg.strict_endpoints = true;
  auto dial = [&](const std::string &s) {
    return lupine_client_transport_open(cfg, s.c_str());
  };
  {
    std::atomic<bool> release{false};
    mock_server s0, s1(nullptr, &release);
    auto rc = std::async(std::launch::async, [&] {
      return dial("127.0.0.1:" + s0.sock.port + ",127.0.0.1:" + s1.sock.port);
    });
    while (!s1.accepted)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(lupine_client_transport_size() == 0 &&
              !lupine_client_transport_connection(0),
          "fleet size stays 0 while second endpoint handshake is gated");
    release = true;
    check(rc.get() == 0 && lupine_client_transport_size() == 2,
          "fleet size publishes atomically as 2 after all endpoints connect");
    lupine_client_transport_close();
  }
  listener dead;
  if (open_listener(&dead)) {
    lupine_socket_close(dead.fd);
    for (bool strict : {true, false}) {
      mock_server ok;
      cfg.strict_endpoints = strict;
      int rc = dial("127.0.0.1:" + ok.sock.port + ",127.0.0.1:" + dead.port);
      check(strict ? (rc < 0 && ok.accepted && !lupine_client_transport_size())
                   : (rc == 0 && lupine_client_transport_size() == 1),
            strict ? "strict open rolls back earlier connections on failure"
                   : "non-strict open retains healthy server when peer fails");
      lupine_client_transport_close();
    }
  }
  constexpr const char *kTok = "0123456789abcdef0123456789abcdef";
  constexpr unsigned int kMax = LUPINE_BULK_CONNECTIONS_MAX;
  cfg.strict_endpoints = true;
  bool env_ok = true;
  for (auto [env, want] :
       std::initializer_list<std::pair<const char *, unsigned int>>{
           {"-1", 0},
           {"0", 0},
           {"99", kMax},
           {"bogus", 0},
           {"999999999999999999999", kMax}}) {
    lupine_test_setenv("LUPINE_BULK_CONNECTIONS", env);
    mock_server srv(kTok);
    int rc = dial("127.0.0.1:" + srv.sock.port);
    auto *lanes = lupine_client_transport_bulk_lanes(
        lupine_client_transport_connection(0));
    env_ok =
        env_ok && rc == 0 && (!want ? !lanes : (lanes && lanes->count == want));
    lupine_client_transport_close();
  }
  check(env_ok,
        "LUPINE_BULK_CONNECTIONS parses negative, invalid, and overflow");

  lupine_test_setenv("LUPINE_BULK_CONNECTIONS", "2");
  mock_server srv(kTok);
  int rc = dial("127.0.0.1:" + srv.sock.port);
  conn_t *conn = lupine_client_transport_connection(0);
  std::thread reader([&] {
    for (int i = 0; i < 200; ++i)
      (void)lupine_client_transport_bulk_lanes(conn);
  });
  std::thread closer([&] { lupine_client_transport_shutdown_bulk(conn); });
  reader.join();
  closer.join();
  check(rc == 0 && !lupine_client_transport_bulk_lanes(conn),
        "concurrent bulk_lanes and shutdown_bulk settle cleanly");
  lupine_client_transport_close();

  bool close_during_dial_ok = true;
  for (int i = 0; i < 4; ++i) {
    mock_server race_srv(kTok);
    int open_rc = dial("127.0.0.1:" + race_srv.sock.port);
    conn_t *race_conn = lupine_client_transport_connection(0);
    std::thread dialer(
        [&] { (void)lupine_client_transport_bulk_lanes(race_conn); });
    std::thread closer([&] { lupine_client_transport_close(); });
    dialer.join();
    closer.join();
    close_during_dial_ok = close_during_dial_ok && open_rc == 0 &&
                           lupine_client_transport_size() == 0;
  }
  check(close_during_dial_ok,
        "concurrent bulk_lanes and transport_close settle cleanly");
  lupine_test_unsetenv("LUPINE_BULK_CONNECTIONS");
}

// LUPINE_SERVER=[::1]:port used to split at the first colon, and the dial only
// ever asked the resolver for IPv4 addresses.
// The machine's boot session ID, as the client reads it, or empty.
std::string boot_session_id() {
  char id[64] = {};
#ifdef __linux__
  if (FILE *file = fopen("/proc/sys/kernel/random/boot_id", "r")) {
    if (fgets(id, sizeof(id), file) == nullptr)
      id[0] = '\0';
    fclose(file);
  }
#elif defined(__APPLE__)
  size_t size = sizeof(id) - 1;
  if (sysctlbyname("kern.bootsessionuuid", id, &size, nullptr, 0) != 0)
    id[0] = '\0';
#endif
  id[strcspn(id, "\r\n")] = '\0';
  return id;
}

// A connection's workload ID is LUPINE_WORKLOAD_ID, else the machine's boot
// session ID; an invalid LUPINE_WORKLOAD_ID is ignored rather than sent.
void test_workload_id() {
  lupine_client_transport_config cfg;
  cfg.dial_policy = lupine_client_dial_policy::single_attempt;
  cfg.strict_endpoints = true;
  const std::string boot = boot_session_id();
  struct workload_case {
    const char *value, *want, *what;
  };
  for (const workload_case &c : std::initializer_list<workload_case>{
           {"job-7:worker-0", "job-7:worker-0",
            "LUPINE_WORKLOAD_ID identifies the connection"},
           {nullptr, boot.c_str(),
            "the boot session ID identifies the connection by default"},
           {"bad\r\nid", boot.c_str(),
            "an invalid LUPINE_WORKLOAD_ID is not sent"}}) {
    if (c.value == nullptr)
      lupine_test_unsetenv("LUPINE_WORKLOAD_ID");
    else
      lupine_test_setenv("LUPINE_WORKLOAD_ID", c.value);
    mock_server srv;
    const std::string server = "127.0.0.1:" + srv.sock.port;
    int rc = lupine_client_transport_open(cfg, server.c_str());
    const char *got = rc == 0 ? rpc_http2_workload_id(&srv.peer) : "failed";
    check(c.want[0] == '\0' ? got == nullptr
                            : got != nullptr && std::string(got) == c.want,
          c.what);
    lupine_client_transport_close();
  }
  lupine_test_unsetenv("LUPINE_WORKLOAD_ID");
}

void test_ipv6_endpoints() {
  lupine_client_transport_config cfg;
  cfg.dial_policy = lupine_client_dial_policy::single_attempt;
  cfg.strict_endpoints = true;
  lupine_test_setenv("LUPINE_BULK_CONNECTIONS", "2");
  {
    mock_server srv("0123456789abcdef0123456789abcdef", nullptr, AF_INET6);
    if (srv.sock.fd == LUPINE_INVALID_SOCKET) {
      printf("skip  no IPv6 loopback on this host\n");
    } else {
      const std::string label = "[::1]:" + srv.sock.port;
      int rc = lupine_client_transport_open(cfg, label.c_str());
      const lupine_client_endpoint *endpoint =
          rc == 0 ? lupine_client_transport_endpoint(0) : nullptr;
      check(endpoint != nullptr && endpoint->host == "::1" &&
                endpoint->port == srv.sock.port && endpoint->label == label,
            "bracketed IPv6 endpoint parses and connects");
      auto *lanes = rc == 0 ? lupine_client_transport_bulk_lanes(
                                  lupine_client_transport_connection(0))
                            : nullptr;
      check(lanes != nullptr && lanes->count == 2,
            "bulk lanes dial an IPv6 endpoint");
      lupine_client_transport_close();
    }
  }
  lupine_test_unsetenv("LUPINE_BULK_CONNECTIONS");

  // A name with both address families must still reach an IPv4-only listener
  // on a one-shot dial, whichever family the resolver lists first.
  listener v4;
  if (open_listener(&v4)) {
    lupine_socket_t dialed =
        lupine_tcp_connect("localhost", v4.port.c_str(), 0);
    check(dialed != LUPINE_INVALID_SOCKET,
          "one-shot dial falls through to the next resolved address");
    if (dialed != LUPINE_INVALID_SOCKET) {
      lupine_socket_close(dialed);
    }
    lupine_socket_close(v4.fd);
  }
}

#ifdef LUPINE_TEST_CONNECTION_LIBRARY
// A connection library's headers go in a CONNECT request ahead of HTTP/2. The
// client follows a redirect, asking the library again for the new server, and
// a refusal or a library that declines fails the open. Without LUPINE_SERVER,
// the library names the servers.
void test_connection_library() {
  lupine_client_transport_config cfg;
  cfg.dial_policy = lupine_client_dial_policy::single_attempt;
  cfg.strict_endpoints = true;
  auto open = [&](const std::string &server) {
    return lupine_client_transport_open(cfg, server.c_str());
  };
  void *library = dlopen(LUPINE_TEST_CONNECTION_LIBRARY, RTLD_NOW);
  auto requested = library != nullptr
                       ? reinterpret_cast<const char *(*)()>(
                             dlsym(library, "transport_test_requested"))
                       : nullptr;
  lupine_test_setenv("LUPINE_BULK_CONNECTIONS", "2");
  lupine_test_setenv("LUPINE_CONNECTION_LIBRARY",
                     LUPINE_TEST_CONNECTION_LIBRARY);
  {
    lupine_test_setenv("LUPINE_WORKLOAD_ID", "job-9");
    mock_server served("0123456789abcdef0123456789abcdef", nullptr, AF_INET,
                       "HTTP/1.1 200 OK\r\n\r\n");
    const std::string served_url = "http://127.0.0.1:" + served.sock.port;
    const std::string redirect =
        "HTTP/1.1 307 Temporary Redirect\r\nLocation: " + served_url +
        "\r\nContent-Length: 0\r\n\r\n";
    mock_server entry(nullptr, nullptr, AF_INET, redirect.c_str());
    const std::string entry_url = "http://127.0.0.1:" + entry.sock.port;
    int rc = open(entry_url);
    check(rc == 0, "a redirect is followed to the server that accepts");
    check(entry.tunnel_request.rfind(
              "CONNECT 127.0.0.1:" + entry.sock.port + " HTTP/1.1\r\n", 0) ==
                  0 &&
              entry.tunnel_request.find(
                  "\r\nProxy-Authorization: Bearer token-1\r\n") !=
                  std::string::npos &&
              entry.tunnel_request.find("dropped") == std::string::npos,
          "the CONNECT carries the library's headers, one line each");
    check(served.tunnel_request.find(
              "\r\nProxy-Authorization: Bearer token-1\r\n") !=
                  std::string::npos &&
              served.tunnel_request.find(
                  "\r\nx-lupine-workload-id: job-9\r\n") != std::string::npos &&
              requested != nullptr &&
              std::string(requested()) == entry_url + ";" + served_url + ";",
          "the redirected CONNECT carries the workload ID and the headers the "
          "library gives for the server it names");
    check(rc == 0 && lupine_client_transport_bulk_lanes(
                         lupine_client_transport_connection(0)) == nullptr,
          "no bulk lanes are dialed past the library");
    const char *workload = rpc_http2_workload_id(&served.peer);
    check(entry.tunnel_request.find("\r\nx-lupine-workload-id: job-9\r\n") !=
                  std::string::npos &&
              workload != nullptr && std::string(workload) == "job-9",
          "the CONNECT and the HTTP/2 request carry the workload ID");
    lupine_test_unsetenv("LUPINE_WORKLOAD_ID");
    lupine_client_transport_close();
  }
  {
    // Without LUPINE_CONNECT_PROGRESS the CONNECT doesn't ask for progress.
    mock_server plain("0123456789abcdef0123456789abcdef", nullptr, AF_INET,
                      "HTTP/1.1 200 OK\r\n\r\n");
    check(open("http://127.0.0.1:" + plain.sock.port) == 0 &&
              plain.tunnel_request.find("x-lupine-progress") == std::string::npos,
          "by default the CONNECT doesn't ask for progress");
    lupine_client_transport_close();
  }
  {
    // A server that makes the CONNECT wait sends interim answers first; the
    // client shows their progress and keeps waiting for the real one.
    lupine_test_setenv("LUPINE_CONNECT_PROGRESS", "1");
    mock_server waiting(
        "0123456789abcdef0123456789abcdef", nullptr, AF_INET,
        "HTTP/1.1 102 Processing\r\nLupine-Progress: waiting for a free GPU\r\n\r\n"
        "HTTP/1.1 102 Processing\r\n\r\n"
        "HTTP/1.1 200 OK\r\n\r\n");
    check(open("http://127.0.0.1:" + waiting.sock.port) == 0 &&
              waiting.tunnel_request.find("\r\nx-lupine-progress: 1\r\n") !=
                  std::string::npos,
          "the CONNECT says it reads progress, and interim answers are skipped");
    lupine_client_transport_close();
    lupine_test_unsetenv("LUPINE_CONNECT_PROGRESS");
  }
  {
    mock_server refusing(nullptr, nullptr, AF_INET,
                         "HTTP/1.1 403 Forbidden\r\nContent-Length: 15\r\n\r\n"
                         "not authorized\n");
    check(open("http://127.0.0.1:" + refusing.sock.port) < 0,
          "a refused CONNECT fails the open");
  }
  // Without LUPINE_SERVER, the client connects to the servers the library
  // names, and LUPINE_SERVER still overrides them.
  lupine_test_unsetenv("LUPINE_SERVER");
  check(lupine_client_transport_open(cfg, nullptr) < 0,
        "with no LUPINE_SERVER and no servers from the library, nothing opens");
  {
    mock_server named("0123456789abcdef0123456789abcdef", nullptr, AF_INET,
                      "HTTP/1.1 200 OK\r\n\r\n");
    const std::string named_url = "http://127.0.0.1:" + named.sock.port;
    lupine_test_setenv("LUPINE_TEST_SERVERS", named_url.c_str());
    check(lupine_client_transport_open(cfg, nullptr) == 0 &&
              named.tunnel_request.rfind(
                  "CONNECT 127.0.0.1:" + named.sock.port + " HTTP/1.1\r\n", 0) ==
                  0,
          "without LUPINE_SERVER the client connects to the library's servers");
    lupine_client_transport_close();
  }
  listener unnamed;
  if (open_listener(&unnamed)) {
    mock_server configured("0123456789abcdef0123456789abcdef", nullptr,
                           AF_INET, "HTTP/1.1 200 OK\r\n\r\n");
    const std::string configured_url =
        "http://127.0.0.1:" + configured.sock.port;
    lupine_test_setenv("LUPINE_TEST_SERVERS",
                       ("127.0.0.1:" + unnamed.port).c_str());
    lupine_test_setenv("LUPINE_SERVER", configured_url.c_str());
    check(lupine_client_transport_open(cfg, nullptr) == 0 &&
              !configured.tunnel_request.empty() &&
              !lupine_test_wait_readable(unnamed.fd, 10),
          "LUPINE_SERVER overrides the library's servers");
    lupine_client_transport_close();
    lupine_test_unsetenv("LUPINE_SERVER");
    lupine_socket_close(unnamed.fd);
  }
  lupine_test_unsetenv("LUPINE_TEST_SERVERS");
  // Neither dials: nothing waits on the listener.
  listener unused;
  if (open_listener(&unused)) {
    lupine_test_setenv("LUPINE_TEST_DECLINE", "1");
    check(open("127.0.0.1:" + unused.port) < 0 &&
              !lupine_test_wait_readable(unused.fd, 10),
          "a library that declines fails the open before it dials");
    lupine_test_unsetenv("LUPINE_TEST_DECLINE");
    lupine_test_setenv("LUPINE_CONNECTION_LIBRARY", "/nonexistent/library.so");
    check(open("127.0.0.1:" + unused.port) < 0 &&
              !lupine_test_wait_readable(unused.fd, 10),
          "a library that cannot load fails the open instead of dialing");
    lupine_socket_close(unused.fd);
  }
  lupine_test_unsetenv("LUPINE_CONNECTION_LIBRARY");
  lupine_test_unsetenv("LUPINE_BULK_CONNECTIONS");
}
#endif

// Mirrors the Windows server's detached-thread accept loop: repeated abrupt
// mid-handshake disconnects (SO_LINGER=0 RST after 200/probe, or truncated
// prefaces with FIN/RST) must neither stall later clients nor leak handler
// threads.
void test_server_accept_loop_survives_abrupt_disconnects() {
  listener sock;
  if (!open_listener(&sock, 16)) {
    check(false, "accept-loop listener");
    return;
  }
  struct accept_state {
    rpc_http2_server_metadata meta = {"12.5-test"};
    std::atomic<int> active_handlers{0};
    std::atomic<bool> option_failed{false};
  };
  auto state = std::make_shared<accept_state>();
  std::atomic<bool> stop{false};
  std::thread accept_loop([&sock, &stop, state] {
    while (!stop.load(std::memory_order_acquire)) {
      if (!lupine_test_wait_readable(sock.fd, 10)) {
        continue;
      }
      lupine_socket_t connfd = accept(sock.fd, nullptr, nullptr);
      if (connfd == LUPINE_INVALID_SOCKET) {
        continue;
      }
      if (lupine_socket_apply_transport_options(connfd) < 0) {
        state->option_failed.store(true, std::memory_order_release);
      }
      state->active_handlers.fetch_add(1, std::memory_order_acq_rel);
      std::thread([connfd, state] {
        if (lupine_connection_dispatch(connfd, &state->meta) == 0) {
          conn_t conn = {};
          rpc_conn_init(&conn, connfd, 1);
          int init = rpc_http2_server_init_with_metadata(&conn, &state->meta);
          if (init > 0) {
            (void)rpc_http2_server_graceful_shutdown(&conn);
          } else if (init == 0) {
            while (!conn.closed && rpc_http2_accept_stream(&conn) >= 0) {
            }
            rpc_shutdown_transport_socket(&conn);
          }
          rpc_conn_destroy(&conn);
        } else {
          lupine_socket_close(connfd);
        }
        state->active_handlers.fetch_sub(1, std::memory_order_acq_rel);
      }).detach();
    }
  });

  lupine_client_transport_config cfg;
  cfg.dial_policy = lupine_client_dial_policy::single_attempt;
  cfg.strict_endpoints = true;
  const std::string addr = "127.0.0.1:" + sock.port;

  auto run_bounded = [](auto &&fn) {
    auto fut = std::async(std::launch::async, std::forward<decltype(fn)>(fn));
    if (fut.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
      check(false, "accept-loop step timed out");
      std::exit(1);
    }
    return fut.get();
  };
  auto check_healthy = [&] {
    return run_bounded([&] {
      if (lupine_client_transport_open(cfg, addr.c_str()) != 0) {
        return false;
      }
      lupine_client_transport_close();
      return true;
    });
  };

  bool ok = check_healthy();
  for (int i = 0; i < 6 && ok; ++i) {
    ok = run_bounded([&] {
      lupine_socket_t fd =
          lupine_tcp_connect("127.0.0.1", sock.port.c_str(), 0);
      if (fd == LUPINE_INVALID_SOCKET) {
        return false;
      }
      conn_t conn = {};
      rpc_conn_init(&conn, fd, 0);
      bool done = false;
      if (i % 3 == 0) {
        done = rpc_http2_client_init(&conn) == 0 &&
               rpc_http2_client_await_ready(&conn) == 0;
      } else if (i % 3 == 1) {
        done = rpc_http2_client_probe(&conn) != nullptr;
      } else {
        const char partial[] = "PRI * HTTP";
        const int partial_len = static_cast<int>(sizeof(partial) - 1);
        done = send(fd, partial, partial_len, LUPINE_TEST_MSG_NOSIGNAL) ==
               partial_len;
        if (i == 2) {
          (void)shutdown(fd, LUPINE_TEST_SHUT_WR);
          lupine_socket_close(fd);
          conn.connfd = LUPINE_INVALID_SOCKET;
        }
      }
      // rpc_conn_destroy uses SO_LINGER=0 (abortive RST) when connfd is live.
      rpc_conn_destroy(&conn);
      return done;
    });
    if (ok) {
      ok = check_healthy();
    }
  }
  check(ok && !state->option_failed.load(std::memory_order_acquire),
        "accept loop serves new clients after repeated abrupt disconnects");

  stop.store(true, std::memory_order_release);
  accept_loop.join();
  lupine_socket_close(sock.fd);

  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (state->active_handlers.load(std::memory_order_acquire) != 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  check(state->active_handlers.load(std::memory_order_acquire) == 0,
        "abrupt disconnects leave no wedged server handler threads");
}

// Concurrent callers racing rpc_close_transport_socket must serialize http2
// teardown and socket closure under one owner so a loser cannot invoke
// CancelIoEx or join against a closed or reused socket handle.
void test_concurrent_close_transport_socket() {
  bool ok = true;
  for (int iter = 0; iter < 16 && ok; ++iter) {
    lupine_socket_t fds[2];
    if (!lupine_test_connected_pair(fds)) {
      ok = false;
      break;
    }
    conn_t client = {}, server = {};
    rpc_conn_init(&client, fds[0], 0);
    rpc_conn_init(&server, fds[1], 1);
    std::thread srv(
        [&] { (void)rpc_http2_server_init_with_metadata(&server, nullptr); });
    ok = rpc_http2_client_init(&client) == 0 &&
         rpc_http2_client_await_ready(&client) == 0;
    srv.join();

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::thread closers[4];
    for (auto &t : closers) {
      t = std::thread([&] {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        rpc_close_transport_socket(&client);
      });
    }
    while (ready.load(std::memory_order_acquire) < 4) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto &t : closers) {
      t.join();
    }
    ok =
        ok && client.connfd == LUPINE_INVALID_SOCKET && client.http2 == nullptr;
    rpc_conn_destroy(&client);
    rpc_conn_destroy(&server);
  }
  check(ok, "concurrent rpc_close_transport_socket tears down once cleanly");
}

} // namespace

int main() {
  // Mirror cuda_client's lane-retirement hook so dialing bulk lanes exercises
  // thread-exit lane retirement concurrently with transport state locking.
  const rpc_lifecycle_hooks hooks = {
      nullptr, lupine_client_transport_retire_lane, nullptr, nullptr};
  check(rpc_set_lifecycle_hooks(&hooks) == 0,
        "lifecycle lane-retirement hook installs cleanly");
  test_client_dial_starts_the_socket_layer();
  test_teardown_completes_after_an_abrupt_peer_close();
  test_server_accept_loop_survives_abrupt_disconnects();
  test_concurrent_close_transport_socket();
  test_fleet_publication_and_bulk_lanes();
  test_workload_id();
  test_ipv6_endpoints();
#ifdef LUPINE_TEST_CONNECTION_LIBRARY
  test_connection_library();
#endif
  printf("\ntransport_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

#ifdef NDEBUG
#undef NDEBUG
#endif

#include "quota.h"
#include "rpc.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

void set_env_var(const char *name, const char *value) {
#ifdef _WIN32
  _putenv_s(name, value == nullptr ? "" : value);
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

void clear_quota_env() {
  const char *vars[] = {
      "LUPINE_QUOTA_CONFIG",
      "LUPINE_QUOTA_OVERRIDES",
      "LUPINE_QUOTA_GPU_MEMORY_BYTES",
      "LUPINE_QUOTA_GPU_MEMORY",
      "LUPINE_QUOTA_HOST_STAGING_BYTES",
      "LUPINE_QUOTA_HOST_STAGING",
      "LUPINE_QUOTA_MAX_HANDLES",
      "LUPINE_QUOTA_MAX_LANES",
      "LUPINE_QUOTA_MAX_CALLBACKS",
      "LUPINE_QUOTA_MAX_SIDECAR_OBJECTS",
      "LUPINE_QUOTA_MAX_OUTSTANDING_REQUESTS",
  };
  for (const char *v : vars) {
    set_env_var(v, nullptr);
  }
}

void test_parsing() {
  uint64_t val = 0;
  assert(lupine_quota_parse_bytes("0", &val) && val == 0);
  assert(lupine_quota_parse_bytes("unlimited", &val) && val == 0);
  assert(lupine_quota_parse_bytes("  NONE ", &val) && val == 0);
  assert(lupine_quota_parse_bytes("1024", &val) && val == 1024);
  assert(lupine_quota_parse_bytes("4K", &val) && val == 4096);
  assert(lupine_quota_parse_bytes("4KiB", &val) && val == 4096);
  assert(lupine_quota_parse_bytes("64m", &val) && val == 64ull * 1024 * 1024);
  assert(lupine_quota_parse_bytes("2GiB", &val) &&
         val == 2ull * 1024 * 1024 * 1024);
  assert(lupine_quota_parse_bytes("1TiB", &val) &&
         val == 1024ull * 1024 * 1024 * 1024);
  assert(!lupine_quota_parse_bytes("", &val));
  assert(!lupine_quota_parse_bytes("-5M", &val));
  assert(!lupine_quota_parse_bytes("12XB", &val));
  assert(!lupine_quota_parse_bytes("99999999999999999999999999G", &val));

  assert(lupine_quota_parse_count("0", &val) && val == 0);
  assert(lupine_quota_parse_count("unlimited", &val) && val == 0);
  assert(lupine_quota_parse_count("128", &val) && val == 128);
  assert(!lupine_quota_parse_count("", &val));
  assert(!lupine_quota_parse_count("-1", &val));
  assert(!lupine_quota_parse_count("16M", &val));
}

void test_config_and_precedence() {
  const std::string cfg_text = R"(
# Global defaults
[default]
gpu_memory_bytes = 2GiB
host_staging_bytes = 128MiB ; inline comment
max_handles = 1000
max_lanes = 32
max_callbacks = 64
max_sidecar_objects = 128
max_outstanding_requests = 48

[identity:*]
max_lanes = 16

[identity:team-a:*]
gpu_memory_bytes = 512MiB
max_handles = 200

[identity:team-a:worker-0]
gpu_memory_bytes = 1GiB
max_lanes = unlimited
)";

  lupine_quota_config cfg;
  std::string err;
  assert(lupine_quota_parse_file_text(cfg_text, &cfg, &err));
  assert(cfg.any_configured());

  // Unmatched falls back to wildcard '*' + [default].
  auto other = cfg.resolve("other-client");
  assert(other.get(LUPINE_QUOTA_GPU_MEMORY_BYTES) == 2ull << 30);
  assert(other.get(LUPINE_QUOTA_HOST_STAGING_BYTES) == 128ull << 20);
  assert(other.get(LUPINE_QUOTA_HANDLES) == 1000);
  assert(other.get(LUPINE_QUOTA_LANES) == 16);
  assert(other.get(LUPINE_QUOTA_CALLBACKS) == 64);
  assert(other.get(LUPINE_QUOTA_SIDECAR_OBJECTS) == 128);
  assert(other.get(LUPINE_QUOTA_OUTSTANDING_REQUESTS) == 48);

  // Prefix wildcard 'team-a:*' beats '*'.
  auto team_other = cfg.resolve("team-a:worker-9");
  assert(team_other.get(LUPINE_QUOTA_GPU_MEMORY_BYTES) == 512ull << 20);
  assert(team_other.get(LUPINE_QUOTA_HANDLES) == 200);
  assert(team_other.get(LUPINE_QUOTA_LANES) == 16);

  // Exact match 'team-a:worker-0' beats 'team-a:*' and lifts max_lanes to 0.
  auto exact = cfg.resolve("team-a:worker-0");
  assert(exact.get(LUPINE_QUOTA_GPU_MEMORY_BYTES) == 1ull << 30);
  assert(exact.get(LUPINE_QUOTA_HANDLES) == 200);
  assert(exact.get(LUPINE_QUOTA_LANES) == 0);

  // Env vars and CLI flags override config file in strict order.
  clear_quota_env();
  std::string tmp_path = "quota_test_tmp.conf";
  {
    std::ofstream out(tmp_path);
    out << cfg_text;
  }
  set_env_var("LUPINE_QUOTA_CONFIG", tmp_path.c_str());
  set_env_var("LUPINE_QUOTA_MAX_HANDLES", "500");
  set_env_var("LUPINE_QUOTA_OVERRIDES",
              "identity=job-1:w-0,gpu_memory_bytes=64MiB,max_callbacks=4;"
              "identity=team-a:worker-0,max_handles=42");

  char arg0[] = "lupine_driver_server";
  char arg1[] = "--quota-max-callbacks=32";
  char arg2[] = "--quota-override";
  char arg3[] = "identity=job-1:w-0,max_callbacks=8";
  char *argv[] = {arg0, arg1, arg2, arg3};

  lupine_quota_config loaded;
  assert(lupine_quota_load_config_from_env_and_args(4, argv, &loaded, &err));
  auto r_default = loaded.resolve("plain");
  assert(r_default.get(LUPINE_QUOTA_HANDLES) == 500);
  assert(r_default.get(LUPINE_QUOTA_CALLBACKS) == 32);

  auto r_job = loaded.resolve("job-1:w-0");
  assert(r_job.get(LUPINE_QUOTA_GPU_MEMORY_BYTES) == 64ull << 20);
  assert(r_job.get(LUPINE_QUOTA_CALLBACKS) == 8);

  auto r_exact = loaded.resolve("team-a:worker-0");
  assert(r_exact.get(LUPINE_QUOTA_HANDLES) == 42);

  // Invalid config fails loudly with an error message.
  lupine_quota_config bad;
  err.clear();
  assert(!lupine_quota_parse_file_text("[unknown]\nfoo=1\n", &bad, &err));
  assert(!err.empty());
  err.clear();
  assert(
      !lupine_quota_parse_overrides_string("gpu_memory_bytes=1M", &bad, &err));
  assert(!err.empty());

  std::remove(tmp_path.c_str());
  clear_quota_env();
}

void test_unconfigured_fast_path() {
  clear_quota_env();
  lupine_quota_config empty;
  assert(!empty.any_configured());
  assert(lupine_quota_initialize(empty));
  assert(!lupine_quota_enabled());

  conn_t conn{};
  rpc_conn_init(&conn, LUPINE_INVALID_SOCKET, 1);
  assert(lupine_quota_register_session(&conn, "unconfigured") == -1);
  assert(lupine_quota_try_acquire(&conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                                  1ull << 40));
  lupine_quota_unregister_session(&conn);
  rpc_conn_destroy(&conn);
  lupine_quota_shutdown();
}

void test_enforcement_tracking_and_metrics() {
  lupine_quota_config cfg;
  cfg.defaults.set(LUPINE_QUOTA_GPU_MEMORY_BYTES, 1024);
  cfg.defaults.set(LUPINE_QUOTA_HOST_STAGING_BYTES, 512);
  cfg.defaults.set(LUPINE_QUOTA_HANDLES, 3);
  cfg.defaults.set(LUPINE_QUOTA_LANES, 2);
  cfg.defaults.set(LUPINE_QUOTA_CALLBACKS, 2);
  cfg.defaults.set(LUPINE_QUOTA_SIDECAR_OBJECTS, 2);
  cfg.defaults.set(LUPINE_QUOTA_OUTSTANDING_REQUESTS, 2);

  lupine_quota_limits b_limits;
  b_limits.set(LUPINE_QUOTA_GPU_MEMORY_BYTES, 4096);
  b_limits.set(LUPINE_QUOTA_HANDLES, 10);
  cfg.overrides.push_back({"session-b", b_limits});

  assert(lupine_quota_initialize(cfg));
  assert(lupine_quota_enabled());

  conn_t conn_a{};
  conn_t conn_b{};
  rpc_conn_init(&conn_a, LUPINE_INVALID_SOCKET, 1);
  rpc_conn_init(&conn_b, LUPINE_INVALID_SOCKET, 1);

  int slot_a = lupine_quota_register_session(&conn_a, "session-a");
  int slot_b = lupine_quota_register_session(&conn_b, "session-b");
  assert(slot_a >= 0 && slot_b >= 0 && slot_a != slot_b);

  // GPU memory enforcement on A while B stays isolated.
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_GPU_MEMORY_BYTES, 600));
  lupine_quota_track_device_alloc(&conn_a, 0x1000, 600, 0xC1);
  assert(
      !lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_GPU_MEMORY_BYTES, 500));
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_GPU_MEMORY_BYTES) ==
         600);

  // B can allocate 3000 bytes unaffected by A's exhaustion.
  assert(
      lupine_quota_try_acquire(&conn_b, LUPINE_QUOTA_GPU_MEMORY_BYTES, 3000));
  lupine_quota_track_device_alloc(&conn_b, 0x2000, 3000, 0xC2);
  assert(lupine_quota_current_usage(&conn_b, LUPINE_QUOTA_GPU_MEMORY_BYTES) ==
         3000);

  // Untracking frees exact bytes; duplicate untrack does not underflow.
  assert(lupine_quota_untrack_device_alloc(&conn_a, 0x1000) == 600);
  assert(lupine_quota_untrack_device_alloc(&conn_a, 0x1000) == 0);
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_GPU_MEMORY_BYTES) ==
         0);

  // Host staging, handles, context cleanup, sidecars, callbacks, lanes, reqs.
  assert(
      lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_HOST_STAGING_BYTES, 512));
  lupine_quota_track_host_alloc(&conn_a, 0x3000, 512);
  assert(
      !lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_HOST_STAGING_BYTES, 1));
  assert(lupine_quota_untrack_host_alloc(&conn_a, 0x3000) == 512);

  // Context-scoped handles & allocations released on context teardown.
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_HANDLES, 1));
  lupine_quota_track_handle(&conn_a, lupine_handle_kind::stream, 101, 0xC1);
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_HANDLES, 1));
  lupine_quota_track_handle(&conn_a, lupine_handle_kind::array, 102, 0xC1, 256);
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_GPU_MEMORY_BYTES, 256));
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_HANDLES, 1));
  lupine_quota_track_handle(&conn_a, lupine_handle_kind::event, 103, 0xC1);
  assert(!lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_HANDLES, 1));
  lupine_quota_release_context_resources(&conn_a, 0xC1);
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_HANDLES) == 0);
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_GPU_MEMORY_BYTES) ==
         0);

  // Sidecar tracking.
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_SIDECAR_OBJECTS, 1));
  lupine_quota_track_sidecar(&conn_a, lupine_sidecar_kind::device_ioctl_fd, 1);
  assert(lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_SIDECAR_OBJECTS, 1));
  lupine_quota_track_sidecar(&conn_a, lupine_sidecar_kind::device_ioctl_fd, 2);
  assert(!lupine_quota_try_acquire(&conn_a, LUPINE_QUOTA_SIDECAR_OBJECTS, 1));
  assert(lupine_quota_untrack_sidecar(&conn_a,
                                      lupine_sidecar_kind::device_ioctl_fd, 1));
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_SIDECAR_OBJECTS) ==
         1);

  // RAII guard cancellation / scope exit releases automatically.
  {
    auto g1 = lupine_quota_acquire_guard(&conn_a,
                                         LUPINE_QUOTA_OUTSTANDING_REQUESTS, 1);
    auto g2 = lupine_quota_acquire_guard(&conn_a,
                                         LUPINE_QUOTA_OUTSTANDING_REQUESTS, 1);
    auto g3 = lupine_quota_acquire_guard(&conn_a,
                                         LUPINE_QUOTA_OUTSTANDING_REQUESTS, 1);
    assert(g1 && g2 && !g3);
    assert(lupine_quota_current_usage(&conn_a,
                                      LUPINE_QUOTA_OUTSTANDING_REQUESTS) == 2);
  }
  assert(lupine_quota_current_usage(&conn_a,
                                    LUPINE_QUOTA_OUTSTANDING_REQUESTS) == 0);

  // Lanes and callbacks.
  {
    auto l1 = lupine_quota_acquire_guard(&conn_a, LUPINE_QUOTA_LANES, 1);
    auto l2 = lupine_quota_acquire_guard(&conn_a, LUPINE_QUOTA_LANES, 1);
    auto l3 = lupine_quota_acquire_guard(&conn_a, LUPINE_QUOTA_LANES, 1);
    assert(l1 && l2 && !l3);
  }
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_LANES) == 0);

  {
    auto c1 = lupine_quota_acquire_guard(&conn_a, LUPINE_QUOTA_CALLBACKS, 1);
    auto c2 = lupine_quota_acquire_guard(&conn_a, LUPINE_QUOTA_CALLBACKS, 1);
    auto c3 = lupine_quota_acquire_guard(&conn_a, LUPINE_QUOTA_CALLBACKS, 1);
    assert(c1 && c2 && !c3);
  }
  assert(lupine_quota_current_usage(&conn_a, LUPINE_QUOTA_CALLBACKS) == 0);

  // Prometheus metrics expose active usage, limits, and cumulative rejections.
  std::string metrics = lupine_quota_render_metrics();
  assert(metrics.find("lupine_quota_enabled 1") != std::string::npos);
  assert(metrics.find("identity=\"session-b\"") != std::string::npos);
  assert(metrics.find("quota=\"gpu_memory_bytes\"} 3000") != std::string::npos);
  assert(metrics.find(
             "lupine_quota_rejected_total{quota=\"gpu_memory_bytes\"} 1") !=
         std::string::npos);
  assert(metrics.find("lupine_quota_session_rejected_total{identity=\"session-a"
                      "\",quota=\"handles\"} 1") != std::string::npos);

  // Unregistering session A removes its live usage series while keeping
  // cumulative rejection counters monotonic.
  lupine_quota_unregister_session(&conn_a);
  std::string after_a = lupine_quota_render_metrics();
  assert(after_a.find("lupine_quota_usage{identity=\"session-a\"") ==
         std::string::npos);
  assert(after_a.find("lupine_quota_session_rejected_total{identity=\"session-a"
                      "\",quota=\"gpu_memory_bytes\"} 1") != std::string::npos);
  assert(after_a.find("lupine_quota_usage{identity=\"session-b\"") !=
         std::string::npos);

  lupine_quota_unregister_session(&conn_b);
  rpc_conn_destroy(&conn_a);
  rpc_conn_destroy(&conn_b);
  lupine_quota_shutdown();
}

void test_concurrent_contention() {
  lupine_quota_config cfg;
  cfg.defaults.set(LUPINE_QUOTA_OUTSTANDING_REQUESTS, 4);
  assert(lupine_quota_initialize(cfg));

  conn_t conn{};
  rpc_conn_init(&conn, LUPINE_INVALID_SOCKET, 1);
  assert(lupine_quota_register_session(&conn, "concurrent") >= 0);

  std::atomic<uint64_t> max_observed{0};
  std::atomic<uint64_t> rejected{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&]() {
      for (int i = 0; i < 500; ++i) {
        auto g = lupine_quota_acquire_guard(
            &conn, LUPINE_QUOTA_OUTSTANDING_REQUESTS, 1);
        if (!g) {
          rejected.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        uint64_t u = lupine_quota_current_usage(
            &conn, LUPINE_QUOTA_OUTSTANDING_REQUESTS);
        uint64_t prev = max_observed.load(std::memory_order_relaxed);
        while (u > prev && !max_observed.compare_exchange_weak(prev, u)) {
        }
        assert(u <= 4);
      }
    });
  }
  for (auto &th : threads) {
    th.join();
  }
  assert(max_observed.load() <= 4);
  assert(lupine_quota_current_usage(&conn, LUPINE_QUOTA_OUTSTANDING_REQUESTS) ==
         0);

  lupine_quota_unregister_session(&conn);
  rpc_conn_destroy(&conn);
  lupine_quota_shutdown();
}

#ifndef _WIN32
void test_fork_crash_cleanup() {
  lupine_quota_config cfg;
  cfg.defaults.set(LUPINE_QUOTA_GPU_MEMORY_BYTES, 4096);
  cfg.defaults.set(LUPINE_QUOTA_HANDLES, 8);
  assert(lupine_quota_initialize(cfg));

  int pipefd[2];
  assert(pipe(pipefd) == 0);
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(pipefd[0]);
    conn_t child_conn{};
    rpc_conn_init(&child_conn, LUPINE_INVALID_SOCKET, 1);
    assert(lupine_quota_register_session(&child_conn, "crashing-child") >= 0);
    assert(lupine_quota_try_acquire(&child_conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                                    2048));
    assert(!lupine_quota_try_acquire(&child_conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                                     3000));
    assert(lupine_quota_try_acquire(&child_conn, LUPINE_QUOTA_HANDLES, 5));
    char ready = 'R';
    ssize_t w = write(pipefd[1], &ready, 1);
    (void)w;
    close(pipefd[1]);
    // Simulate sudden crash without running any destructors or cleanup.
    _exit(137);
  }
  close(pipefd[1]);
  char ch = 0;
  assert(read(pipefd[0], &ch, 1) == 1 && ch == 'R');
  close(pipefd[0]);

  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);

  // Before parent reaps the slot, the crashed child's usage is still visible.
  std::string before = lupine_quota_render_metrics();
  assert(before.find("identity=\"crashing-child\"") != std::string::npos);
  assert(before.find("quota=\"gpu_memory_bytes\"} 2048") != std::string::npos);
  assert(before.find("quota=\"handles\"} 5") != std::string::npos);

  // Parent crash cleanup releases the slot and accounting while keeping
  // cumulative rejection counters intact.
  lupine_quota_unregister_pid(pid);
  std::string after = lupine_quota_render_metrics();
  assert(after.find("lupine_quota_usage{identity=\"crashing-child\"") ==
         std::string::npos);
  assert(after.find("lupine_quota_session_rejected_total{identity=\"crashing-"
                    "child\",quota=\"gpu_memory_bytes\"} 1") !=
         std::string::npos);

  lupine_quota_shutdown();
}
#endif

} // namespace

int main() {
  test_parsing();
  test_config_and_precedence();
  test_unconfigured_fast_path();
  test_enforcement_tracking_and_metrics();
  test_concurrent_contention();
#ifndef _WIN32
  test_fork_crash_cleanup();
#endif
  std::cout << "quota_test: PASS\n";
  return 0;
}

#ifndef LUPINE_QUOTA_H
#define LUPINE_QUOTA_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct conn_t;

enum lupine_quota_resource : uint32_t {
  LUPINE_QUOTA_GPU_MEMORY_BYTES = 0,
  LUPINE_QUOTA_HOST_STAGING_BYTES = 1,
  LUPINE_QUOTA_HANDLES = 2,
  LUPINE_QUOTA_LANES = 3,
  LUPINE_QUOTA_CALLBACKS = 4,
  LUPINE_QUOTA_SIDECAR_OBJECTS = 5,
  LUPINE_QUOTA_OUTSTANDING_REQUESTS = 6,
  LUPINE_QUOTA_RESOURCE_COUNT = 7,
};

enum class lupine_handle_kind : uint8_t {
  context = 1,
  stream = 2,
  event = 3,
  module = 4,
  library = 5,
  link_state = 6,
  graph = 7,
  graph_exec = 8,
  array = 9,
  mipmapped_array = 10,
  mem_handle = 11,
  mem_pool = 12,
  tex_object = 13,
  surf_object = 14,
  tex_ref = 15,
  external_memory = 16,
  external_semaphore = 17,
  green_ctx = 18,
};

enum class lupine_sidecar_kind : uint8_t {
  device_ioctl_fd = 1,
  shared_host_mapping = 2,
  ipc_broker_fd = 3,
};

constexpr size_t LUPINE_QUOTA_IDENTITY_MAX_BYTES = 256;

struct lupine_quota_limits {
  uint64_t values[LUPINE_QUOTA_RESOURCE_COUNT] = {};
  uint32_t present_mask = 0;

  bool has(lupine_quota_resource resource) const {
    return (present_mask & (1u << static_cast<uint32_t>(resource))) != 0;
  }
  void set(lupine_quota_resource resource, uint64_t value) {
    values[static_cast<uint32_t>(resource)] = value;
    present_mask |= (1u << static_cast<uint32_t>(resource));
  }
  uint64_t get(lupine_quota_resource resource) const {
    return values[static_cast<uint32_t>(resource)];
  }
};

struct lupine_quota_rule {
  std::string pattern;
  lupine_quota_limits limits;
};

struct lupine_quota_config {
  lupine_quota_limits defaults;
  std::vector<lupine_quota_rule> overrides;

  bool any_configured() const;
  lupine_quota_limits resolve(const char *identity) const;
};

struct lupine_quota_alloc_record {
  uint64_t bytes = 0;
  uint64_t context_key = 0;
};

struct lupine_quota_handle_record {
  uint64_t context_key = 0;
  uint64_t aux_gpu_bytes = 0;
  bool found = false;
};

struct lupine_quota_vmm_release_token {
  uint64_t handle = 0;
  uint64_t bytes = 0;
  bool released_handle = false;
  bool released_bytes = false;
};

struct lupine_quota_vmm_unmap_token {
  uint64_t ptr = 0;
  uint64_t size = 0;
  uint64_t handle = 0;
  uint64_t bytes = 0;
  bool found = false;
  bool released_bytes = false;
};

// Fast-path flag: false when no quotas are configured (zero-overhead default).
extern std::atomic<bool> g_lupine_quota_active;

inline bool lupine_quota_enabled() {
  return g_lupine_quota_active.load(std::memory_order_relaxed);
}

const char *lupine_quota_resource_name(lupine_quota_resource resource);
std::string lupine_quota_prometheus_escape(const char *value);

// Parsing helpers.
bool lupine_quota_parse_bytes(const std::string &text, uint64_t *out);
bool lupine_quota_parse_count(const std::string &text, uint64_t *out);
bool lupine_quota_parse_file(const std::string &path,
                             lupine_quota_config *config, std::string *error);
bool lupine_quota_parse_file_text(const std::string &text,
                                  lupine_quota_config *config,
                                  std::string *error);
bool lupine_quota_parse_overrides_string(const std::string &spec,
                                         lupine_quota_config *config,
                                         std::string *error);
bool lupine_quota_load_config_from_env_and_args(int argc, char **argv,
                                                lupine_quota_config *config,
                                                std::string *error);

// Lifecycle.
bool lupine_quota_initialize(const lupine_quota_config &config);
bool lupine_quota_initialize_from_env_and_args(int argc, char **argv,
                                               std::string *error);
void lupine_quota_shutdown();

// Per-session registration and cleanup. Returns false if quotas are configured
// and registration failed (caller must fail closed and reject the session).
bool lupine_quota_register_session(conn_t *conn, const char *identity);
void lupine_quota_unregister_session(conn_t *conn);
void lupine_quota_unregister_pid(int64_t server_pid);

// Low-overhead lock-free acquire/release on the session's shared slot.
bool lupine_quota_try_acquire(conn_t *conn, lupine_quota_resource resource,
                              uint64_t amount, bool record_rejection = true);
void lupine_quota_release(conn_t *conn, lupine_quota_resource resource,
                          uint64_t amount);
void lupine_quota_record_rejection(conn_t *conn,
                                   lupine_quota_resource resource);
uint64_t lupine_quota_current_usage(conn_t *conn,
                                    lupine_quota_resource resource);
uint64_t lupine_quota_effective_limit(conn_t *conn,
                                      lupine_quota_resource resource);

// Race-safe allocation / handle / sidecar tracking. Callers take (remove +
// release) BEFORE invoking driver free/destroy, and restore if the driver call
// fails, preventing a concurrent re-allocation of the same address/handle from
// losing its live record.
void lupine_quota_track_device_alloc(conn_t *conn, uint64_t key, uint64_t bytes,
                                     uint64_t context_key = 0);
lupine_quota_alloc_record lupine_quota_take_device_alloc(conn_t *conn,
                                                         uint64_t key);
void lupine_quota_restore_device_alloc(conn_t *conn, uint64_t key,
                                       const lupine_quota_alloc_record &rec);

void lupine_quota_track_host_alloc(conn_t *conn, uintptr_t key, uint64_t bytes,
                                   uint64_t context_key = 0);
lupine_quota_alloc_record lupine_quota_take_host_alloc(conn_t *conn,
                                                       uintptr_t key);
void lupine_quota_restore_host_alloc(conn_t *conn, uintptr_t key,
                                     const lupine_quota_alloc_record &rec);

void lupine_quota_track_handle(conn_t *conn, lupine_handle_kind kind,
                               uint64_t handle, uint64_t context_key = 0,
                               uint64_t aux_gpu_bytes = 0);
lupine_quota_handle_record lupine_quota_take_handle(conn_t *conn,
                                                    lupine_handle_kind kind,
                                                    uint64_t handle);
void lupine_quota_restore_handle(conn_t *conn, lupine_handle_kind kind,
                                 uint64_t handle,
                                 const lupine_quota_handle_record &rec);

// VMM backing lifecycle: physical GPU memory stays charged until both the
// generic allocation handle is released AND all VA mappings are unmapped.
void lupine_quota_track_vmm_alloc(conn_t *conn, uint64_t handle,
                                  uint64_t bytes);
lupine_quota_vmm_release_token lupine_quota_take_vmm_handle(conn_t *conn,
                                                            uint64_t handle);
void lupine_quota_restore_vmm_handle(
    conn_t *conn, const lupine_quota_vmm_release_token &token);
void lupine_quota_track_vmm_map(conn_t *conn, uint64_t ptr, uint64_t size,
                                uint64_t handle);
lupine_quota_vmm_unmap_token lupine_quota_take_vmm_unmap(conn_t *conn,
                                                         uint64_t ptr);
void lupine_quota_restore_vmm_unmap(conn_t *conn,
                                    const lupine_quota_vmm_unmap_token &token);

// Releases remaining tracked device allocations, host allocations, and handles
// bound to a destroyed/reset context.
void lupine_quota_release_context_resources(conn_t *conn, uint64_t context_key);

void lupine_quota_track_sidecar(conn_t *conn, lupine_sidecar_kind kind,
                                uint64_t handle);
bool lupine_quota_take_sidecar(conn_t *conn, lupine_sidecar_kind kind,
                               uint64_t handle);
void lupine_quota_restore_sidecar(conn_t *conn, lupine_sidecar_kind kind,
                                  uint64_t handle);

// Prometheus exposition format metrics.
std::string lupine_quota_render_metrics();

// RAII reservation guard: releases on destruction unless commit()/release().
class lupine_quota_guard {
public:
  lupine_quota_guard() = default;
  lupine_quota_guard(conn_t *conn, lupine_quota_resource resource,
                     uint64_t amount, bool acquired)
      : conn_(conn), resource_(resource), amount_(acquired ? amount : 0),
        acquired_(acquired) {}
  ~lupine_quota_guard() { release(); }

  lupine_quota_guard(const lupine_quota_guard &) = delete;
  lupine_quota_guard &operator=(const lupine_quota_guard &) = delete;

  lupine_quota_guard(lupine_quota_guard &&other) noexcept
      : conn_(other.conn_), resource_(other.resource_), amount_(other.amount_),
        acquired_(other.acquired_) {
    other.amount_ = 0;
    other.acquired_ = false;
  }

  lupine_quota_guard &operator=(lupine_quota_guard &&other) noexcept {
    if (this != &other) {
      release();
      conn_ = other.conn_;
      resource_ = other.resource_;
      amount_ = other.amount_;
      acquired_ = other.acquired_;
      other.amount_ = 0;
      other.acquired_ = false;
    }
    return *this;
  }

  explicit operator bool() const { return acquired_; }
  uint64_t amount() const { return amount_; }

  void commit() {
    amount_ = 0;
    acquired_ = false;
  }

  void release() {
    if (acquired_ && amount_ != 0) {
      lupine_quota_release(conn_, resource_, amount_);
    }
    amount_ = 0;
    acquired_ = false;
  }

private:
  conn_t *conn_ = nullptr;
  lupine_quota_resource resource_ = LUPINE_QUOTA_GPU_MEMORY_BYTES;
  uint64_t amount_ = 0;
  bool acquired_ = false;
};

inline lupine_quota_guard
lupine_quota_acquire_guard(conn_t *conn, lupine_quota_resource resource,
                           uint64_t amount, bool record_rejection = true) {
  if (!lupine_quota_enabled() || amount == 0) {
    return lupine_quota_guard(conn, resource, 0, true);
  }
  bool ok = lupine_quota_try_acquire(conn, resource, amount, record_rejection);
  return lupine_quota_guard(conn, resource, amount, ok);
}

#endif

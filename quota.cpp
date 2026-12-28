#include "quota.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#include <process.h>
#endif

#include "lupine_log.h"
#include "rpc.h"

std::atomic<bool> g_lupine_quota_active{false};

namespace {

constexpr size_t kMaxQuotaSessions = 4096;
constexpr size_t kMaxQuotaRules = 512;
constexpr size_t kMaxRejectionIdentities = 4096;
constexpr uint32_t kSlotFree = 0;
constexpr uint32_t kSlotActive = 1;

static_assert(std::atomic<uint32_t>::is_always_lock_free &&
                  std::atomic<uint64_t>::is_always_lock_free,
              "quota counters are shared across processes");

constexpr const char *kResourceNames[LUPINE_QUOTA_RESOURCE_COUNT] = {
    "gpu_memory_bytes", "host_staging_bytes",   "handles", "lanes", "callbacks",
    "sidecar_objects",  "outstanding_requests",
};

struct alignas(64) quota_slot {
  std::atomic<uint32_t> state;
  int32_t server_pid;
  char identity[LUPINE_QUOTA_IDENTITY_MAX_BYTES + 1];
  std::atomic<uint64_t> used[LUPINE_QUOTA_RESOURCE_COUNT];
  std::atomic<uint64_t> limit[LUPINE_QUOTA_RESOURCE_COUNT];
};

struct quota_rule_pod {
  char pattern[LUPINE_QUOTA_IDENTITY_MAX_BYTES + 1];
  uint64_t values[LUPINE_QUOTA_RESOURCE_COUNT];
  uint32_t present_mask;
};

struct quota_rejection_entry {
  uint32_t in_use;
  char identity[LUPINE_QUOTA_IDENTITY_MAX_BYTES + 1];
  uint64_t rejected[LUPINE_QUOTA_RESOURCE_COUNT];
};

struct quota_registry {
  uint32_t active_flag;
  uint32_t rule_count;
  uint64_t default_values[LUPINE_QUOTA_RESOURCE_COUNT];
  uint32_t default_present_mask;
  quota_rule_pod rules[kMaxQuotaRules];
  std::atomic<uint64_t> rejected_total[LUPINE_QUOTA_RESOURCE_COUNT];
  std::atomic<uint64_t> dropped_sessions;
#ifndef _WIN32
  pthread_mutex_t registry_mutex;
#endif
  quota_slot slots[kMaxQuotaSessions];
  quota_rejection_entry rejections[kMaxRejectionIdentities];
};

quota_registry *g_registry = nullptr;
std::atomic<int> g_process_slot{-1};
#ifdef _WIN32
std::mutex g_win_registry_mutex;
#endif

// Per-process (or per-slot on Windows) tracking tables for exact release.
struct device_alloc_record {
  uint64_t bytes = 0;
  uint64_t context_key = 0;
};

struct handle_key {
  uint64_t handle = 0;
  uint8_t kind = 0;

  bool operator==(const handle_key &other) const {
    return handle == other.handle && kind == other.kind;
  }
};

struct handle_key_hash {
  size_t operator()(const handle_key &k) const noexcept {
    uint64_t x =
        k.handle ^ (static_cast<uint64_t>(k.kind) * 0x9e3779b97f4a7c15ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<size_t>(x);
  }
};

struct handle_record {
  uint64_t context_key = 0;
  uint64_t aux_gpu_bytes = 0;
};

struct session_tracking_state {
  std::mutex mutex;
  std::unordered_map<uint64_t, device_alloc_record> device_allocs;
  std::unordered_map<uintptr_t, uint64_t> host_allocs;
  std::unordered_map<handle_key, handle_record, handle_key_hash> handles;
  std::unordered_map<handle_key, uint8_t, handle_key_hash> sidecars;
};

std::mutex g_tracking_map_mutex;
std::unordered_map<int, std::unique_ptr<session_tracking_state>>
    g_tracking_by_slot;

session_tracking_state *tracking_for_slot(int slot_index, bool create) {
  if (slot_index < 0) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(g_tracking_map_mutex);
  auto it = g_tracking_by_slot.find(slot_index);
  if (it != g_tracking_by_slot.end()) {
    return it->second.get();
  }
  if (!create) {
    return nullptr;
  }
  auto state = std::make_unique<session_tracking_state>();
  auto *ptr = state.get();
  g_tracking_by_slot.emplace(slot_index, std::move(state));
  return ptr;
}

void erase_tracking_for_slot(int slot_index) {
  if (slot_index < 0) {
    return;
  }
  std::unique_ptr<session_tracking_state> removed;
  {
    std::lock_guard<std::mutex> lock(g_tracking_map_mutex);
    auto it = g_tracking_by_slot.find(slot_index);
    if (it != g_tracking_by_slot.end()) {
      removed = std::move(it->second);
      g_tracking_by_slot.erase(it);
    }
  }
}

#ifndef _WIN32
bool lock_shared_mutex(pthread_mutex_t *mutex) {
  int status = pthread_mutex_lock(mutex);
  if (status == EOWNERDEAD) {
    if (pthread_mutex_consistent(mutex) == 0) {
      return true;
    }
    pthread_mutex_unlock(mutex);
    return false;
  }
  return status == 0;
}

class registry_lock_guard {
public:
  explicit registry_lock_guard(quota_registry *reg)
      : mutex_(reg != nullptr && lock_shared_mutex(&reg->registry_mutex)
                   ? &reg->registry_mutex
                   : nullptr) {}
  ~registry_lock_guard() {
    if (mutex_ != nullptr) {
      pthread_mutex_unlock(mutex_);
    }
  }
  registry_lock_guard(const registry_lock_guard &) = delete;
  registry_lock_guard &operator=(const registry_lock_guard &) = delete;
  explicit operator bool() const { return mutex_ != nullptr; }

private:
  pthread_mutex_t *mutex_;
};
#else
class registry_lock_guard {
public:
  explicit registry_lock_guard(quota_registry *reg) : active_(reg != nullptr) {
    if (active_) {
      g_win_registry_mutex.lock();
    }
  }
  ~registry_lock_guard() {
    if (active_) {
      g_win_registry_mutex.unlock();
    }
  }
  registry_lock_guard(const registry_lock_guard &) = delete;
  registry_lock_guard &operator=(const registry_lock_guard &) = delete;
  explicit operator bool() const { return active_; }

private:
  bool active_;
};
#endif

int32_t current_pid() {
#ifdef _WIN32
  return static_cast<int32_t>(_getpid());
#else
  return static_cast<int32_t>(getpid());
#endif
}

std::string trim(const std::string &input) {
  size_t start = 0;
  while (start < input.size() &&
         std::isspace(static_cast<unsigned char>(input[start]))) {
    ++start;
  }
  size_t end = input.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(input[end - 1]))) {
    --end;
  }
  return input.substr(start, end - start);
}

std::string to_lower(std::string value) {
  for (char &ch : value) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return value;
}

void copy_identity(char (&dst)[LUPINE_QUOTA_IDENTITY_MAX_BYTES + 1],
                   const char *src) {
  std::memset(dst, 0, sizeof(dst));
  if (src == nullptr || src[0] == '\0') {
    return;
  }
  size_t len = strnlen(src, LUPINE_QUOTA_IDENTITY_MAX_BYTES);
  std::memcpy(dst, src, len);
  dst[len] = '\0';
}

bool parse_resource_key(const std::string &raw_key, lupine_quota_resource *out,
                        bool *is_bytes) {
  struct key_entry {
    const char *name;
    lupine_quota_resource resource;
    bool is_bytes;
  };
  static constexpr key_entry kKeys[] = {
      {"gpu_memory_bytes", LUPINE_QUOTA_GPU_MEMORY_BYTES, true},
      {"gpu_memory", LUPINE_QUOTA_GPU_MEMORY_BYTES, true},
      {"max_gpu_memory_bytes", LUPINE_QUOTA_GPU_MEMORY_BYTES, true},
      {"host_staging_bytes", LUPINE_QUOTA_HOST_STAGING_BYTES, true},
      {"host_staging", LUPINE_QUOTA_HOST_STAGING_BYTES, true},
      {"max_host_staging_bytes", LUPINE_QUOTA_HOST_STAGING_BYTES, true},
      {"max_handles", LUPINE_QUOTA_HANDLES, false},
      {"handles", LUPINE_QUOTA_HANDLES, false},
      {"max_lanes", LUPINE_QUOTA_LANES, false},
      {"lanes", LUPINE_QUOTA_LANES, false},
      {"max_callbacks", LUPINE_QUOTA_CALLBACKS, false},
      {"callbacks", LUPINE_QUOTA_CALLBACKS, false},
      {"max_sidecar_objects", LUPINE_QUOTA_SIDECAR_OBJECTS, false},
      {"sidecar_objects", LUPINE_QUOTA_SIDECAR_OBJECTS, false},
      {"max_outstanding_requests", LUPINE_QUOTA_OUTSTANDING_REQUESTS, false},
      {"outstanding_requests", LUPINE_QUOTA_OUTSTANDING_REQUESTS, false},
  };
  std::string key = to_lower(trim(raw_key));
  for (const auto &entry : kKeys) {
    if (key == entry.name) {
      *out = entry.resource;
      *is_bytes = entry.is_bytes;
      return true;
    }
  }
  return false;
}

bool apply_key_value(const std::string &key, const std::string &value,
                     lupine_quota_limits *limits, std::string *error) {
  lupine_quota_resource resource;
  bool is_bytes = false;
  if (!parse_resource_key(key, &resource, &is_bytes)) {
    if (error != nullptr) {
      *error = "Unknown quota key '" + key + "'";
    }
    return false;
  }
  uint64_t parsed = 0;
  bool ok = is_bytes ? lupine_quota_parse_bytes(value, &parsed)
                     : lupine_quota_parse_count(value, &parsed);
  if (!ok) {
    if (error != nullptr) {
      *error = "Invalid value '" + value + "' for quota key '" + key + "'";
    }
    return false;
  }
  limits->set(resource, parsed);
  return true;
}

void merge_rule_into(std::vector<lupine_quota_rule> &rules,
                     const std::string &pattern,
                     const lupine_quota_limits &incoming) {
  for (auto &rule : rules) {
    if (rule.pattern == pattern) {
      for (uint32_t i = 0; i < LUPINE_QUOTA_RESOURCE_COUNT; ++i) {
        auto r = static_cast<lupine_quota_resource>(i);
        if (incoming.has(r)) {
          rule.limits.set(r, incoming.get(r));
        }
      }
      return;
    }
  }
  rules.push_back({pattern, incoming});
}

void merge_limits(lupine_quota_limits *dst, const lupine_quota_limits &src) {
  for (uint32_t i = 0; i < LUPINE_QUOTA_RESOURCE_COUNT; ++i) {
    auto r = static_cast<lupine_quota_resource>(i);
    if (src.has(r)) {
      dst->set(r, src.get(r));
    }
  }
}

// Match an identity against a rule pattern: exact match, or trailing '*'
// prefix wildcard (e.g. "team-a:*" or "*").
bool pattern_matches(const char *pattern, const char *identity, bool *is_exact,
                     size_t *prefix_len) {
  if (pattern == nullptr || pattern[0] == '\0') {
    return false;
  }
  const char *id = identity != nullptr ? identity : "";
  size_t pat_len = std::strlen(pattern);
  if (pattern[pat_len - 1] == '*') {
    size_t plen = pat_len - 1;
    if (std::strncmp(id, pattern, plen) == 0) {
      *is_exact = false;
      *prefix_len = plen;
      return true;
    }
    return false;
  }
  if (std::strcmp(id, pattern) == 0) {
    *is_exact = true;
    *prefix_len = pat_len;
    return true;
  }
  return false;
}

template <typename PatternFn, typename MergeFn>
lupine_quota_limits resolve_rules_impl(lupine_quota_limits result,
                                       size_t rule_count, PatternFn &&pattern,
                                       MergeFn &&merge_rule,
                                       const char *identity) {
  // Apply wildcards in ascending prefix-length order, then exact matches last.
  struct matched_rule {
    size_t index;
    bool exact;
    size_t prefix_len;
  };
  std::vector<matched_rule> matches;
  for (size_t i = 0; i < rule_count; ++i) {
    bool exact = false;
    size_t prefix_len = 0;
    if (pattern_matches(pattern(i), identity, &exact, &prefix_len)) {
      matches.push_back({i, exact, prefix_len});
    }
  }
  std::stable_sort(matches.begin(), matches.end(),
                   [](const matched_rule &a, const matched_rule &b) {
                     return a.exact != b.exact ? !a.exact
                                               : a.prefix_len < b.prefix_len;
                   });
  for (const auto &m : matches) {
    merge_rule(m.index, &result);
  }
  return result;
}

lupine_quota_limits resolve_from_registry_locked(const quota_registry *reg,
                                                 const char *identity) {
  lupine_quota_limits base;
  std::memcpy(base.values, reg->default_values, sizeof(base.values));
  base.present_mask = reg->default_present_mask;
  return resolve_rules_impl(
      base, reg->rule_count, [&](size_t i) { return reg->rules[i].pattern; },
      [&](size_t i, lupine_quota_limits *dst) {
        const quota_rule_pod &rule = reg->rules[i];
        for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
          if ((rule.present_mask & (1u << r)) != 0) {
            dst->set(static_cast<lupine_quota_resource>(r), rule.values[r]);
          }
        }
      },
      identity);
}

int resolve_slot_index(conn_t *conn) {
  if (conn != nullptr && conn->quota_slot >= 0) {
    return conn->quota_slot;
  }
  return g_process_slot.load(std::memory_order_acquire);
}

quota_slot *active_slot_for(conn_t *conn, int *out_slot_index = nullptr) {
  if (g_registry == nullptr) {
    return nullptr;
  }
  int slot_index = resolve_slot_index(conn);
  if (slot_index < 0 || static_cast<size_t>(slot_index) >= kMaxQuotaSessions) {
    return nullptr;
  }
  quota_slot &slot = g_registry->slots[slot_index];
  if (slot.state.load(std::memory_order_acquire) != kSlotActive) {
    return nullptr;
  }
  if (out_slot_index != nullptr) {
    *out_slot_index = slot_index;
  }
  return &slot;
}

void reset_slot_locked(quota_slot &slot) {
  for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
    slot.used[r].store(0, std::memory_order_relaxed);
    slot.limit[r].store(0, std::memory_order_relaxed);
  }
  slot.server_pid = 0;
  std::memset(slot.identity, 0, sizeof(slot.identity));
  slot.state.store(kSlotFree, std::memory_order_release);
}

void record_rejection_in_registry(int slot_index,
                                  lupine_quota_resource resource) {
  if (g_registry == nullptr) {
    return;
  }
  uint32_t r = static_cast<uint32_t>(resource);
  g_registry->rejected_total[r].fetch_add(1, std::memory_order_relaxed);

  registry_lock_guard lock(g_registry);
  if (!lock) {
    return;
  }
  char id[LUPINE_QUOTA_IDENTITY_MAX_BYTES + 1] = {};
  if (slot_index >= 0 && static_cast<size_t>(slot_index) < kMaxQuotaSessions &&
      g_registry->slots[slot_index].state.load(std::memory_order_acquire) ==
          kSlotActive) {
    std::memcpy(id, g_registry->slots[slot_index].identity, sizeof(id));
  }
  if (id[0] == '\0') {
    std::snprintf(id, sizeof(id), "unknown");
  }

  int free_index = -1;
  for (size_t i = 0; i < kMaxRejectionIdentities; ++i) {
    auto &entry = g_registry->rejections[i];
    if (entry.in_use != 0) {
      if (std::strcmp(entry.identity, id) == 0) {
        ++entry.rejected[r];
        return;
      }
    } else if (free_index < 0) {
      free_index = static_cast<int>(i);
    }
  }
  if (free_index >= 0) {
    auto &entry = g_registry->rejections[free_index];
    std::memset(&entry, 0, sizeof(entry));
    entry.in_use = 1;
    copy_identity(entry.identity, id);
    entry.rejected[r] = 1;
  }
}

std::string prometheus_escape(const char *value) {
  std::string result;
  if (value == nullptr) {
    return result;
  }
  for (const unsigned char *cursor =
           reinterpret_cast<const unsigned char *>(value);
       *cursor != '\0'; ++cursor) {
    if (*cursor == '\\') {
      result += "\\\\";
    } else if (*cursor == '"') {
      result += "\\\"";
    } else if (*cursor == '\n') {
      result += "\\n";
    } else if (*cursor >= 0x20 && *cursor != 0x7f) {
      result.push_back(static_cast<char>(*cursor));
    }
  }
  return result;
}

std::string prom_label(const char *name, const char *value) {
  return std::string(name) + "=\"" + prometheus_escape(value) + "\"";
}

bool has_any_nonzero_limit(const lupine_quota_limits &limits) {
  for (uint32_t i = 0; i < LUPINE_QUOTA_RESOURCE_COUNT; ++i) {
    if (limits.values[i] != 0) {
      return true;
    }
  }
  return false;
}

} // namespace

bool lupine_quota_config::any_configured() const {
  if (has_any_nonzero_limit(defaults)) {
    return true;
  }
  for (const auto &rule : overrides) {
    if (has_any_nonzero_limit(rule.limits)) {
      return true;
    }
  }
  return false;
}

lupine_quota_limits lupine_quota_config::resolve(const char *identity) const {
  return resolve_rules_impl(
      defaults, overrides.size(),
      [&](size_t i) { return overrides[i].pattern.c_str(); },
      [&](size_t i, lupine_quota_limits *dst) {
        merge_limits(dst, overrides[i].limits);
      },
      identity);
}

const char *lupine_quota_resource_name(lupine_quota_resource resource) {
  uint32_t index = static_cast<uint32_t>(resource);
  return index < LUPINE_QUOTA_RESOURCE_COUNT ? kResourceNames[index]
                                             : "unknown";
}

bool lupine_quota_parse_bytes(const std::string &text, uint64_t *out) {
  if (out == nullptr) {
    return false;
  }
  std::string s = trim(text);
  if (s.empty()) {
    return false;
  }
  std::string lower = to_lower(s);
  if (lower == "unlimited" || lower == "none" || lower == "inf") {
    *out = 0;
    return true;
  }
  size_t pos = 0;
  while (pos < lower.size() &&
         std::isdigit(static_cast<unsigned char>(lower[pos]))) {
    ++pos;
  }
  if (pos == 0) {
    return false;
  }
  std::string num_str = lower.substr(0, pos);
  std::string unit = trim(lower.substr(pos));

  errno = 0;
  char *end = nullptr;
  unsigned long long base = std::strtoull(num_str.c_str(), &end, 10);
  if (errno == ERANGE || end == num_str.c_str() || *end != '\0') {
    return false;
  }

  uint64_t multiplier = 1;
  if (unit.empty() || unit == "b") {
    multiplier = 1;
  } else if (unit == "k" || unit == "kb" || unit == "kib") {
    multiplier = 1024ull;
  } else if (unit == "m" || unit == "mb" || unit == "mib") {
    multiplier = 1024ull * 1024ull;
  } else if (unit == "g" || unit == "gb" || unit == "gib") {
    multiplier = 1024ull * 1024ull * 1024ull;
  } else if (unit == "t" || unit == "tb" || unit == "tib") {
    multiplier = 1024ull * 1024ull * 1024ull * 1024ull;
  } else {
    return false;
  }

  if (base > std::numeric_limits<uint64_t>::max() / multiplier) {
    return false;
  }
  *out = static_cast<uint64_t>(base) * multiplier;
  return true;
}

bool lupine_quota_parse_count(const std::string &text, uint64_t *out) {
  if (out == nullptr) {
    return false;
  }
  std::string s = trim(text);
  if (s.empty()) {
    return false;
  }
  std::string lower = to_lower(s);
  if (lower == "unlimited" || lower == "none" || lower == "inf") {
    *out = 0;
    return true;
  }
  for (char ch : lower) {
    if (!std::isdigit(static_cast<unsigned char>(ch))) {
      return false;
    }
  }
  errno = 0;
  char *end = nullptr;
  unsigned long long parsed = std::strtoull(lower.c_str(), &end, 10);
  if (errno == ERANGE || end == lower.c_str() || *end != '\0') {
    return false;
  }
  *out = static_cast<uint64_t>(parsed);
  return true;
}

bool lupine_quota_parse_file_text(const std::string &text,
                                  lupine_quota_config *config,
                                  std::string *error) {
  if (config == nullptr) {
    return false;
  }
  std::istringstream stream(text);
  std::string line;
  size_t line_no = 0;
  bool in_identity = false;
  std::string current_pattern;
  lupine_quota_limits current_limits;

  auto flush_section = [&]() {
    if (in_identity) {
      merge_rule_into(config->overrides, current_pattern, current_limits);
    } else {
      merge_limits(&config->defaults, current_limits);
    }
    current_limits = {};
  };

  while (std::getline(stream, line)) {
    ++line_no;
    std::string trimmed = trim(line);
    if (trimmed.empty() || trimmed[0] == '#' || trimmed[0] == ';') {
      continue;
    }
    if (trimmed.front() == '[' && trimmed.back() == ']') {
      flush_section();
      std::string header = trim(trimmed.substr(1, trimmed.size() - 2));
      std::string lower_header = to_lower(header);
      if (lower_header == "default" || lower_header == "defaults") {
        in_identity = false;
        current_pattern.clear();
        continue;
      }
      if (lower_header.compare(0, 9, "identity:") == 0) {
        current_pattern = trim(header.substr(9));
        if (current_pattern.empty() ||
            current_pattern.size() > LUPINE_QUOTA_IDENTITY_MAX_BYTES) {
          if (error != nullptr) {
            *error =
                "Invalid identity section at line " + std::to_string(line_no);
          }
          return false;
        }
        in_identity = true;
        continue;
      }
      if (error != nullptr) {
        *error = "Unknown section '[" + header + "]' at line " +
                 std::to_string(line_no);
      }
      return false;
    }

    size_t eq = trimmed.find('=');
    if (eq == std::string::npos) {
      if (error != nullptr) {
        *error = "Expected key=value at line " + std::to_string(line_no);
      }
      return false;
    }
    std::string key = trim(trimmed.substr(0, eq));
    std::string value = trim(trimmed.substr(eq + 1));
    // Strip inline comments preceded by whitespace.
    for (size_t i = 0; i < value.size(); ++i) {
      if ((value[i] == '#' || value[i] == ';') && i > 0 &&
          std::isspace(static_cast<unsigned char>(value[i - 1]))) {
        value = trim(value.substr(0, i));
        break;
      }
    }
    std::string kv_err;
    if (!apply_key_value(key, value, &current_limits, &kv_err)) {
      if (error != nullptr) {
        *error = kv_err + " (line " + std::to_string(line_no) + ")";
      }
      return false;
    }
  }
  flush_section();
  return true;
}

bool lupine_quota_parse_file(const std::string &path,
                             lupine_quota_config *config, std::string *error) {
  std::ifstream file(path);
  if (!file.is_open()) {
    if (error != nullptr) {
      *error = "Unable to open quota config file '" + path + "'";
    }
    return false;
  }
  std::ostringstream contents;
  contents << file.rdbuf();
  return lupine_quota_parse_file_text(contents.str(), config, error);
}

bool lupine_quota_parse_overrides_string(const std::string &spec,
                                         lupine_quota_config *config,
                                         std::string *error) {
  if (config == nullptr) {
    return false;
  }
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t semi = spec.find(';', pos);
    std::string rule_str =
        trim(spec.substr(pos, semi == std::string::npos ? semi : semi - pos));
    pos = semi == std::string::npos ? spec.size() : semi + 1;
    if (rule_str.empty()) {
      continue;
    }

    bool is_default = false;
    std::string identity;
    lupine_quota_limits limits;
    bool has_target = false;

    size_t token_pos = 0;
    while (token_pos < rule_str.size()) {
      size_t comma = rule_str.find(',', token_pos);
      std::string token = trim(rule_str.substr(
          token_pos, comma == std::string::npos ? comma : comma - token_pos));
      token_pos = comma == std::string::npos ? rule_str.size() : comma + 1;
      if (token.empty()) {
        continue;
      }
      if (!has_target && to_lower(token) == "default") {
        is_default = true;
        has_target = true;
        continue;
      }
      size_t eq = token.find('=');
      if (eq == std::string::npos) {
        if (error != nullptr) {
          *error = "Invalid quota override token '" + token + "'";
        }
        return false;
      }
      std::string key = trim(token.substr(0, eq));
      std::string value = trim(token.substr(eq + 1));
      if (to_lower(key) == "identity") {
        if (value.empty() || value.size() > LUPINE_QUOTA_IDENTITY_MAX_BYTES) {
          if (error != nullptr) {
            *error = "Invalid identity in quota override '" + rule_str + "'";
          }
          return false;
        }
        identity = value;
        is_default = false;
        has_target = true;
        continue;
      }
      if (!apply_key_value(key, value, &limits, error)) {
        return false;
      }
    }

    if (!has_target) {
      if (error != nullptr) {
        *error =
            "Quota override rule missing 'identity=<pattern>' or 'default': '" +
            rule_str + "'";
      }
      return false;
    }
    if (is_default) {
      merge_limits(&config->defaults, limits);
    } else {
      merge_rule_into(config->overrides, identity, limits);
    }
  }
  return true;
}

bool lupine_quota_load_config_from_env_and_args(int argc, char **argv,
                                                lupine_quota_config *config,
                                                std::string *error) {
  if (config == nullptr) {
    return false;
  }
  *config = {};

  std::string cli_config_path;
  std::vector<std::pair<std::string, std::string>> cli_defaults;
  std::vector<std::string> cli_overrides;

  for (int i = 1; i < argc; ++i) {
    if (argv == nullptr || argv[i] == nullptr) {
      continue;
    }
    std::string arg = argv[i];
    auto take_value = [&](std::string *out_val) -> bool {
      size_t eq = arg.find('=');
      if (eq != std::string::npos) {
        *out_val = arg.substr(eq + 1);
        return true;
      }
      if (i + 1 < argc && argv[i + 1] != nullptr) {
        *out_val = argv[++i];
        return true;
      }
      if (error != nullptr) {
        *error = "Missing value for CLI option '" + arg + "'";
      }
      return false;
    };
    std::string flag_name = arg;
    size_t eq = arg.find('=');
    if (eq != std::string::npos) {
      flag_name = arg.substr(0, eq);
    }

    static constexpr struct {
      const char *flag;
      const char *key;
    } kCliFlags[] = {
        {"--quota-gpu-memory-bytes", "gpu_memory_bytes"},
        {"--quota-gpu-memory", "gpu_memory_bytes"},
        {"--quota-host-staging-bytes", "host_staging_bytes"},
        {"--quota-host-staging", "host_staging_bytes"},
        {"--quota-max-handles", "max_handles"},
        {"--quota-max-lanes", "max_lanes"},
        {"--quota-max-callbacks", "max_callbacks"},
        {"--quota-max-sidecar-objects", "max_sidecar_objects"},
        {"--quota-max-outstanding-requests", "max_outstanding_requests"},
    };

    std::string val;
    if (flag_name == "--quota-config") {
      if (!take_value(&cli_config_path)) {
        return false;
      }
    } else if (flag_name == "--quota-override") {
      if (!take_value(&val)) {
        return false;
      }
      cli_overrides.push_back(std::move(val));
    } else if (flag_name.compare(0, 8, "--quota-") == 0) {
      const char *matched_key = nullptr;
      for (const auto &entry : kCliFlags) {
        if (flag_name == entry.flag) {
          matched_key = entry.key;
          break;
        }
      }
      if (matched_key == nullptr) {
        if (error != nullptr) {
          *error = "Unknown quota CLI option '" + flag_name + "'";
        }
        return false;
      }
      if (!take_value(&val)) {
        return false;
      }
      cli_defaults.emplace_back(matched_key, std::move(val));
    }
  }

  // Layer 1: config file (CLI path takes precedence over env path).
  const char *env_config = std::getenv("LUPINE_QUOTA_CONFIG");
  std::string config_path = !cli_config_path.empty()
                                ? cli_config_path
                                : (env_config != nullptr ? env_config : "");
  if (!config_path.empty()) {
    if (!lupine_quota_parse_file(config_path, config, error)) {
      return false;
    }
  }

  // Layer 2: global env vars override config file [default].
  struct env_binding {
    const char *env_primary;
    const char *env_alias;
    const char *key;
  };
  static constexpr env_binding kEnvBindings[] = {
      {"LUPINE_QUOTA_GPU_MEMORY_BYTES", "LUPINE_QUOTA_GPU_MEMORY",
       "gpu_memory_bytes"},
      {"LUPINE_QUOTA_HOST_STAGING_BYTES", "LUPINE_QUOTA_HOST_STAGING",
       "host_staging_bytes"},
      {"LUPINE_QUOTA_MAX_HANDLES", nullptr, "max_handles"},
      {"LUPINE_QUOTA_MAX_LANES", nullptr, "max_lanes"},
      {"LUPINE_QUOTA_MAX_CALLBACKS", nullptr, "max_callbacks"},
      {"LUPINE_QUOTA_MAX_SIDECAR_OBJECTS", nullptr, "max_sidecar_objects"},
      {"LUPINE_QUOTA_MAX_OUTSTANDING_REQUESTS", nullptr,
       "max_outstanding_requests"},
  };
  for (const auto &binding : kEnvBindings) {
    const char *val = std::getenv(binding.env_primary);
    if ((val == nullptr || val[0] == '\0') && binding.env_alias != nullptr) {
      val = std::getenv(binding.env_alias);
    }
    if (val != nullptr && val[0] != '\0') {
      if (!apply_key_value(binding.key, val, &config->defaults, error)) {
        return false;
      }
    }
  }

  // Layer 2b: inline identity overrides env var.
  if (const char *env_overrides = std::getenv("LUPINE_QUOTA_OVERRIDES")) {
    if (env_overrides[0] != '\0' &&
        !lupine_quota_parse_overrides_string(env_overrides, config, error)) {
      return false;
    }
  }

  // Layer 3: CLI global defaults and overrides take highest precedence.
  for (const auto &[key, val] : cli_defaults) {
    if (!apply_key_value(key, val, &config->defaults, error)) {
      return false;
    }
  }
  for (const auto &spec : cli_overrides) {
    if (!lupine_quota_parse_overrides_string(spec, config, error)) {
      return false;
    }
  }
  return true;
}

bool lupine_quota_initialize(const lupine_quota_config &config) {
  if (g_registry != nullptr) {
    lupine_quota_shutdown();
  }
  if (config.overrides.size() > kMaxQuotaRules) {
    LUPINE_LOG_ERROR("Too many quota override rules ("
                     << config.overrides.size() << " > " << kMaxQuotaRules
                     << ")");
    return false;
  }

#ifndef _WIN32
  void *memory = mmap(nullptr, sizeof(quota_registry), PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED) {
    LUPINE_LOG_ERROR("Unable to allocate quota registry: " << strerror(errno));
    return false;
  }
  g_registry = new (memory) quota_registry();
#else
  g_registry = new (std::nothrow) quota_registry();
  if (g_registry == nullptr) {
    return false;
  }
#endif

#ifndef _WIN32
  pthread_mutexattr_t attrs;
  pthread_mutexattr_init(&attrs);
  pthread_mutexattr_setpshared(&attrs, PTHREAD_PROCESS_SHARED);
  pthread_mutexattr_setrobust(&attrs, PTHREAD_MUTEX_ROBUST);
  pthread_mutex_init(&g_registry->registry_mutex, &attrs);
  pthread_mutexattr_destroy(&attrs);
#endif

  g_registry->default_present_mask = config.defaults.present_mask;
  for (uint32_t i = 0; i < LUPINE_QUOTA_RESOURCE_COUNT; ++i) {
    g_registry->default_values[i] = config.defaults.values[i];
  }
  g_registry->rule_count = static_cast<uint32_t>(config.overrides.size());
  for (size_t i = 0; i < config.overrides.size(); ++i) {
    auto &dst = g_registry->rules[i];
    copy_identity(dst.pattern, config.overrides[i].pattern.c_str());
    dst.present_mask = config.overrides[i].limits.present_mask;
    for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
      dst.values[r] = config.overrides[i].limits.values[r];
    }
  }

  bool active = config.any_configured();
  g_registry->active_flag = active ? 1u : 0u;
  g_lupine_quota_active.store(active, std::memory_order_release);
  g_process_slot.store(-1, std::memory_order_release);
  return true;
}

bool lupine_quota_initialize_from_env_and_args(int argc, char **argv,
                                               std::string *error) {
  lupine_quota_config config;
  if (!lupine_quota_load_config_from_env_and_args(argc, argv, &config, error)) {
    return false;
  }
  return lupine_quota_initialize(config);
}

void lupine_quota_shutdown() {
  g_lupine_quota_active.store(false, std::memory_order_release);
  g_process_slot.store(-1, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(g_tracking_map_mutex);
    g_tracking_by_slot.clear();
  }
  if (g_registry == nullptr) {
    return;
  }
#ifndef _WIN32
  pthread_mutex_destroy(&g_registry->registry_mutex);
  g_registry->~quota_registry();
  munmap(g_registry, sizeof(quota_registry));
#else
  delete g_registry;
#endif
  g_registry = nullptr;
}

int lupine_quota_register_session(conn_t *conn, const char *identity) {
  if (conn != nullptr) {
    conn->quota_slot = -1;
  }
  // Support embedded single-connection entrypoints
  // (lupine_server_serve_connection_v1 or LUPINE_CONNECTION_FD) that bypass
  // lupine_server_main().
  if (g_registry == nullptr) {
    std::string err;
    if (!lupine_quota_initialize_from_env_and_args(0, nullptr, &err)) {
      LUPINE_LOG_ERROR("Quota initialization failed: " << err);
      return -1;
    }
  }
  if (!lupine_quota_enabled()) {
    return -1;
  }

  registry_lock_guard lock(g_registry);
  if (!lock) {
    return -1;
  }

  int32_t pid = current_pid();
  char effective_id[LUPINE_QUOTA_IDENTITY_MAX_BYTES + 1] = {};
  if (identity != nullptr && identity[0] != '\0') {
    copy_identity(effective_id, identity);
  } else {
    std::snprintf(effective_id, sizeof(effective_id), "session:%d", pid);
  }

  lupine_quota_limits resolved =
      resolve_from_registry_locked(g_registry, effective_id);

  for (size_t i = 0; i < kMaxQuotaSessions; ++i) {
    quota_slot &slot = g_registry->slots[i];
    if (slot.state.load(std::memory_order_acquire) != kSlotFree) {
      continue;
    }
    slot.server_pid = pid;
    copy_identity(slot.identity, effective_id);
    for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
      slot.used[r].store(0, std::memory_order_relaxed);
      slot.limit[r].store(resolved.values[r], std::memory_order_relaxed);
    }
    slot.state.store(kSlotActive, std::memory_order_release);
    int idx = static_cast<int>(i);
    if (conn != nullptr) {
      conn->quota_slot = idx;
    }
#ifndef _WIN32
    g_process_slot.store(idx, std::memory_order_release);
#endif
    (void)tracking_for_slot(idx, true);
    return idx;
  }
  g_registry->dropped_sessions.fetch_add(1, std::memory_order_relaxed);
  return -1;
}

void lupine_quota_update_session_identity(conn_t *conn, const char *identity) {
  if (!lupine_quota_enabled() || g_registry == nullptr || identity == nullptr ||
      identity[0] == '\0') {
    return;
  }
  int slot_index = resolve_slot_index(conn);
  if (slot_index < 0 || static_cast<size_t>(slot_index) >= kMaxQuotaSessions) {
    return;
  }
  registry_lock_guard lock(g_registry);
  if (!lock) {
    return;
  }
  quota_slot &slot = g_registry->slots[slot_index];
  if (slot.state.load(std::memory_order_acquire) != kSlotActive) {
    return;
  }
  copy_identity(slot.identity, identity);
  lupine_quota_limits resolved =
      resolve_from_registry_locked(g_registry, slot.identity);
  for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
    slot.limit[r].store(resolved.values[r], std::memory_order_release);
  }
}

void lupine_quota_unregister_session(conn_t *conn) {
  int slot_index = resolve_slot_index(conn);
  if (conn != nullptr) {
    conn->quota_slot = -1;
  }
#ifndef _WIN32
  if (g_process_slot.load(std::memory_order_acquire) == slot_index) {
    g_process_slot.store(-1, std::memory_order_release);
  }
#endif
  erase_tracking_for_slot(slot_index);
  if (g_registry == nullptr || slot_index < 0 ||
      static_cast<size_t>(slot_index) >= kMaxQuotaSessions) {
    return;
  }
  registry_lock_guard lock(g_registry);
  if (!lock) {
    return;
  }
  quota_slot &slot = g_registry->slots[slot_index];
  if (slot.state.load(std::memory_order_acquire) == kSlotActive) {
    reset_slot_locked(slot);
  }
}

void lupine_quota_unregister_pid(int64_t server_pid) {
  if (g_registry == nullptr || server_pid <= 0) {
    return;
  }
  registry_lock_guard lock(g_registry);
  if (!lock) {
    return;
  }
  for (size_t i = 0; i < kMaxQuotaSessions; ++i) {
    quota_slot &slot = g_registry->slots[i];
    if (slot.state.load(std::memory_order_acquire) == kSlotActive &&
        slot.server_pid == server_pid) {
      reset_slot_locked(slot);
    }
  }
}

bool lupine_quota_try_acquire(conn_t *conn, lupine_quota_resource resource,
                              uint64_t amount, bool record_rejection) {
  if (!lupine_quota_enabled() || amount == 0) {
    return true;
  }
  int slot_index = -1;
  quota_slot *slot = active_slot_for(conn, &slot_index);
  if (slot == nullptr) {
    return true;
  }
  uint32_t r = static_cast<uint32_t>(resource);
  uint64_t limit = slot->limit[r].load(std::memory_order_acquire);
  uint64_t current = slot->used[r].load(std::memory_order_relaxed);
  for (;;) {
    if (amount > std::numeric_limits<uint64_t>::max() - current) {
      if (record_rejection) {
        record_rejection_in_registry(slot_index, resource);
      }
      return false;
    }
    uint64_t next = current + amount;
    if (limit != 0 && next > limit) {
      if (record_rejection) {
        record_rejection_in_registry(slot_index, resource);
      }
      return false;
    }
    if (slot->used[r].compare_exchange_weak(current, next,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
      return true;
    }
  }
}

void lupine_quota_release(conn_t *conn, lupine_quota_resource resource,
                          uint64_t amount) {
  if (!lupine_quota_enabled() || amount == 0) {
    return;
  }
  quota_slot *slot = active_slot_for(conn);
  if (slot == nullptr) {
    return;
  }
  uint32_t r = static_cast<uint32_t>(resource);
  uint64_t current = slot->used[r].load(std::memory_order_relaxed);
  for (;;) {
    uint64_t next = current > amount ? current - amount : 0;
    if (slot->used[r].compare_exchange_weak(current, next,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
      return;
    }
  }
}

uint64_t lupine_quota_current_usage(conn_t *conn,
                                    lupine_quota_resource resource) {
  const quota_slot *slot = active_slot_for(conn);
  return slot != nullptr ? slot->used[static_cast<uint32_t>(resource)].load(
                               std::memory_order_acquire)
                         : 0;
}

uint64_t lupine_quota_effective_limit(conn_t *conn,
                                      lupine_quota_resource resource) {
  const quota_slot *slot = active_slot_for(conn);
  return slot != nullptr ? slot->limit[static_cast<uint32_t>(resource)].load(
                               std::memory_order_acquire)
                         : 0;
}

void lupine_quota_track_device_alloc(conn_t *conn, uint64_t key, uint64_t bytes,
                                     uint64_t context_key) {
  if (!lupine_quota_enabled() || key == 0 || bytes == 0) {
    return;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), true);
  if (state == nullptr) {
    return;
  }
  uint64_t replaced_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->device_allocs.find(key);
    if (it != state->device_allocs.end()) {
      replaced_bytes = it->second.bytes;
      it->second = {bytes, context_key};
    } else {
      state->device_allocs.emplace(key,
                                   device_alloc_record{bytes, context_key});
    }
  }
  if (replaced_bytes != 0) {
    lupine_quota_release(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, replaced_bytes);
  }
}

uint64_t lupine_quota_untrack_device_alloc(conn_t *conn, uint64_t key) {
  if (!lupine_quota_enabled() || key == 0) {
    return 0;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), false);
  if (state == nullptr) {
    return 0;
  }
  uint64_t bytes = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->device_allocs.find(key);
    if (it != state->device_allocs.end()) {
      bytes = it->second.bytes;
      state->device_allocs.erase(it);
    }
  }
  if (bytes != 0) {
    lupine_quota_release(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, bytes);
  }
  return bytes;
}

void lupine_quota_track_host_alloc(conn_t *conn, uintptr_t key,
                                   uint64_t bytes) {
  if (!lupine_quota_enabled() || key == 0 || bytes == 0) {
    return;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), true);
  if (state == nullptr) {
    return;
  }
  uint64_t replaced_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->host_allocs.find(key);
    if (it != state->host_allocs.end()) {
      replaced_bytes = it->second;
      it->second = bytes;
    } else {
      state->host_allocs.emplace(key, bytes);
    }
  }
  if (replaced_bytes != 0) {
    lupine_quota_release(conn, LUPINE_QUOTA_HOST_STAGING_BYTES, replaced_bytes);
  }
}

uint64_t lupine_quota_untrack_host_alloc(conn_t *conn, uintptr_t key) {
  if (!lupine_quota_enabled() || key == 0) {
    return 0;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), false);
  if (state == nullptr) {
    return 0;
  }
  uint64_t bytes = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->host_allocs.find(key);
    if (it != state->host_allocs.end()) {
      bytes = it->second;
      state->host_allocs.erase(it);
    }
  }
  if (bytes != 0) {
    lupine_quota_release(conn, LUPINE_QUOTA_HOST_STAGING_BYTES, bytes);
  }
  return bytes;
}

void lupine_quota_track_handle(conn_t *conn, lupine_handle_kind kind,
                               uint64_t handle, uint64_t context_key,
                               uint64_t aux_gpu_bytes) {
  if (!lupine_quota_enabled() || handle == 0) {
    return;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), true);
  if (state == nullptr) {
    return;
  }
  bool duplicate = false;
  uint64_t replaced_gpu_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    handle_key k{handle, static_cast<uint8_t>(kind)};
    auto it = state->handles.find(k);
    if (it != state->handles.end()) {
      duplicate = true;
      replaced_gpu_bytes = it->second.aux_gpu_bytes;
      it->second = {context_key, aux_gpu_bytes};
    } else {
      state->handles.emplace(k, handle_record{context_key, aux_gpu_bytes});
    }
  }
  if (duplicate) {
    lupine_quota_release(conn, LUPINE_QUOTA_HANDLES, 1);
    if (replaced_gpu_bytes != 0) {
      lupine_quota_release(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                           replaced_gpu_bytes);
    }
  }
}

bool lupine_quota_untrack_handle(conn_t *conn, lupine_handle_kind kind,
                                 uint64_t handle,
                                 uint64_t *released_gpu_bytes) {
  if (released_gpu_bytes != nullptr) {
    *released_gpu_bytes = 0;
  }
  if (!lupine_quota_enabled() || handle == 0) {
    return false;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), false);
  if (state == nullptr) {
    return false;
  }
  bool found = false;
  uint64_t aux_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    handle_key k{handle, static_cast<uint8_t>(kind)};
    auto it = state->handles.find(k);
    if (it != state->handles.end()) {
      found = true;
      aux_bytes = it->second.aux_gpu_bytes;
      state->handles.erase(it);
    }
  }
  if (found) {
    lupine_quota_release(conn, LUPINE_QUOTA_HANDLES, 1);
    if (aux_bytes != 0) {
      lupine_quota_release(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES, aux_bytes);
    }
    if (released_gpu_bytes != nullptr) {
      *released_gpu_bytes = aux_bytes;
    }
  }
  return found;
}

void lupine_quota_release_context_resources(conn_t *conn,
                                            uint64_t context_key) {
  if (!lupine_quota_enabled() || context_key == 0) {
    return;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), false);
  if (state == nullptr) {
    return;
  }
  uint64_t released_gpu_bytes = 0;
  uint64_t released_handles = 0;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    for (auto it = state->device_allocs.begin();
         it != state->device_allocs.end();) {
      if (it->second.context_key == context_key) {
        released_gpu_bytes += it->second.bytes;
        it = state->device_allocs.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = state->handles.begin(); it != state->handles.end();) {
      if (it->second.context_key == context_key) {
        released_gpu_bytes += it->second.aux_gpu_bytes;
        ++released_handles;
        it = state->handles.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (released_gpu_bytes != 0) {
    lupine_quota_release(conn, LUPINE_QUOTA_GPU_MEMORY_BYTES,
                         released_gpu_bytes);
  }
  if (released_handles != 0) {
    lupine_quota_release(conn, LUPINE_QUOTA_HANDLES, released_handles);
  }
}

void lupine_quota_track_sidecar(conn_t *conn, lupine_sidecar_kind kind,
                                uint64_t handle) {
  if (!lupine_quota_enabled() || handle == 0) {
    return;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), true);
  if (state == nullptr) {
    return;
  }
  bool duplicate = false;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    handle_key k{handle, static_cast<uint8_t>(kind)};
    duplicate = !state->sidecars.emplace(k, 1).second;
  }
  if (duplicate) {
    lupine_quota_release(conn, LUPINE_QUOTA_SIDECAR_OBJECTS, 1);
  }
}

bool lupine_quota_untrack_sidecar(conn_t *conn, lupine_sidecar_kind kind,
                                  uint64_t handle) {
  if (!lupine_quota_enabled() || handle == 0) {
    return false;
  }
  auto *state = tracking_for_slot(resolve_slot_index(conn), false);
  if (state == nullptr) {
    return false;
  }
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    handle_key k{handle, static_cast<uint8_t>(kind)};
    found = state->sidecars.erase(k) != 0;
  }
  if (found) {
    lupine_quota_release(conn, LUPINE_QUOTA_SIDECAR_OBJECTS, 1);
  }
  return found;
}

std::string lupine_quota_render_metrics() {
  if (g_registry == nullptr) {
    return {};
  }

  struct slot_snap {
    int32_t server_pid = 0;
    std::string identity;
    std::array<uint64_t, LUPINE_QUOTA_RESOURCE_COUNT> used = {};
    std::array<uint64_t, LUPINE_QUOTA_RESOURCE_COUNT> limit = {};
  };
  struct rej_snap {
    std::string identity;
    std::array<uint64_t, LUPINE_QUOTA_RESOURCE_COUNT> rejected = {};
  };

  std::vector<slot_snap> sessions;
  std::vector<rej_snap> session_rejections;
  std::array<uint64_t, LUPINE_QUOTA_RESOURCE_COUNT> rejected_totals = {};
  uint64_t dropped_sessions = 0;
  bool active = false;

  {
    registry_lock_guard lock(g_registry);
    if (!lock) {
      return {};
    }
    active = g_registry->active_flag != 0;
    dropped_sessions =
        g_registry->dropped_sessions.load(std::memory_order_acquire);
    for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
      rejected_totals[r] =
          g_registry->rejected_total[r].load(std::memory_order_acquire);
    }
    for (size_t i = 0; i < kMaxQuotaSessions; ++i) {
      const quota_slot &slot = g_registry->slots[i];
      if (slot.state.load(std::memory_order_acquire) != kSlotActive) {
        continue;
      }
      slot_snap snap;
      snap.server_pid = slot.server_pid;
      snap.identity = slot.identity[0] != '\0' ? slot.identity : "unknown";
      for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
        snap.used[r] = slot.used[r].load(std::memory_order_acquire);
        snap.limit[r] = slot.limit[r].load(std::memory_order_acquire);
      }
      sessions.push_back(std::move(snap));
    }
    for (size_t i = 0; i < kMaxRejectionIdentities; ++i) {
      const auto &entry = g_registry->rejections[i];
      if (entry.in_use == 0) {
        continue;
      }
      rej_snap snap;
      snap.identity = entry.identity[0] != '\0' ? entry.identity : "unknown";
      for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
        snap.rejected[r] = entry.rejected[r];
      }
      session_rejections.push_back(std::move(snap));
    }
  }

  std::ostringstream out;
  out << "# HELP lupine_quota_enabled Whether per-session resource quotas are "
         "configured.\n"
      << "# TYPE lupine_quota_enabled gauge\n"
      << "lupine_quota_enabled " << (active ? 1 : 0) << "\n"
      << "# HELP lupine_quota_dropped_sessions_total Sessions not tracked "
         "because the quota registry was full.\n"
      << "# TYPE lupine_quota_dropped_sessions_total counter\n"
      << "lupine_quota_dropped_sessions_total " << dropped_sessions << "\n"
      << "# HELP lupine_quota_usage Current resource usage for an active "
         "session.\n"
      << "# TYPE lupine_quota_usage gauge\n";
  for (const auto &s : sessions) {
    for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
      out << "lupine_quota_usage{" << prom_label("identity", s.identity.c_str())
          << ",server_pid=\"" << s.server_pid << "\","
          << prom_label("quota", kResourceNames[r]) << "} " << s.used[r]
          << "\n";
    }
  }

  out << "# HELP lupine_quota_limit Configured per-session resource limit "
         "(0 means unlimited).\n"
      << "# TYPE lupine_quota_limit gauge\n";
  for (const auto &s : sessions) {
    for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
      out << "lupine_quota_limit{" << prom_label("identity", s.identity.c_str())
          << ",server_pid=\"" << s.server_pid << "\","
          << prom_label("quota", kResourceNames[r]) << "} " << s.limit[r]
          << "\n";
    }
  }

  out << "# HELP lupine_quota_rejected_total Cumulative operations rejected "
         "by quota type.\n"
      << "# TYPE lupine_quota_rejected_total counter\n";
  for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
    out << "lupine_quota_rejected_total{"
        << prom_label("quota", kResourceNames[r]) << "} " << rejected_totals[r]
        << "\n";
  }

  out << "# HELP lupine_quota_session_rejected_total Cumulative operations "
         "rejected by identity and quota type.\n"
      << "# TYPE lupine_quota_session_rejected_total counter\n";
  for (const auto &entry : session_rejections) {
    for (uint32_t r = 0; r < LUPINE_QUOTA_RESOURCE_COUNT; ++r) {
      if (entry.rejected[r] == 0) {
        continue;
      }
      out << "lupine_quota_session_rejected_total{"
          << prom_label("identity", entry.identity.c_str()) << ","
          << prom_label("quota", kResourceNames[r]) << "} " << entry.rejected[r]
          << "\n";
    }
  }

  return out.str();
}

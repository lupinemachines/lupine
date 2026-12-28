#ifndef LUPINE_WINDRIVER_CONFIG_H
#define LUPINE_WINDRIVER_CONFIG_H

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace lupine::windriver {

enum class ConfigSource {
  None,
  ExplicitArg,
  ProcessEnv,
  ConnectionLibrary,
  UserPersistent,
  MachineRegistry,
  MachineFile,
};

enum class PolicyDecision {
  Allow,
  Unconfigured,
  DisabledByDevicePolicy,
  InvalidConfig,
};

enum class CoexistencePolicy {
  Refuse,
  SideBySide,
};

struct PersistentConfig {
  std::string server;
  bool enabled = true;
  bool allow_user_override = true;
  bool enforce_disable_on_env_override = false;
  uint32_t connect_timeout_ms = 5000;
  uint32_t max_connect_retries = 2;
  uint32_t probe_timeout_ms = 2000;
  std::string workload_id;
  CoexistencePolicy coexistence_policy = CoexistencePolicy::Refuse;
};

struct DevicePolicyState {
  bool admin_enabled = true;
  bool pnp_disabled = false;
  std::string status = "unconfigured";
  std::string device_instance_id;
  std::string endpoint;
  std::string remote_gpu_summary;
  std::string last_error;
  uint64_t last_probe_epoch_ms = 0;

  bool effective_enabled() const { return admin_enabled && !pnp_disabled; }
  bool operator==(const DevicePolicyState &o) const;
  bool operator!=(const DevicePolicyState &o) const { return !(*this == o); }
};

struct ConfigInputs {
  std::optional<std::string> explicit_servers;
  std::optional<std::string> env_lupine_server;
  std::optional<std::string> env_workload_id;
  bool has_connection_library = false;
  std::optional<PersistentConfig> user_config;
  std::optional<PersistentConfig> machine_registry_config;
  std::optional<PersistentConfig> machine_file_config;
  std::optional<DevicePolicyState> device_state;
};

struct ResolvedClientConfig {
  PolicyDecision decision = PolicyDecision::Unconfigured;
  ConfigSource source = ConfigSource::None;
  std::string server;
  std::string workload_id;
  uint32_t connect_timeout_ms = 5000;
  uint32_t max_connect_retries = 2;
  std::string diagnostic;
};

const char *config_source_name(ConfigSource source);
const char *policy_decision_name(PolicyDecision decision);
const char *coexistence_policy_name(CoexistencePolicy policy);
bool parse_coexistence_policy(const std::string &value, CoexistencePolicy *out);

uint32_t clamp_connect_timeout_ms(uint32_t value);
uint32_t clamp_max_connect_retries(uint32_t value);
uint32_t clamp_probe_timeout_ms(uint32_t value);

ResolvedClientConfig resolve_client_config(const ConfigInputs &inputs);

bool parse_persistent_config_json(const std::string &text,
                                  PersistentConfig *out,
                                  std::string *out_error = nullptr);
std::string serialize_persistent_config_json(const PersistentConfig &config);
bool load_persistent_config_file(const std::filesystem::path &path,
                                 PersistentConfig *out,
                                 std::string *out_error = nullptr);
bool save_persistent_config_file(const std::filesystem::path &path,
                                 const PersistentConfig &config,
                                 std::string *out_error = nullptr);

bool parse_device_policy_state_json(const std::string &text,
                                    DevicePolicyState *out,
                                    std::string *out_error = nullptr);
std::string serialize_device_policy_state_json(const DevicePolicyState &state);
bool load_device_policy_state_file(const std::filesystem::path &path,
                                   DevicePolicyState *out,
                                   std::string *out_error = nullptr);
bool save_device_policy_state_file(const std::filesystem::path &path,
                                   const DevicePolicyState &state,
                                   std::string *out_error = nullptr);

ConfigInputs load_runtime_config_inputs(const char *explicit_servers = nullptr);
ResolvedClientConfig
resolve_runtime_client_config(const char *explicit_servers = nullptr);

#ifdef _WIN32
inline constexpr const wchar_t *kWinDriverRegistryPath =
    L"SOFTWARE\\Lupine\\WinDriver";
inline constexpr const wchar_t *kWinDriverDeviceStateRegistryPath =
    L"SOFTWARE\\Lupine\\WinDriver\\DeviceState";

bool load_registry_config(bool machine_scope, PersistentConfig *out);
bool save_registry_config(bool machine_scope, const PersistentConfig &config,
                          std::string *out_error = nullptr);
bool delete_registry_config(bool machine_scope,
                            std::string *out_error = nullptr);
bool load_registry_device_state(DevicePolicyState *out);
bool save_registry_device_state(const DevicePolicyState &state,
                                std::string *out_error = nullptr);
bool delete_registry_device_state(std::string *out_error = nullptr);
#endif

} // namespace lupine::windriver

#endif

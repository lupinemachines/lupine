#include "windriver/core/config.h"
#include "windriver/core/json_util.h"
#include "windriver/core/util.h"

#include <algorithm>
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lupine::windriver {

bool DevicePolicyState::operator==(const DevicePolicyState &o) const {
  return admin_enabled == o.admin_enabled && pnp_disabled == o.pnp_disabled &&
         status == o.status && device_instance_id == o.device_instance_id &&
         endpoint == o.endpoint && remote_gpu_summary == o.remote_gpu_summary &&
         last_error == o.last_error;
}

const char *config_source_name(ConfigSource source) {
  switch (source) {
  case ConfigSource::None:
    return "none";
  case ConfigSource::ExplicitArg:
    return "explicit";
  case ConfigSource::ProcessEnv:
    return "env:LUPINE_SERVER";
  case ConfigSource::ConnectionLibrary:
    return "env:LUPINE_CONNECTION_LIBRARY";
  case ConfigSource::UserPersistent:
    return "user-persistent";
  case ConfigSource::MachineRegistry:
    return "machine-registry";
  case ConfigSource::MachineFile:
    return "machine-file";
  }
  return "unknown";
}

const char *policy_decision_name(PolicyDecision decision) {
  switch (decision) {
  case PolicyDecision::Allow:
    return "allow";
  case PolicyDecision::Unconfigured:
    return "unconfigured";
  case PolicyDecision::DisabledByDevicePolicy:
    return "disabled-by-device-policy";
  case PolicyDecision::InvalidConfig:
    return "invalid-config";
  }
  return "unknown";
}

const char *coexistence_policy_name(CoexistencePolicy policy) {
  return policy == CoexistencePolicy::SideBySide ? "side-by-side" : "refuse";
}

bool parse_coexistence_policy(const std::string &value,
                              CoexistencePolicy *out) {
  if (out == nullptr) {
    return false;
  }
  if (value == "refuse") {
    *out = CoexistencePolicy::Refuse;
    return true;
  }
  if (value == "side-by-side") {
    *out = CoexistencePolicy::SideBySide;
    return true;
  }
  return false;
}

uint32_t clamp_connect_timeout_ms(uint32_t value) {
  return std::clamp<uint32_t>(value, 500u, 60000u);
}

uint32_t clamp_max_connect_retries(uint32_t value) {
  return std::clamp<uint32_t>(value, 0u, 10u);
}

uint32_t clamp_probe_timeout_ms(uint32_t value) {
  return std::clamp<uint32_t>(value, 250u, 15000u);
}

ResolvedClientConfig resolve_client_config(const ConfigInputs &inputs) {
  ResolvedClientConfig result;

  const PersistentConfig *machine = nullptr;
  ConfigSource machine_source = ConfigSource::None;
  if (inputs.machine_registry_config.has_value()) {
    machine = &*inputs.machine_registry_config;
    machine_source = ConfigSource::MachineRegistry;
  } else if (inputs.machine_file_config.has_value()) {
    machine = &*inputs.machine_file_config;
    machine_source = ConfigSource::MachineFile;
  }

  const bool allow_user_override =
      machine != nullptr ? machine->allow_user_override : true;
  const bool enforce_disable_on_env =
      machine != nullptr ? machine->enforce_disable_on_env_override : false;
  const bool machine_disabled = machine != nullptr && !machine->enabled;
  const bool device_disabled = inputs.device_state.has_value() &&
                               !inputs.device_state->effective_enabled();

  if (machine != nullptr) {
    result.connect_timeout_ms =
        clamp_connect_timeout_ms(machine->connect_timeout_ms);
    result.max_connect_retries =
        clamp_max_connect_retries(machine->max_connect_retries);
    result.workload_id = machine->workload_id;
  }

  // 1. Explicit call argument always wins verbatim (parse_endpoints handles
  // syntax).
  if (inputs.explicit_servers.has_value()) {
    result.decision = PolicyDecision::Allow;
    result.source = ConfigSource::ExplicitArg;
    result.server = *inputs.explicit_servers;
    return result;
  }

  // 2. Process env LUPINE_SERVER (even empty "" opts out identically to main).
  if (inputs.env_lupine_server.has_value()) {
    if ((device_disabled || machine_disabled) && enforce_disable_on_env) {
      result.decision = PolicyDecision::DisabledByDevicePolicy;
      result.source = ConfigSource::ProcessEnv;
      result.diagnostic = "Lupine compute device is disabled by machine policy "
                          "(enforce_disable_on_env_override=true)";
      return result;
    }
    if (inputs.env_lupine_server->empty()) {
      result.decision = PolicyDecision::Unconfigured;
      result.source = ConfigSource::ProcessEnv;
      result.diagnostic = "LUPINE_SERVER is explicitly empty";
      return result;
    }
    result.decision = PolicyDecision::Allow;
    result.source = ConfigSource::ProcessEnv;
    result.server = *inputs.env_lupine_server;
    return result;
  }

  // 3. Connection library fallback.
  if (inputs.has_connection_library) {
    result.decision = PolicyDecision::Allow;
    result.source = ConfigSource::ConnectionLibrary;
    return result;
  }

  // Machine-level disable (HKLM Enabled=0) and Device Manager / admin disable
  // MUST apply before consulting HKCU user config.
  if (machine_disabled) {
    result.decision = PolicyDecision::DisabledByDevicePolicy;
    result.source = machine_source;
    result.diagnostic =
        "Lupine Windows driver is disabled in machine configuration";
    return result;
  }
  if (device_disabled) {
    result.decision = PolicyDecision::DisabledByDevicePolicy;
    result.source = machine_source;
    result.diagnostic =
        "Lupine remote compute device is disabled (status=" +
        inputs.device_state->status +
        "); enable it in Device Manager or run 'lupine-windriver device "
        "enable'";
    return result;
  }

  // 4. User persistent config (when permitted by machine policy).
  if (allow_user_override && inputs.user_config.has_value()) {
    const auto &user = *inputs.user_config;
    if (!user.enabled) {
      result.decision = PolicyDecision::DisabledByDevicePolicy;
      result.source = ConfigSource::UserPersistent;
      result.diagnostic = "Lupine Windows driver is disabled in user config";
      return result;
    }
    std::string server = trim(user.server);
    if (!server.empty()) {
      std::string err;
      if (!validate_server_spec(server, &err)) {
        result.decision = PolicyDecision::InvalidConfig;
        result.source = ConfigSource::UserPersistent;
        result.diagnostic = "Invalid user persistent server: " + err;
        return result;
      }
      result.decision = PolicyDecision::Allow;
      result.source = ConfigSource::UserPersistent;
      result.server = std::move(server);
      result.connect_timeout_ms =
          clamp_connect_timeout_ms(user.connect_timeout_ms);
      result.max_connect_retries =
          clamp_max_connect_retries(user.max_connect_retries);
      if (!user.workload_id.empty()) {
        result.workload_id = user.workload_id;
      }
      return result;
    }
  }

  // 5. Machine persistent config.
  if (machine != nullptr) {
    std::string server = trim(machine->server);
    if (!server.empty()) {
      std::string err;
      if (!validate_server_spec(server, &err)) {
        result.decision = PolicyDecision::InvalidConfig;
        result.source = machine_source;
        result.diagnostic = "Invalid machine persistent server: " + err;
        return result;
      }
      result.decision = PolicyDecision::Allow;
      result.source = machine_source;
      result.server = std::move(server);
      return result;
    }
  }

  result.decision = PolicyDecision::Unconfigured;
  result.source = ConfigSource::None;
  result.diagnostic = "No Lupine server configured (set LUPINE_SERVER or run "
                      "'lupine-windriver configure --server <host:port>')";
  return result;
}

bool parse_persistent_config_json(const std::string &text,
                                  PersistentConfig *out,
                                  std::string *out_error) {
  if (out == nullptr) {
    return false;
  }
  JsonValue root;
  if (!json_parse(text, &root, out_error) || !root.is_object()) {
    return false;
  }
  PersistentConfig cfg;
  cfg.server = root.get_string("server", "");
  cfg.enabled = root.get_bool("enabled", true);
  cfg.allow_user_override = root.get_bool("allow_user_override", true);
  cfg.enforce_disable_on_env_override =
      root.get_bool("enforce_disable_on_env_override", false);
  cfg.connect_timeout_ms = clamp_connect_timeout_ms(
      static_cast<uint32_t>(root.get_int("connect_timeout_ms", 5000)));
  cfg.max_connect_retries = clamp_max_connect_retries(
      static_cast<uint32_t>(root.get_int("max_connect_retries", 2)));
  cfg.probe_timeout_ms = clamp_probe_timeout_ms(
      static_cast<uint32_t>(root.get_int("probe_timeout_ms", 2000)));
  cfg.workload_id = root.get_string("workload_id", "");
  std::string pol = root.get_string("coexistence_policy", "refuse");
  if (!parse_coexistence_policy(pol, &cfg.coexistence_policy)) {
    if (out_error != nullptr) {
      *out_error = "Invalid coexistence_policy: " + pol;
    }
    return false;
  }
  *out = std::move(cfg);
  return true;
}

std::string serialize_persistent_config_json(const PersistentConfig &config) {
  std::map<std::string, JsonValue> obj;
  obj["server"] = JsonValue::make_string(config.server);
  obj["enabled"] = JsonValue::make_bool(config.enabled);
  obj["allow_user_override"] = JsonValue::make_bool(config.allow_user_override);
  obj["enforce_disable_on_env_override"] =
      JsonValue::make_bool(config.enforce_disable_on_env_override);
  obj["connect_timeout_ms"] =
      JsonValue::make_int(clamp_connect_timeout_ms(config.connect_timeout_ms));
  obj["max_connect_retries"] = JsonValue::make_int(
      clamp_max_connect_retries(config.max_connect_retries));
  obj["probe_timeout_ms"] =
      JsonValue::make_int(clamp_probe_timeout_ms(config.probe_timeout_ms));
  obj["workload_id"] = JsonValue::make_string(config.workload_id);
  obj["coexistence_policy"] = JsonValue::make_string(
      coexistence_policy_name(config.coexistence_policy));
  return json_serialize(JsonValue::make_object(std::move(obj)), 2);
}

bool load_persistent_config_file(const std::filesystem::path &path,
                                 PersistentConfig *out,
                                 std::string *out_error) {
  std::string text;
  return read_file_text(path, &text, out_error) &&
         parse_persistent_config_json(text, out, out_error);
}

bool save_persistent_config_file(const std::filesystem::path &path,
                                 const PersistentConfig &config,
                                 std::string *out_error) {
  return write_file_atomic(path, serialize_persistent_config_json(config),
                           out_error);
}

bool parse_device_policy_state_json(const std::string &text,
                                    DevicePolicyState *out,
                                    std::string *out_error) {
  if (out == nullptr) {
    return false;
  }
  JsonValue root;
  if (!json_parse(text, &root, out_error) || !root.is_object()) {
    return false;
  }
  DevicePolicyState state;
  state.admin_enabled = root.get_bool("admin_enabled", true);
  state.pnp_disabled = root.get_bool("pnp_disabled", false);
  state.status = root.get_string("status", "unconfigured");
  state.device_instance_id = root.get_string("device_instance_id", "");
  state.endpoint = root.get_string("endpoint", "");
  state.remote_gpu_summary = root.get_string("remote_gpu_summary", "");
  state.last_error = root.get_string("last_error", "");
  state.last_probe_epoch_ms = static_cast<uint64_t>(
      std::max<int64_t>(0, root.get_int("last_probe_epoch_ms", 0)));
  *out = std::move(state);
  return true;
}

std::string serialize_device_policy_state_json(const DevicePolicyState &state) {
  std::map<std::string, JsonValue> obj;
  obj["admin_enabled"] = JsonValue::make_bool(state.admin_enabled);
  obj["pnp_disabled"] = JsonValue::make_bool(state.pnp_disabled);
  obj["status"] = JsonValue::make_string(state.status);
  obj["device_instance_id"] = JsonValue::make_string(state.device_instance_id);
  obj["endpoint"] = JsonValue::make_string(state.endpoint);
  obj["remote_gpu_summary"] = JsonValue::make_string(state.remote_gpu_summary);
  obj["last_error"] = JsonValue::make_string(state.last_error);
  obj["last_probe_epoch_ms"] =
      JsonValue::make_int(static_cast<int64_t>(state.last_probe_epoch_ms));
  return json_serialize(JsonValue::make_object(std::move(obj)), 2);
}

bool load_device_policy_state_file(const std::filesystem::path &path,
                                   DevicePolicyState *out,
                                   std::string *out_error) {
  std::string text;
  return read_file_text(path, &text, out_error) &&
         parse_device_policy_state_json(text, out, out_error);
}

bool save_device_policy_state_file(const std::filesystem::path &path,
                                   const DevicePolicyState &state,
                                   std::string *out_error) {
  return write_file_atomic(path, serialize_device_policy_state_json(state),
                           out_error);
}

#ifdef _WIN32
namespace {

bool reg_read_str(HKEY key, const wchar_t *name, std::string *out) {
  DWORD type = 0, bytes = 0;
  if (RegQueryValueExW(key, name, nullptr, &type, nullptr, &bytes) !=
          ERROR_SUCCESS ||
      (type != REG_SZ && type != REG_EXPAND_SZ) || bytes < sizeof(wchar_t)) {
    return false;
  }
  std::wstring buf(bytes / sizeof(wchar_t), L'\0');
  if (RegQueryValueExW(key, name, nullptr, &type,
                       reinterpret_cast<LPBYTE>(buf.data()),
                       &bytes) != ERROR_SUCCESS) {
    return false;
  }
  while (!buf.empty() && buf.back() == L'\0') {
    buf.pop_back();
  }
  *out = wide_to_utf8(buf);
  return true;
}

bool reg_read_u32(HKEY key, const wchar_t *name, DWORD *out) {
  DWORD type = 0, bytes = sizeof(DWORD), value = 0;
  if (RegQueryValueExW(key, name, nullptr, &type,
                       reinterpret_cast<LPBYTE>(&value),
                       &bytes) != ERROR_SUCCESS ||
      type != REG_DWORD) {
    return false;
  }
  *out = value;
  return true;
}

bool reg_write_str(HKEY key, const wchar_t *name, const std::string &value) {
  std::wstring w = utf8_to_wide(value);
  return RegSetValueExW(key, name, 0, REG_SZ,
                        reinterpret_cast<const BYTE *>(w.c_str()),
                        static_cast<DWORD>((w.size() + 1) * sizeof(wchar_t))) ==
         ERROR_SUCCESS;
}

bool reg_write_u32(HKEY key, const wchar_t *name, DWORD value) {
  return RegSetValueExW(key, name, 0, REG_DWORD,
                        reinterpret_cast<const BYTE *>(&value),
                        sizeof(DWORD)) == ERROR_SUCCESS;
}

} // namespace

bool load_registry_config(bool machine_scope, PersistentConfig *out) {
  if (out == nullptr) {
    return false;
  }
  HKEY key = nullptr;
  if (RegOpenKeyExW(machine_scope ? HKEY_LOCAL_MACHINE : HKEY_CURRENT_USER,
                    kWinDriverRegistryPath, 0, KEY_READ,
                    &key) != ERROR_SUCCESS) {
    return false;
  }
  PersistentConfig cfg;
  bool any = false;
  std::string s;
  DWORD d = 0;
  if (reg_read_str(key, L"Server", &s)) {
    cfg.server = s;
    any = true;
  }
  if (reg_read_u32(key, L"Enabled", &d)) {
    cfg.enabled = (d != 0);
    any = true;
  }
  if (reg_read_u32(key, L"AllowUserOverride", &d)) {
    cfg.allow_user_override = (d != 0);
    any = true;
  }
  if (reg_read_u32(key, L"EnforceDisableOnEnvOverride", &d)) {
    cfg.enforce_disable_on_env_override = (d != 0);
    any = true;
  }
  if (reg_read_u32(key, L"ConnectTimeoutMs", &d)) {
    cfg.connect_timeout_ms = clamp_connect_timeout_ms(d);
    any = true;
  }
  if (reg_read_u32(key, L"MaxConnectRetries", &d)) {
    cfg.max_connect_retries = clamp_max_connect_retries(d);
    any = true;
  }
  if (reg_read_u32(key, L"ProbeTimeoutMs", &d)) {
    cfg.probe_timeout_ms = clamp_probe_timeout_ms(d);
    any = true;
  }
  if (reg_read_str(key, L"WorkloadId", &s)) {
    cfg.workload_id = s;
    any = true;
  }
  if (reg_read_str(key, L"CoexistencePolicy", &s)) {
    parse_coexistence_policy(s, &cfg.coexistence_policy);
    any = true;
  }
  RegCloseKey(key);
  if (!any) {
    return false;
  }
  *out = std::move(cfg);
  return true;
}

bool save_registry_config(bool machine_scope, const PersistentConfig &config,
                          std::string *out_error) {
  HKEY key = nullptr;
  LONG rc = RegCreateKeyExW(
      machine_scope ? HKEY_LOCAL_MACHINE : HKEY_CURRENT_USER,
      kWinDriverRegistryPath, 0, nullptr, REG_OPTION_NON_VOLATILE, KEY_WRITE,
      nullptr, &key, nullptr);
  if (rc != ERROR_SUCCESS) {
    if (out_error != nullptr) {
      *out_error = "Registry open failed (error " + std::to_string(rc) + ")";
    }
    return false;
  }
  bool ok =
      reg_write_str(key, L"Server", config.server) &&
      reg_write_u32(key, L"Enabled", config.enabled ? 1u : 0u) &&
      reg_write_u32(key, L"AllowUserOverride",
                    config.allow_user_override ? 1u : 0u) &&
      reg_write_u32(key, L"EnforceDisableOnEnvOverride",
                    config.enforce_disable_on_env_override ? 1u : 0u) &&
      reg_write_u32(key, L"ConnectTimeoutMs",
                    clamp_connect_timeout_ms(config.connect_timeout_ms)) &&
      reg_write_u32(key, L"MaxConnectRetries",
                    clamp_max_connect_retries(config.max_connect_retries)) &&
      reg_write_u32(key, L"ProbeTimeoutMs",
                    clamp_probe_timeout_ms(config.probe_timeout_ms)) &&
      reg_write_str(key, L"WorkloadId", config.workload_id) &&
      reg_write_str(key, L"CoexistencePolicy",
                    coexistence_policy_name(config.coexistence_policy));
  RegCloseKey(key);
  if (!ok && out_error != nullptr) {
    *out_error = "Failed to write registry config values";
  }
  return ok;
}

bool delete_registry_config(bool machine_scope, std::string *out_error) {
  LONG rc =
      RegDeleteTreeW(machine_scope ? HKEY_LOCAL_MACHINE : HKEY_CURRENT_USER,
                     kWinDriverRegistryPath);
  if (rc != ERROR_SUCCESS && rc != ERROR_FILE_NOT_FOUND) {
    if (out_error != nullptr) {
      *out_error = "Registry delete failed (error " + std::to_string(rc) + ")";
    }
    return false;
  }
  return true;
}

bool load_registry_device_state(DevicePolicyState *out) {
  if (out == nullptr) {
    return false;
  }
  HKEY key = nullptr;
  if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, kWinDriverDeviceStateRegistryPath, 0,
                    KEY_READ, &key) != ERROR_SUCCESS) {
    return false;
  }
  DevicePolicyState st;
  bool any = false;
  DWORD d = 0;
  std::string s;
  if (reg_read_u32(key, L"AdminEnabled", &d)) {
    st.admin_enabled = (d != 0);
    any = true;
  }
  if (reg_read_u32(key, L"PnpDisabled", &d)) {
    st.pnp_disabled = (d != 0);
    any = true;
  }
  if (reg_read_str(key, L"Status", &s)) {
    st.status = s;
    any = true;
  }
  if (reg_read_str(key, L"DeviceInstanceId", &s)) {
    st.device_instance_id = s;
    any = true;
  }
  if (reg_read_str(key, L"Endpoint", &s)) {
    st.endpoint = s;
    any = true;
  }
  if (reg_read_str(key, L"RemoteGpuSummary", &s)) {
    st.remote_gpu_summary = s;
    any = true;
  }
  if (reg_read_str(key, L"LastError", &s)) {
    st.last_error = s;
    any = true;
  }
  RegCloseKey(key);
  if (!any) {
    return false;
  }
  *out = std::move(st);
  return true;
}

bool save_registry_device_state(const DevicePolicyState &state,
                                std::string *out_error) {
  HKEY key = nullptr;
  LONG rc = RegCreateKeyExW(
      HKEY_LOCAL_MACHINE, kWinDriverDeviceStateRegistryPath, 0, nullptr,
      REG_OPTION_NON_VOLATILE, KEY_WRITE, nullptr, &key, nullptr);
  if (rc != ERROR_SUCCESS) {
    if (out_error != nullptr) {
      *out_error =
          "DeviceState registry open failed (error " + std::to_string(rc) + ")";
    }
    return false;
  }
  bool ok =
      reg_write_u32(key, L"AdminEnabled", state.admin_enabled ? 1u : 0u) &&
      reg_write_u32(key, L"PnpDisabled", state.pnp_disabled ? 1u : 0u) &&
      reg_write_str(key, L"Status", state.status) &&
      reg_write_str(key, L"DeviceInstanceId", state.device_instance_id) &&
      reg_write_str(key, L"Endpoint", state.endpoint) &&
      reg_write_str(key, L"RemoteGpuSummary", state.remote_gpu_summary) &&
      reg_write_str(key, L"LastError", state.last_error);
  RegCloseKey(key);
  if (!ok && out_error != nullptr) {
    *out_error = "Failed to write DeviceState registry values";
  }
  return ok;
}

bool delete_registry_device_state(std::string *out_error) {
  LONG rc =
      RegDeleteTreeW(HKEY_LOCAL_MACHINE, kWinDriverDeviceStateRegistryPath);
  if (rc != ERROR_SUCCESS && rc != ERROR_FILE_NOT_FOUND) {
    if (out_error != nullptr) {
      *out_error = "DeviceState registry delete failed (error " +
                   std::to_string(rc) + ")";
    }
    return false;
  }
  return true;
}
#endif

ConfigInputs load_runtime_config_inputs(const char *explicit_servers) {
  ConfigInputs inputs;
  if (explicit_servers != nullptr) {
    inputs.explicit_servers = std::string(explicit_servers);
  }
  if (const char *env_server = std::getenv("LUPINE_SERVER")) {
    inputs.env_lupine_server = std::string(env_server);
  }
  if (const char *env_wid = std::getenv("LUPINE_WORKLOAD_ID")) {
    inputs.env_workload_id = std::string(env_wid);
  }
  if (const char *conn_lib = std::getenv("LUPINE_CONNECTION_LIBRARY")) {
    inputs.has_connection_library = (conn_lib[0] != '\0');
  }

  const char *override_cfg = std::getenv("LUPINE_WINDRIVER_CONFIG");
  const char *override_dev = std::getenv("LUPINE_WINDRIVER_DEVICE_STATE");
  if (override_cfg != nullptr && override_cfg[0] != '\0') {
    PersistentConfig cfg;
    if (load_persistent_config_file(override_cfg, &cfg)) {
      inputs.machine_file_config = std::move(cfg);
    }
  }
  if (override_dev != nullptr && override_dev[0] != '\0') {
    DevicePolicyState st;
    if (load_device_policy_state_file(override_dev, &st)) {
      inputs.device_state = std::move(st);
    }
  }

#ifdef _WIN32
  // Single authoritative persistent store on Windows: HKLM/HKCU Registry.
  if (override_cfg == nullptr || override_cfg[0] == '\0') {
    PersistentConfig reg_machine;
    if (load_registry_config(true, &reg_machine)) {
      inputs.machine_registry_config = std::move(reg_machine);
    }
    PersistentConfig reg_user;
    if (load_registry_config(false, &reg_user)) {
      inputs.user_config = std::move(reg_user);
    }
  }
  if (override_dev == nullptr || override_dev[0] == '\0') {
    DevicePolicyState reg_dev;
    if (load_registry_device_state(&reg_dev)) {
      inputs.device_state = std::move(reg_dev);
    }
  }
#endif
  return inputs;
}

ResolvedClientConfig
resolve_runtime_client_config(const char *explicit_servers) {
#ifdef _WIN32
  if (in_windows_loader_callout()) {
    ResolvedClientConfig blocked;
    blocked.decision = PolicyDecision::Unconfigured;
    blocked.diagnostic =
        "Skipped config resolution inside Windows loader callout";
    return blocked;
  }
#endif
  return resolve_client_config(load_runtime_config_inputs(explicit_servers));
}

} // namespace lupine::windriver

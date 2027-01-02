#include "windriver/core/config.h"
#include "windriver/core/util.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

using namespace lupine::windriver;

namespace {

void test_server_validation() {
  std::string err;
  CHECK(validate_server_spec("10.0.0.5:14833", &err));
  CHECK(validate_server_spec("gpu.internal", &err)); // defaults to port 14833
  CHECK(validate_server_spec("gpu.internal:14833,gpu2.internal:14834", &err));
  CHECK(validate_server_spec("[::1]:14833", &err));
  CHECK(!validate_server_spec("", &err));
  CHECK(!validate_server_spec("ftp://gpu.internal:14833", &err));
  CHECK(!validate_server_spec("gpu.internal:0", &err));
  CHECK(!validate_server_spec("gpu.internal:70000", &err));
  CHECK(!validate_server_spec("gpu.internal:14833,", &err));
  CHECK(!validate_server_spec("bad host:14833", &err));

  std::string host, port;
  CHECK(extract_first_host_port("192.168.1.201:15644,backup:14833", &host,
                                &port));
  CHECK(host == "192.168.1.201" && port == "15644");
  CHECK(extract_first_host_port("[2001:db8::1]:14833", &host, &port));
  CHECK(host == "2001:db8::1" && port == "14833");
}

void test_precedence_and_env_passthrough() {
  PersistentConfig machine_file;
  machine_file.server = "file-host:14833";
  PersistentConfig machine_reg;
  machine_reg.server = "reg-host:14833";
  PersistentConfig user_cfg;
  user_cfg.server = "user-host:14833";

  ConfigInputs in;
  in.machine_file_config = machine_file;
  auto r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::Allow);
  CHECK(r.source == ConfigSource::MachineFile);
  CHECK(r.server == "file-host:14833");

  in.machine_registry_config = machine_reg;
  r = resolve_client_config(in);
  CHECK(r.source == ConfigSource::MachineRegistry);
  CHECK(r.server == "reg-host:14833");

  in.user_config = user_cfg;
  r = resolve_client_config(in);
  CHECK(r.source == ConfigSource::UserPersistent);
  CHECK(r.server == "user-host:14833");

  // Machine policy can disallow user overrides.
  in.machine_registry_config->allow_user_override = false;
  r = resolve_client_config(in);
  CHECK(r.source == ConfigSource::MachineRegistry);
  CHECK(r.server == "reg-host:14833");
  in.machine_registry_config->allow_user_override = true;

  // LUPINE_SERVER="" explicitly opts out of persistent config.
  in.env_lupine_server = "";
  r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::Unconfigured);
  CHECK(r.source == ConfigSource::ProcessEnv);

  // Non-empty LUPINE_SERVER passes raw value through to parse_endpoints
  // (e.g. trailing/empty entries behave identically to upstream Lupine).
  in.env_lupine_server = "env-host:14833,";
  r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::Allow);
  CHECK(r.source == ConfigSource::ProcessEnv);
  CHECK(r.server == "env-host:14833,");

  // Explicit servers argument wins over everything.
  in.explicit_servers = "explicit-host:14833";
  r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::Allow);
  CHECK(r.source == ConfigSource::ExplicitArg);
  CHECK(r.server == "explicit-host:14833");
}

void test_hklm_disable_blocks_hkcu_override() {
  // P1 #8 regression: machine-level Enabled=0 in HKLM must NOT be bypassed
  // by an HKCU user config even when allow_user_override is true.
  PersistentConfig machine;
  machine.server = "corp-gpu:14833";
  machine.enabled = false;
  machine.allow_user_override = true;

  PersistentConfig user;
  user.server = "rogue-gpu:14833";
  user.enabled = true;

  ConfigInputs in;
  in.machine_registry_config = machine;
  in.user_config = user;

  auto r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::DisabledByDevicePolicy);
  CHECK(r.server.empty());
}

void test_device_policy_and_env_enforcement() {
  PersistentConfig machine;
  machine.server = "corp-gpu:14833";
  machine.enabled = true;
  machine.enforce_disable_on_env_override = false;

  DevicePolicyState dev;
  dev.admin_enabled = false;
  dev.pnp_disabled = false;

  ConfigInputs in;
  in.machine_registry_config = machine;
  in.device_state = dev;

  auto r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::DisabledByDevicePolicy);

  // PnP disable alone also blocks persistent config even if admin_enabled=true.
  in.device_state->admin_enabled = true;
  in.device_state->pnp_disabled = true;
  r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::DisabledByDevicePolicy);

  // Process env override still allowed unless enforce_disable_on_env_override.
  in.env_lupine_server = "override:14833";
  r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::Allow);
  CHECK(r.source == ConfigSource::ProcessEnv);

  in.machine_registry_config->enforce_disable_on_env_override = true;
  r = resolve_client_config(in);
  CHECK(r.decision == PolicyDecision::DisabledByDevicePolicy);
}

void test_json_round_trip() {
  auto tmp = std::filesystem::temp_directory_path() / "lupine_cfg_test_dir";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp, ec);

  PersistentConfig cfg;
  cfg.server = "10.0.0.5:14833";
  cfg.enabled = true;
  cfg.allow_user_override = false;
  cfg.enforce_disable_on_env_override = true;
  cfg.connect_timeout_ms = 1234;
  cfg.max_connect_retries = 4;
  cfg.probe_timeout_ms = 900;
  cfg.workload_id = "ml-train";
  cfg.coexistence_policy = CoexistencePolicy::SideBySide;

  std::string err;
  CHECK(save_persistent_config_file(tmp / "config.json", cfg, &err));
  PersistentConfig loaded;
  CHECK(load_persistent_config_file(tmp / "config.json", &loaded, &err));
  CHECK(loaded.server == cfg.server);
  CHECK(loaded.enabled == cfg.enabled);
  CHECK(loaded.allow_user_override == cfg.allow_user_override);
  CHECK(loaded.enforce_disable_on_env_override ==
        cfg.enforce_disable_on_env_override);
  CHECK(loaded.connect_timeout_ms == cfg.connect_timeout_ms);
  CHECK(loaded.max_connect_retries == cfg.max_connect_retries);
  CHECK(loaded.probe_timeout_ms == cfg.probe_timeout_ms);
  CHECK(loaded.workload_id == cfg.workload_id);
  CHECK(loaded.coexistence_policy == CoexistencePolicy::SideBySide);

  DevicePolicyState dev;
  dev.admin_enabled = true;
  dev.pnp_disabled = true;
  dev.status = "disabled";
  dev.device_instance_id = "SWD\\LupineCompute\\LupineRemoteCuda_0123456789ab";
  dev.endpoint = "10.0.0.5:14833";
  dev.last_probe_epoch_ms = 999999;

  CHECK(save_device_policy_state_file(tmp / "device_state.json", dev, &err));
  DevicePolicyState dev_loaded;
  CHECK(load_device_policy_state_file(tmp / "device_state.json", &dev_loaded,
                                      &err));
  CHECK(dev_loaded == dev);
  CHECK(!dev_loaded.effective_enabled());

  std::filesystem::remove_all(tmp, ec);
}

} // namespace

int main() {
  test_server_validation();
  test_precedence_and_env_passthrough();
  test_hklm_disable_blocks_hkcu_override();
  test_device_policy_and_env_enforcement();
  test_json_round_trip();
  std::cout << "windriver_config_test PASSED\n";
  return 0;
}

#include "windriver/core/coexistence.h"
#include "windriver/core/config.h"
#include "windriver/core/device_lifecycle.h"
#include "windriver/core/installer.h"
#include "windriver/core/json_util.h"
#include "windriver/core/manifest.h"
#include "windriver/core/sha256.h"
#include "windriver/core/util.h"
#include "windriver/device/swdevice_backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

using namespace lupine::windriver;

void print_usage() {
  std::cout
      << "Usage: lupine-windriver <command> [options]\n\n"
      << "Commands:\n"
      << "  install      Install Lupine Windows CUDA driver from a verified "
         "package\n"
      << "  upgrade      Transactionally upgrade with automatic rollback on "
         "failure\n"
      << "  repair       Recover interrupted installs and re-verify active "
         "files\n"
      << "  rollback     Roll back to the previous backup snapshot\n"
      << "  uninstall    Remove only Lupine-owned files, device, and service\n"
      << "  configure    Update persistent endpoint and connection policy\n"
      << "  status       Show installation, ownership, config, and device "
         "state\n"
      << "  validate     Load installed nvcuda.dll and run remote CUDA saxpy "
         "test\n"
      << "  device       Manage compute device "
         "(register|enable|disable|restart|remove|status)\n"
      << "  manifest     Generate manifest.json with SHA-256 digests for a "
         "package dir\n"
      << "  diagnostics  Collect structured JSON diagnostics\n";
}

struct CommonArgs {
  InstallerPaths paths = default_installer_paths();
  bool custom_paths = false;
  bool json_output = false;
};

bool parse_common_flag(int argc, char **argv, int *index, CommonArgs *common,
                       std::string *out_error) {
  std::string arg(argv[*index]);
  auto need_val = [&]() -> bool {
    if (*index + 1 >= argc) {
      *out_error = "Missing value for " + arg;
      return false;
    }
    return true;
  };
  if (arg == "--system-dir") {
    if (!need_val()) {
      return false;
    }
    common->paths.system_dir = argv[++(*index)];
    common->custom_paths = true;
    return true;
  }
  if (arg == "--state-dir") {
    if (!need_val()) {
      return false;
    }
    common->paths.state_root = argv[++(*index)];
    common->custom_paths = true;
    return true;
  }
  if (arg == "--install-dir") {
    if (!need_val()) {
      return false;
    }
    common->paths.install_dir = argv[++(*index)];
    common->custom_paths = true;
    return true;
  }
  if (arg == "--json") {
    common->json_output = true;
    return true;
  }
  return false;
}

bool unknown_flag(const std::string &arg, const std::string &cmd) {
  std::cerr << "Unknown option for '" << cmd << "': " << arg << "\n";
  return false;
}

void print_operation_result(const OperationResult &res, bool as_json) {
  if (as_json) {
    auto arr = [](const std::vector<std::string> &items) {
      std::vector<JsonValue> v;
      for (const auto &s : items) {
        v.push_back(JsonValue::make_string(s));
      }
      return JsonValue::make_array(std::move(v));
    };
    std::map<std::string, JsonValue> obj;
    obj["ok"] = JsonValue::make_bool(res.ok);
    obj["rolled_back"] = JsonValue::make_bool(res.rolled_back);
    obj["recovered_interrupted"] =
        JsonValue::make_bool(res.recovered_interrupted);
    obj["restart_apps_required"] =
        JsonValue::make_bool(res.restart_apps_required);
    obj["reboot_required"] = JsonValue::make_bool(res.reboot_required);
    obj["mutated_system_dir"] = JsonValue::make_bool(res.mutated_system_dir);
    obj["tx_id"] = JsonValue::make_string(res.tx_id);
    obj["active_version"] = JsonValue::make_string(res.active_version);
    obj["error"] = JsonValue::make_string(res.error);
    obj["installed_files"] = arr(res.installed_files);
    obj["removed_files"] = arr(res.removed_files);
    obj["preserved_foreign_files"] = arr(res.preserved_foreign_files);
    obj["deferred_delete_files"] = arr(res.deferred_delete_files);
    obj["warnings"] = arr(res.warnings);
    std::cout << json_serialize(JsonValue::make_object(std::move(obj)), 2);
    return;
  }
  std::cout << (res.ok ? "OK" : "FAILED");
  if (!res.tx_id.empty()) {
    std::cout << " [" << res.tx_id << "]";
  }
  if (!res.active_version.empty()) {
    std::cout << " version=" << res.active_version;
  }
  std::cout << "\n";
  if (!res.error.empty()) {
    std::cerr << "Error: " << res.error << "\n";
  }
  if (res.rolled_back) {
    std::cout << "Note: Transaction rolled back to restore coherent state.\n";
  }
  for (const auto &w : res.warnings) {
    std::cout << "Warning: " << w << "\n";
  }
  for (const auto &p : res.preserved_foreign_files) {
    std::cout << "Preserved foreign file: " << p << "\n";
  }
  if (res.restart_apps_required) {
    std::cout << "Action required: Restart running CUDA applications.\n";
    for (const auto &proc : res.locking_processes) {
      std::cout << "  In use by: " << proc.name << " (PID " << proc.pid
                << ")\n";
    }
  }
  if (res.reboot_required) {
    std::cout << "Action required: Reboot to remove deferred DLL backups.\n";
  }
}

int cmd_manifest(int argc, char **argv) {
  std::filesystem::path pkg_dir, out_path;
  PackageManifest manifest;
  manifest.architecture = detect_host_environment().architecture;
  manifest.cuda_header_version = "12.5";
  manifest.nvml_header_version = "12.5";

  for (int i = 2; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--dir" && i + 1 < argc) {
      pkg_dir = argv[++i];
    } else if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--version" && i + 1 < argc) {
      manifest.package_version = argv[++i];
    } else if (arg == "--arch" && i + 1 < argc) {
      manifest.architecture = argv[++i];
    } else if (arg == "--cuda-version" && i + 1 < argc) {
      manifest.cuda_header_version = argv[++i];
    } else if (arg == "--nvml-version" && i + 1 < argc) {
      manifest.nvml_header_version = argv[++i];
    } else if (arg == "--min-os-build" && i + 1 < argc) {
      manifest.min_os_build =
          static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else {
      unknown_flag(arg, "manifest");
      return 1;
    }
  }
  if (pkg_dir.empty() || manifest.package_version.empty()) {
    std::cerr << "manifest requires --dir <pkg_dir> and --version <version>\n";
    return 1;
  }
  if (out_path.empty()) {
    out_path = pkg_dir / "manifest.json";
  }

  struct Candidate {
    const char *role;
    bool required;
  };
  const Candidate kRoles[] = {
      {"system32_cuda", true},     {"system32_nvml", false},
      {"install_cli", false},      {"install_svc", false},
      {"installer_script", false},
  };
  std::error_code ec;
  for (const auto &c : kRoles) {
    const char *fname = allowed_filename_for_role(c.role);
    std::filesystem::path full = pkg_dir / fname;
    if (!std::filesystem::exists(full, ec)) {
      if (c.required) {
        std::cerr << "Missing required file: " << full.string() << "\n";
        return 1;
      }
      continue;
    }
    ManifestFileEntry entry;
    entry.name = fname;
    entry.relative_path = fname;
    entry.target_role = c.role;
    entry.required = c.required;
    std::string err;
    if (!sha256_file_hex(full, &entry.sha256, &entry.size_bytes, &err)) {
      std::cerr << err << "\n";
      return 1;
    }
    manifest.files.push_back(std::move(entry));
  }
  std::string save_err;
  if (!save_manifest_file(out_path, manifest, &save_err)) {
    std::cerr << "Failed to write manifest: " << save_err << "\n";
    return 1;
  }
  std::cout << "Wrote manifest: " << out_path.string() << " ("
            << manifest.files.size() << " files)\n";
  return 0;
}

int cmd_install_like(int argc, char **argv, const std::string &mode) {
  CommonArgs common;
  InstallOptions opts;
  bool skip_device = false;
  std::string parse_err;

  for (int i = 2; i < argc; ++i) {
    if (parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      continue;
    }
    if (!parse_err.empty()) {
      std::cerr << parse_err << "\n";
      return 1;
    }
    std::string arg(argv[i]);
    if (arg == "--package" && i + 1 < argc) {
      opts.package_dir = argv[++i];
    } else if (arg == "--server" && i + 1 < argc) {
      opts.server = argv[++i];
    } else if (arg == "--coexistence" && i + 1 < argc) {
      CoexistencePolicy pol;
      if (!parse_coexistence_policy(argv[++i], &pol)) {
        std::cerr
            << "Invalid --coexistence (expected refuse or side-by-side)\n";
        return 1;
      }
      opts.coexistence_policy = pol;
    } else if (arg == "--connect-timeout-ms" && i + 1 < argc) {
      opts.connect_timeout_ms =
          static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--max-retries" && i + 1 < argc) {
      opts.max_connect_retries =
          static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--probe-timeout-ms" && i + 1 < argc) {
      opts.probe_timeout_ms =
          static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--workload-id" && i + 1 < argc) {
      opts.workload_id = argv[++i];
    } else if (arg == "--dry-run") {
      opts.dry_run = true;
    } else if (arg == "--skip-device") {
      skip_device = true;
    } else {
      unknown_flag(arg, mode);
      return 1;
    }
  }
  if (opts.package_dir.empty()) {
    std::cerr << mode << " requires --package <dir>\n";
    return 1;
  }

  const bool system_mode = !common.custom_paths;
#ifdef _WIN32
  opts.use_registry = system_mode;
  opts.enforce_acls = system_mode;
  // Stop service cleanly before upgrading/repairing so lupine-windriver-svc.exe
  // is not locked in place (P1 #8).
  bool stopped_svc = false;
  if (system_mode && !opts.dry_run && (mode == "upgrade" || mode == "repair") &&
      query_windriver_service_state() == "running") {
    std::string stop_err;
    if (!stop_windriver_service(&stop_err)) {
      std::cerr << "Error: " << stop_err << "\n";
      return 1;
    }
    stopped_svc = true;
  }
#else
  (void)skip_device;
  (void)system_mode;
#endif

  DefaultFileMetadataProbe probe(!common.custom_paths);
  WinDriverInstaller installer(common.paths, detect_host_environment(), &probe);
  OperationResult res =
      (mode == "repair")
          ? installer.repair(opts)
          : installer.install_or_upgrade(opts, mode == "upgrade");

#ifdef _WIN32
  if (system_mode && !opts.dry_run) {
    std::filesystem::path svc_exe =
        common.paths.install_dir / "bin" / "lupine-windriver-svc.exe";
    std::error_code ec;
    if (res.ok && !skip_device && std::filesystem::exists(svc_exe, ec)) {
      std::string svc_err;
      if (!install_or_update_windriver_service(svc_exe, &svc_err) ||
          !start_windriver_service(&svc_err)) {
        res.warnings.push_back("Compute device service warning: " + svc_err);
      }
    } else if (!res.ok && stopped_svc) {
      start_windriver_service(nullptr);
    }
  }
#endif

  print_operation_result(res, common.json_output);
  return res.ok ? 0 : 1;
}

int cmd_configure(int argc, char **argv) {
  CommonArgs common;
  std::optional<std::string> server, workload_id;
  std::optional<bool> enabled, allow_user, enforce_env;
  std::optional<uint32_t> timeout_ms, retries, probe_ms;
  bool user_scope = false;
  std::string parse_err;

  for (int i = 2; i < argc; ++i) {
    if (parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      continue;
    }
    if (!parse_err.empty()) {
      std::cerr << parse_err << "\n";
      return 1;
    }
    std::string arg(argv[i]);
    if (arg == "--server" && i + 1 < argc) {
      server = argv[++i];
    } else if (arg == "--enabled" && i + 1 < argc) {
      std::string v(argv[++i]);
      enabled = (v != "false" && v != "0");
    } else if (arg == "--connect-timeout-ms" && i + 1 < argc) {
      timeout_ms = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--max-retries" && i + 1 < argc) {
      retries = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--probe-timeout-ms" && i + 1 < argc) {
      probe_ms = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--allow-user-override" && i + 1 < argc) {
      std::string v(argv[++i]);
      allow_user = (v == "true" || v == "1");
    } else if (arg == "--enforce-disable-on-env" && i + 1 < argc) {
      std::string v(argv[++i]);
      enforce_env = (v == "true" || v == "1");
    } else if (arg == "--workload-id" && i + 1 < argc) {
      workload_id = argv[++i];
    } else if (arg == "--user") {
      user_scope = true;
    } else {
      unknown_flag(arg, "configure");
      return 1;
    }
  }

  if (server.has_value() && !server->empty()) {
    std::string err;
    if (!validate_server_spec(*server, &err)) {
      std::cerr << "Invalid --server: " << err << "\n";
      return 1;
    }
  }

  PersistentConfig cfg;
  const bool use_registry =
#ifdef _WIN32
      (!common.custom_paths || user_scope);
#else
      false;
#endif
#ifdef _WIN32
  if (use_registry) {
    load_registry_config(!user_scope, &cfg);
  } else
#endif
  {
    load_persistent_config_file(common.paths.config_path(), &cfg);
  }
  if (server.has_value()) {
    cfg.server = *server;
  }
  if (enabled.has_value()) {
    cfg.enabled = *enabled;
  }
  if (timeout_ms.has_value()) {
    cfg.connect_timeout_ms = clamp_connect_timeout_ms(*timeout_ms);
  }
  if (retries.has_value()) {
    cfg.max_connect_retries = clamp_max_connect_retries(*retries);
  }
  if (probe_ms.has_value()) {
    cfg.probe_timeout_ms = clamp_probe_timeout_ms(*probe_ms);
  }
  if (allow_user.has_value()) {
    cfg.allow_user_override = *allow_user;
  }
  if (enforce_env.has_value()) {
    cfg.enforce_disable_on_env_override = *enforce_env;
  }
  if (workload_id.has_value()) {
    cfg.workload_id = *workload_id;
  }

  std::string err;
#ifdef _WIN32
  if (use_registry) {
    if (!save_registry_config(!user_scope, cfg, &err)) {
      std::cerr << "Failed to save registry config: " << err << "\n";
      return 1;
    }
  } else
#endif
  {
    if (!save_persistent_config_file(common.paths.config_path(), cfg, &err)) {
      std::cerr << "Failed to save config: " << err << "\n";
      return 1;
    }
  }
  std::cout << "Configured Lupine WinDriver (server="
            << (cfg.server.empty() ? "<unset>" : cfg.server)
            << ", enabled=" << (cfg.enabled ? "true" : "false") << ")\n";
  return 0;
}

int cmd_rollback(int argc, char **argv) {
  CommonArgs common;
  std::string parse_err;
  for (int i = 2; i < argc; ++i) {
    if (!parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      std::cerr << (parse_err.empty()
                        ? ("Unknown option: " + std::string(argv[i]))
                        : parse_err)
                << "\n";
      return 1;
    }
  }
  const bool system_mode = !common.custom_paths;
  DefaultFileMetadataProbe probe(system_mode);
  WinDriverInstaller installer(common.paths, detect_host_environment(), &probe);
  OperationResult res = installer.rollback(system_mode, system_mode);
  print_operation_result(res, common.json_output);
  return res.ok ? 0 : 1;
}

int cmd_uninstall(int argc, char **argv) {
  CommonArgs common;
  UninstallOptions opts;
  std::string parse_err;
  for (int i = 2; i < argc; ++i) {
    if (parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      continue;
    }
    if (!parse_err.empty()) {
      std::cerr << parse_err << "\n";
      return 1;
    }
    std::string arg(argv[i]);
    if (arg == "--purge-config") {
      opts.purge_config = true;
    } else if (arg == "--dry-run") {
      opts.dry_run = true;
    } else {
      unknown_flag(arg, "uninstall");
      return 1;
    }
  }
  const bool system_mode = !common.custom_paths;
#ifdef _WIN32
  opts.use_registry = system_mode;
  opts.enforce_acls = system_mode;
  if (!opts.dry_run && system_mode) {
    std::string svc_err;
    if (!uninstall_windriver_service(&svc_err)) {
      std::cerr << "Warning: " << svc_err << "\n";
    }
    Win32SwDeviceBackend backend;
    PolicyStateStore store(common.paths.device_state_path(), true);
    DeviceLifecycleController ctrl(&backend, nullptr, &store);
    ctrl.remove_all();
  }
#endif
  DefaultFileMetadataProbe probe(system_mode);
  WinDriverInstaller installer(common.paths, detect_host_environment(), &probe);
  OperationResult res = installer.uninstall(opts);
  print_operation_result(res, common.json_output);
  return res.ok ? 0 : 1;
}

int cmd_device(int argc, char **argv) {
  if (argc < 3) {
    std::cerr
        << "device requires: register|enable|disable|restart|remove|status\n";
    return 1;
  }
  std::string sub(argv[2]);
  CommonArgs common;
  std::string parse_err;
  for (int i = 3; i < argc; ++i) {
    if (!parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      std::cerr << (parse_err.empty()
                        ? ("Unknown option: " + std::string(argv[i]))
                        : parse_err)
                << "\n";
      return 1;
    }
  }

  const bool system_mode = !common.custom_paths;
  PersistentConfig cfg;
#ifdef _WIN32
  if (system_mode) {
    load_registry_config(true, &cfg);
  } else
#endif
  {
    load_persistent_config_file(common.paths.config_path(), &cfg);
  }
  PolicyStateStore store(common.paths.device_state_path(), system_mode);
  DevicePolicyState state;
  store.load(&state);

  if (sub == "status") {
    std::map<std::string, JsonValue> obj;
    obj["admin_enabled"] = JsonValue::make_bool(state.admin_enabled);
    obj["pnp_disabled"] = JsonValue::make_bool(state.pnp_disabled);
    obj["status"] = JsonValue::make_string(state.status);
    obj["device_instance_id"] =
        JsonValue::make_string(state.device_instance_id);
    obj["endpoint"] = JsonValue::make_string(
        state.endpoint.empty() ? cfg.server : state.endpoint);
    obj["remote_gpu_summary"] =
        JsonValue::make_string(state.remote_gpu_summary);
    obj["last_error"] = JsonValue::make_string(state.last_error);
#ifdef _WIN32
    obj["service_state"] =
        JsonValue::make_string(query_windriver_service_state());
#endif
    std::cout << json_serialize(JsonValue::make_object(std::move(obj)), 2);
    return 0;
  }

  if (sub == "enable" || sub == "disable") {
    bool enable = (sub == "enable");
    state.admin_enabled = enable;
    state.endpoint = cfg.server;
    if (state.device_instance_id.empty()) {
      state.device_instance_id = build_stable_device_instance_id(cfg.server);
    }
    state.status =
        enable ? (cfg.server.empty() ? "unconfigured" : "offline") : "disabled";
    state.last_error = enable ? "" : "Disabled via lupine-windriver CLI";
    if (enable && !cfg.server.empty()) {
      TcpLupineServerProbe probe;
      ServerProbeResult pr = probe.probe(cfg.server, cfg.probe_timeout_ms);
      state.last_probe_epoch_ms = now_epoch_ms();
      if (pr.reachable) {
        state.status = "online";
        state.remote_gpu_summary = pr.remote_gpu_summary;
      } else {
        state.status = "offline";
        state.last_error = pr.error;
      }
    }
    std::string err;
    if (!store.save(state, &err)) {
      std::cerr << "Failed to save device state: " << err << "\n";
      return 1;
    }
#ifdef _WIN32
    if (system_mode) {
      Win32SwDeviceBackend backend;
      backend.set_pnp_devnode_enabled(state.device_instance_id, enable,
                                      nullptr);
    }
#endif
    std::cout << "Device " << state.device_instance_id << " is now "
              << (enable ? "enabled" : "disabled")
              << " (status=" << state.status << ")\n";
    return 0;
  }

#ifdef _WIN32
  if (sub == "register") {
    std::filesystem::path svc_exe =
        common.paths.install_dir / "bin" / "lupine-windriver-svc.exe";
    std::string err;
    if (!install_or_update_windriver_service(svc_exe, &err) ||
        !start_windriver_service(&err)) {
      std::cerr << "Failed to register/start service: " << err << "\n";
      return 1;
    }
    std::cout << "Registered and started LupineWinDriverSvc\n";
    return 0;
  }
  if (sub == "restart") {
    std::string err;
    if (!stop_windriver_service(&err) || !start_windriver_service(&err)) {
      std::cerr << "Failed to restart service: " << err << "\n";
      return 1;
    }
    std::cout << "Restarted LupineWinDriverSvc\n";
    return 0;
  }
  if (sub == "remove") {
    std::string err;
    if (!uninstall_windriver_service(&err)) {
      std::cerr << "Failed to uninstall service: " << err << "\n";
      return 1;
    }
    Win32SwDeviceBackend backend;
    DeviceLifecycleController ctrl(&backend, nullptr, &store);
    ctrl.remove_all(&err);
    std::cout << "Removed Lupine compute device and service\n";
    return 0;
  }
#endif
  std::cerr << "Unsupported device subcommand: " << sub << "\n";
  return 1;
}

int cmd_status_or_diag(int argc, char **argv, bool is_diag) {
  CommonArgs common;
  std::filesystem::path out_file;
  std::string parse_err;
  for (int i = 2; i < argc; ++i) {
    if (parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      continue;
    }
    if (!parse_err.empty()) {
      std::cerr << parse_err << "\n";
      return 1;
    }
    std::string arg(argv[i]);
    if (is_diag && arg == "--out" && i + 1 < argc) {
      out_file = argv[++i];
    } else {
      unknown_flag(arg, is_diag ? "diagnostics" : "status");
      return 1;
    }
  }

  HostEnvironment host = detect_host_environment();
  const bool system_mode = !common.custom_paths;
  DefaultFileMetadataProbe probe(system_mode);

  std::map<std::string, JsonValue> root;
  root["host"] = JsonValue::make_object({
      {"os", JsonValue::make_string(host.os_name)},
      {"architecture", JsonValue::make_string(host.architecture)},
      {"os_build", JsonValue::make_int(host.os_build)},
  });

  OwnershipDatabase db;
  bool has_db = load_ownership_db_file(common.paths.ownership_db_path(), &db);
  std::vector<JsonValue> shared_checks;
  for (const char *dll : {"nvcuda.dll", "nvml.dll"}) {
    std::filesystem::path p = common.paths.system_dir / dll;
    FileIdentityInfo id;
    FileOwnershipKind kind = classify_target_file(p, db, probe, &id);
    shared_checks.push_back(JsonValue::make_object({
        {"path", JsonValue::make_string(p.string())},
        {"exists", JsonValue::make_bool(id.exists)},
        {"ownership", JsonValue::make_string(file_ownership_kind_name(kind))},
        {"sha256", JsonValue::make_string(id.sha256)},
        {"company", JsonValue::make_string(id.company_name)},
    }));
  }
  root["installation"] = JsonValue::make_object({
      {"installed", JsonValue::make_bool(has_db)},
      {"package_version", JsonValue::make_string(db.package_version)},
      {"coexistence_policy",
       JsonValue::make_string(coexistence_policy_name(db.coexistence_policy))},
      {"local_nvidia_driver_detected",
       JsonValue::make_bool(probe.host_has_local_nvidia_driver())},
      {"shared_system_files", JsonValue::make_array(std::move(shared_checks))},
  });

  ConfigInputs inputs = load_runtime_config_inputs(nullptr);
  if (common.custom_paths) {
    PersistentConfig file_cfg;
    if (load_persistent_config_file(common.paths.config_path(), &file_cfg)) {
      inputs.machine_file_config = file_cfg;
    }
    DevicePolicyState dev_st;
    if (load_device_policy_state_file(common.paths.device_state_path(),
                                      &dev_st)) {
      inputs.device_state = dev_st;
    }
  }
  ResolvedClientConfig resolved = resolve_client_config(inputs);
  root["resolved_config"] = JsonValue::make_object({
      {"decision",
       JsonValue::make_string(policy_decision_name(resolved.decision))},
      {"source", JsonValue::make_string(config_source_name(resolved.source))},
      {"server", JsonValue::make_string(resolved.server)},
      {"diagnostic", JsonValue::make_string(resolved.diagnostic)},
  });

  if (resolved.decision == PolicyDecision::Allow && !resolved.server.empty()) {
    TcpLupineServerProbe tcp;
    ServerProbeResult pr = tcp.probe(resolved.server, 2000);
    root["server_probe"] = JsonValue::make_object({
        {"reachable", JsonValue::make_bool(pr.reachable)},
        {"timed_out", JsonValue::make_bool(pr.timed_out)},
        {"elapsed_ms",
         JsonValue::make_int(static_cast<int64_t>(pr.elapsed_ms))},
        {"error", JsonValue::make_string(pr.error)},
    });
  }

  DevicePolicyState dev_state;
  PolicyStateStore store(common.paths.device_state_path(), system_mode);
  store.load(&dev_state);
  std::map<std::string, JsonValue> dev_obj = {
      {"admin_enabled", JsonValue::make_bool(dev_state.admin_enabled)},
      {"pnp_disabled", JsonValue::make_bool(dev_state.pnp_disabled)},
      {"status", JsonValue::make_string(dev_state.status)},
      {"device_instance_id",
       JsonValue::make_string(dev_state.device_instance_id)},
      {"last_error", JsonValue::make_string(dev_state.last_error)},
  };
#ifdef _WIN32
  dev_obj["service_state"] =
      JsonValue::make_string(query_windriver_service_state());
#endif
  root["device"] = JsonValue::make_object(std::move(dev_obj));

  std::string text = json_serialize(JsonValue::make_object(std::move(root)), 2);
  if (is_diag && !out_file.empty()) {
    std::string err;
    if (!write_file_atomic(out_file, text, &err)) {
      std::cerr << err << "\n";
      return 1;
    }
    std::cout << "Wrote diagnostics to " << out_file.string() << "\n";
    return 0;
  }
  std::cout << text;
  return 0;
}

int cmd_validate(int argc, char **argv) {
  CommonArgs common;
  std::filesystem::path dll_dir;
  std::string server_override;
  std::string parse_err;
  for (int i = 2; i < argc; ++i) {
    if (parse_common_flag(argc, argv, &i, &common, &parse_err)) {
      continue;
    }
    if (!parse_err.empty()) {
      std::cerr << parse_err << "\n";
      return 1;
    }
    std::string arg(argv[i]);
    if (arg == "--dll-dir" && i + 1 < argc) {
      dll_dir = argv[++i];
    } else if (arg == "--server" && i + 1 < argc) {
      server_override = argv[++i];
    } else {
      unknown_flag(arg, "validate");
      return 1;
    }
  }

  if (!server_override.empty()) {
#ifdef _WIN32
    _putenv_s("LUPINE_SERVER", server_override.c_str());
#else
    setenv("LUPINE_SERVER", server_override.c_str(), 1);
#endif
  }

  using CUresult = int;
  using CUdevice = int;
  using CUdeviceptr = uint64_t;
  using CUcontext = void *;
  using CUmodule = void *;
  using CUfunction = void *;
  using CUstream = void *;
  struct CUuuid {
    unsigned char bytes[16];
  };

#ifdef _WIN32
  // Always load the exact absolute installed DLL path (System32\nvcuda.dll or
  // explicit --dll-dir\nvcuda.dll), never bare "nvcuda.dll" which would resolve
  // a package-local copy beside lupine-windriver.exe (P0 #4).
  std::filesystem::path expected_path =
      (dll_dir.empty() ? common.paths.system_dir : dll_dir) / "nvcuda.dll";
  HMODULE handle = LoadLibraryExW(expected_path.c_str(), nullptr,
                                  LOAD_WITH_ALTERED_SEARCH_PATH);
  if (handle == nullptr) {
    std::cerr << "Failed to load " << expected_path.string() << " (Win32 error "
              << GetLastError() << ")\n";
    return 1;
  }
  wchar_t loaded_buf[MAX_PATH] = {};
  GetModuleFileNameW(handle, loaded_buf, MAX_PATH);
  std::string loaded_path = wide_to_utf8(std::wstring(loaded_buf));
  auto sym = [&](const char *name) -> void * {
    return reinterpret_cast<void *>(GetProcAddress(handle, name));
  };
#else
  std::filesystem::path expected_path =
      (dll_dir.empty() ? std::filesystem::path("/usr/lib") : dll_dir) /
      "libcuda.so.1";
  void *handle = dlopen(expected_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    std::cerr << "Failed to load " << expected_path.string() << ": "
              << dlerror() << "\n";
    return 1;
  }
  std::string loaded_path = expected_path.string();
  auto sym = [&](const char *name) -> void * { return dlsym(handle, name); };
#endif

  auto fn_init = reinterpret_cast<CUresult (*)(unsigned int)>(sym("cuInit"));
  auto fn_driver_ver =
      reinterpret_cast<CUresult (*)(int *)>(sym("cuDriverGetVersion"));
  auto fn_count =
      reinterpret_cast<CUresult (*)(int *)>(sym("cuDeviceGetCount"));
  auto fn_get =
      reinterpret_cast<CUresult (*)(CUdevice *, int)>(sym("cuDeviceGet"));
  auto fn_name = reinterpret_cast<CUresult (*)(char *, int, CUdevice)>(
      sym("cuDeviceGetName"));
  auto fn_uuid = reinterpret_cast<CUresult (*)(CUuuid *, CUdevice)>(
      sym("cuDeviceGetUuid_v2") ? sym("cuDeviceGetUuid_v2")
                                : sym("cuDeviceGetUuid"));
  auto fn_ctx_create =
      reinterpret_cast<CUresult (*)(CUcontext *, unsigned int, CUdevice)>(
          sym("cuCtxCreate_v2") ? sym("cuCtxCreate_v2") : sym("cuCtxCreate"));
  auto fn_ctx_destroy = reinterpret_cast<CUresult (*)(CUcontext)>(
      sym("cuCtxDestroy_v2") ? sym("cuCtxDestroy_v2") : sym("cuCtxDestroy"));
  auto fn_alloc = reinterpret_cast<CUresult (*)(CUdeviceptr *, size_t)>(
      sym("cuMemAlloc_v2") ? sym("cuMemAlloc_v2") : sym("cuMemAlloc"));
  auto fn_free = reinterpret_cast<CUresult (*)(CUdeviceptr)>(
      sym("cuMemFree_v2") ? sym("cuMemFree_v2") : sym("cuMemFree"));
  auto fn_htod =
      reinterpret_cast<CUresult (*)(CUdeviceptr, const void *, size_t)>(
          sym("cuMemcpyHtoD_v2") ? sym("cuMemcpyHtoD_v2")
                                 : sym("cuMemcpyHtoD"));
  auto fn_dtoh = reinterpret_cast<CUresult (*)(void *, CUdeviceptr, size_t)>(
      sym("cuMemcpyDtoH_v2") ? sym("cuMemcpyDtoH_v2") : sym("cuMemcpyDtoH"));
  auto fn_mod_load = reinterpret_cast<CUresult (*)(CUmodule *, const void *)>(
      sym("cuModuleLoadData"));
  auto fn_mod_unload =
      reinterpret_cast<CUresult (*)(CUmodule)>(sym("cuModuleUnload"));
  auto fn_mod_func =
      reinterpret_cast<CUresult (*)(CUfunction *, CUmodule, const char *)>(
          sym("cuModuleGetFunction"));
  auto fn_launch = reinterpret_cast<CUresult (*)(
      CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
      unsigned int, unsigned int, unsigned int, CUstream, void **, void **)>(
      sym("cuLaunchKernel"));
  auto fn_sync = reinterpret_cast<CUresult (*)()>(
      sym("cuCtxSynchronize_v2") ? sym("cuCtxSynchronize_v2")
                                 : sym("cuCtxSynchronize"));

  if (!fn_init || !fn_count || !fn_get || !fn_name || !fn_ctx_create ||
      !fn_alloc || !fn_htod || !fn_dtoh || !fn_mod_load || !fn_mod_func ||
      !fn_launch || !fn_sync) {
    std::cerr << "Missing required Driver API exports in " << loaded_path
              << "\n";
    return 1;
  }

  CUresult rc = fn_init(0);
  if (rc != 0) {
    std::cerr << "cuInit(0) failed with CUresult=" << rc << "\n";
    return 1;
  }
  int driver_ver = 0, count = 0;
  if (fn_driver_ver) {
    fn_driver_ver(&driver_ver);
  }
  if (fn_count(&count) != 0 || count <= 0) {
    std::cerr << "No remote CUDA devices available\n";
    return 1;
  }
  CUdevice dev = 0;
  char dev_name[256] = {};
  if (fn_get(&dev, 0) != 0 || fn_name(dev_name, sizeof(dev_name), dev) != 0) {
    std::cerr << "Failed to query remote CUDA device 0\n";
    return 1;
  }
  std::string uuid_str;
  if (fn_uuid) {
    CUuuid uuid = {};
    if (fn_uuid(&uuid, dev) == 0) {
      char buf[64] = {};
      std::snprintf(buf, sizeof(buf),
                    "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%"
                    "02x%02x%02x%02x",
                    uuid.bytes[0], uuid.bytes[1], uuid.bytes[2], uuid.bytes[3],
                    uuid.bytes[4], uuid.bytes[5], uuid.bytes[6], uuid.bytes[7],
                    uuid.bytes[8], uuid.bytes[9], uuid.bytes[10],
                    uuid.bytes[11], uuid.bytes[12], uuid.bytes[13],
                    uuid.bytes[14], uuid.bytes[15]);
      uuid_str = buf;
    }
  }

  CUcontext ctx = nullptr;
  if (fn_ctx_create(&ctx, 0, dev) != 0) {
    std::cerr << "cuCtxCreate failed\n";
    return 1;
  }

  static const char kSaxpyPtx[] = R"ptx(
.version 7.0
.target sm_52
.address_size 64
.visible .entry lupine_saxpy(.param .u64 p_x, .param .u64 p_y, .param .u64 p_out, .param .f32 p_a, .param .u32 p_n) {
  .reg .pred %p<2>; .reg .f32 %f<5>; .reg .b32 %r<5>; .reg .b64 %rd<10>;
  ld.param.u64 %rd1,[p_x]; ld.param.u64 %rd2,[p_y]; ld.param.u64 %rd3,[p_out];
  ld.param.f32 %f1,[p_a]; ld.param.u32 %r1,[p_n];
  mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x;
  mad.lo.s32 %r2,%r2,%r3,%r4; setp.ge.u32 %p1,%r2,%r1; @%p1 bra DONE;
  mul.wide.u32 %rd4,%r2,4; add.s64 %rd5,%rd1,%rd4; add.s64 %rd6,%rd2,%rd4; add.s64 %rd7,%rd3,%rd4;
  ld.global.f32 %f2,[%rd5]; ld.global.f32 %f3,[%rd6]; fma.rn.f32 %f4,%f1,%f2,%f3; st.global.f32 [%rd7],%f4;
DONE: ret;
}
)ptx";

  constexpr uint32_t kN = 1024;
  constexpr size_t kBytes = kN * sizeof(float);
  float alpha = 2.5f;
  uint32_t n_arg = kN;
  std::vector<float> hx(kN), hy(kN), hout(kN, 0.0f);
  for (uint32_t i = 0; i < kN; ++i) {
    hx[i] = static_cast<float>(i) * 0.25f;
    hy[i] = static_cast<float>(kN - i) * 0.5f;
  }

  CUdeviceptr dx = 0, dy = 0, dout = 0;
  CUmodule mod = nullptr;
  CUfunction func = nullptr;
  bool verified = false;
  if (fn_alloc(&dx, kBytes) == 0 && fn_alloc(&dy, kBytes) == 0 &&
      fn_alloc(&dout, kBytes) == 0 && fn_htod(dx, hx.data(), kBytes) == 0 &&
      fn_htod(dy, hy.data(), kBytes) == 0 &&
      fn_mod_load(&mod, kSaxpyPtx) == 0 &&
      fn_mod_func(&func, mod, "lupine_saxpy") == 0) {
    void *params[] = {&dx, &dy, &dout, &alpha, &n_arg};
    if (fn_launch(func, (kN + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, params,
                  nullptr) == 0 &&
        fn_sync() == 0 && fn_dtoh(hout.data(), dout, kBytes) == 0) {
      verified = true;
      for (uint32_t i = 0; i < kN; ++i) {
        if (std::fabs(hout[i] - (alpha * hx[i] + hy[i])) > 1e-4f) {
          verified = false;
          break;
        }
      }
    }
  }
  if (mod && fn_mod_unload) {
    fn_mod_unload(mod);
  }
  if (dx && fn_free) {
    fn_free(dx);
  }
  if (dy && fn_free) {
    fn_free(dy);
  }
  if (dout && fn_free) {
    fn_free(dout);
  }
  if (ctx && fn_ctx_destroy) {
    fn_ctx_destroy(ctx);
  }

  if (common.json_output) {
    std::cout << json_serialize(
        JsonValue::make_object({
            {"ok", JsonValue::make_bool(verified)},
            {"loaded_dll", JsonValue::make_string(loaded_path)},
            {"driver_version", JsonValue::make_int(driver_ver)},
            {"device_count", JsonValue::make_int(count)},
            {"device_name", JsonValue::make_string(dev_name)},
            {"device_uuid", JsonValue::make_string(uuid_str)},
            {"saxpy_elements", JsonValue::make_int(kN)},
        }),
        2);
  } else {
    std::cout << "Validate: " << (verified ? "PASS" : "FAIL") << " ("
              << dev_name << ", dll=" << loaded_path << ")\n";
  }
  return verified ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }
  std::string cmd(argv[1]);
  if (cmd == "-h" || cmd == "--help" || cmd == "help") {
    print_usage();
    return 0;
  }
  if (cmd == "manifest") {
    return cmd_manifest(argc, argv);
  }
  if (cmd == "install" || cmd == "upgrade" || cmd == "repair") {
    return cmd_install_like(argc, argv, cmd);
  }
  if (cmd == "configure") {
    return cmd_configure(argc, argv);
  }
  if (cmd == "rollback") {
    return cmd_rollback(argc, argv);
  }
  if (cmd == "uninstall") {
    return cmd_uninstall(argc, argv);
  }
  if (cmd == "device") {
    return cmd_device(argc, argv);
  }
  if (cmd == "status") {
    return cmd_status_or_diag(argc, argv, false);
  }
  if (cmd == "diagnostics") {
    return cmd_status_or_diag(argc, argv, true);
  }
  if (cmd == "validate") {
    return cmd_validate(argc, argv);
  }
  std::cerr << "Unknown command: " << cmd << "\n";
  print_usage();
  return 1;
}

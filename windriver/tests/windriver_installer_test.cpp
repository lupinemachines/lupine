#include "windriver/core/installer.h"
#include "windriver/core/sha256.h"
#include "windriver/core/util.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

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

void write_text_file(const std::filesystem::path &path,
                     const std::string &content) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::string read_all(const std::filesystem::path &path) {
  std::string out;
  CHECK(read_file_text(path, &out));
  return out;
}

class FakeMetadataProbe : public IFileMetadataProbe {
public:
  bool local_nvidia_service = false;
  std::map<std::string, std::pair<std::string, std::string>> pe_vendor;

  FileIdentityInfo
  inspect_file(const std::filesystem::path &path) const override {
    FileIdentityInfo info;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
      return info;
    }
    info.exists = true;
    info.is_reparse = is_reparse_or_symlink(path);
    if (!info.is_reparse) {
      sha256_file_hex(path, &info.sha256, &info.size_bytes, nullptr);
    }
    auto it = pe_vendor.find(path.filename().string());
    if (it != pe_vendor.end()) {
      info.company_name = it->second.first;
      info.product_name = it->second.second;
    }
    return info;
  }

  bool host_has_local_nvidia_driver() const override {
    return local_nvidia_service;
  }
};

class FakeLockHandler : public IFileLockHandler {
public:
  bool simulate_locked_replace = false;
  bool fail_remove = false;
  DefaultFileLockHandler inner;

  std::vector<LockingProcessInfo>
  find_locking_processes(const std::filesystem::path &) const override {
    if (simulate_locked_replace) {
      return {{4242, "python.exe"}};
    }
    return {};
  }

  bool replace_file_safely(const std::filesystem::path &source,
                           const std::filesystem::path &destination,
                           const std::string &tx_id, bool expect_absent,
                           bool *used_deferred, std::string *deferred_path,
                           std::string *out_error) const override {
    bool ok =
        inner.replace_file_safely(source, destination, tx_id, expect_absent,
                                  used_deferred, deferred_path, out_error);
    if (ok && simulate_locked_replace) {
      if (used_deferred != nullptr) {
        *used_deferred = true;
      }
      if (deferred_path != nullptr) {
        *deferred_path = destination.string() + ".lupine.old." + tx_id;
      }
    }
    return ok;
  }

  bool remove_file_safely(const std::filesystem::path &target,
                          const std::string &tx_id, bool *used_deferred,
                          std::string *deferred_path,
                          std::string *out_error) const override {
    if (fail_remove) {
      if (out_error != nullptr) {
        *out_error = "simulated access denied";
      }
      return false;
    }
    return inner.remove_file_safely(target, tx_id, used_deferred, deferred_path,
                                    out_error);
  }
};

std::filesystem::path make_package(const std::filesystem::path &dir,
                                   const std::string &version,
                                   bool include_nvml = true) {
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  auto add_file = [&](const std::string &name, const std::string &role,
                      bool required, PackageManifest *m) {
    std::string payload = "LUPINE_" + name + "_" + version;
    write_text_file(dir / name, payload);
    std::string hex;
    uint64_t sz = 0;
    CHECK(sha256_file_hex(dir / name, &hex, &sz, nullptr));
    m->files.push_back({name, name, role, hex, sz, required});
  };

  PackageManifest m;
  m.package_version = version;
  m.architecture = "x86_64";
  m.min_os_build = 17763;
  add_file("nvcuda.dll", "system32_cuda", true, &m);
  if (include_nvml) {
    add_file("nvml.dll", "system32_nvml", false, &m);
  }
  add_file("lupine-windriver.exe", "install_cli", true, &m);
  CHECK(save_manifest_file(dir / "manifest.json", m, nullptr));
  return dir;
}

InstallerPaths make_paths(const std::filesystem::path &root) {
  InstallerPaths p;
  p.system_dir = root / "sys32";
  p.install_dir = root / "progfiles";
  p.state_root = root / "progfiles" / "state";
  return p;
}

void test_coexistence_refuse_and_side_by_side() {
  auto root = std::filesystem::temp_directory_path() / "lupine_inst_coex";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  auto pkg = make_package(root / "pkg_v1", "1.0.0");
  auto paths = make_paths(root);
  write_text_file(paths.system_dir / "nvcuda.dll", "REAL_NVIDIA_BINARY");

  FakeMetadataProbe probe;
  probe.pe_vendor["nvcuda.dll"] = {"NVIDIA Corporation", "NVIDIA CUDA Driver"};
  WinDriverInstaller inst(paths, {"windows", "x86_64", 22621}, &probe);

  InstallOptions opts;
  opts.package_dir = pkg;
  opts.server = "10.0.0.5:14833";
  opts.coexistence_policy = CoexistencePolicy::Refuse;
  auto r = inst.install_or_upgrade(opts, false);
  CHECK(!r.ok);
  CHECK(read_all(paths.system_dir / "nvcuda.dll") == "REAL_NVIDIA_BINARY");

  // Side-by-side succeeds without modifying System32.
  opts.coexistence_policy = CoexistencePolicy::SideBySide;
  r = inst.install_or_upgrade(opts, false);
  CHECK(r.ok);
  CHECK(!r.mutated_system_dir);
  CHECK(read_all(paths.system_dir / "nvcuda.dll") == "REAL_NVIDIA_BINARY");
  CHECK(std::filesystem::exists(paths.install_dir / "bin" / "nvcuda.dll"));

  std::filesystem::remove_all(root, ec);
}

void test_p0_1_rollback_preserves_nvidia_replacement() {
  // P0 #1: Install v1 -> NVIDIA replaces System32\nvcuda.dll -> rollback MUST
  // NOT delete or overwrite NVIDIA's file, and MUST consume last_backup.json.
  auto root = std::filesystem::temp_directory_path() / "lupine_inst_p0_1";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  auto pkg1 = make_package(root / "pkg_v1", "1.0.0");
  auto paths = make_paths(root);
  FakeMetadataProbe probe;
  WinDriverInstaller inst(paths, {"windows", "x86_64", 22621}, &probe);

  InstallOptions opts;
  opts.package_dir = pkg1;
  opts.server = "10.0.0.5:14833";
  CHECK(inst.install_or_upgrade(opts, false).ok);
  CHECK(std::filesystem::exists(paths.last_backup_path()));

  // Simulate NVIDIA installing over System32\nvcuda.dll after Lupine v1.
  write_text_file(paths.system_dir / "nvcuda.dll", "NVIDIA_560_DRIVER_DLL");
  probe.pe_vendor["nvcuda.dll"] = {"NVIDIA Corporation", "NVIDIA CUDA Driver"};

  auto rb = inst.rollback();
  CHECK(rb.ok && rb.rolled_back);
  CHECK(read_all(paths.system_dir / "nvcuda.dll") == "NVIDIA_560_DRIVER_DLL");
  CHECK(!rb.preserved_foreign_files.empty());
  CHECK(!std::filesystem::exists(paths.last_backup_path()));

  // Second rollback fails cleanly because last_backup was consumed.
  CHECK(!inst.rollback().ok);

  std::filesystem::remove_all(root, ec);
}

void test_p0_2_early_staging_failure_preserves_live_metadata() {
  // P0 #2: Staging or backing_up failure on upgrade MUST NOT delete or corrupt
  // existing ownership.json, active_manifest.json, or config.json.
  auto root = std::filesystem::temp_directory_path() / "lupine_inst_p0_2";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  auto pkg1 = make_package(root / "pkg_v1", "1.0.0");
  auto pkg2 = make_package(root / "pkg_v2", "2.0.0");
  auto paths = make_paths(root);
  FakeMetadataProbe probe;
  WinDriverInstaller inst(paths, {"windows", "x86_64", 22621}, &probe);

  InstallOptions v1;
  v1.package_dir = pkg1;
  v1.server = "10.0.0.5:14833";
  CHECK(inst.install_or_upgrade(v1, false).ok);

  for (const char *stage : {"staging", "backing_up"}) {
    InstallOptions v2;
    v2.package_dir = pkg2;
    v2.test_fail_stage = stage;
    auto r = inst.install_or_upgrade(v2, true);
    CHECK(!r.ok);
    CHECK(r.rolled_back);
    CHECK(std::filesystem::exists(paths.ownership_db_path()));
    CHECK(std::filesystem::exists(paths.active_manifest_path()));
    CHECK(std::filesystem::exists(paths.config_path()));
    OwnershipDatabase db;
    CHECK(load_ownership_db_file(paths.ownership_db_path(), &db));
    CHECK(db.package_version == "1.0.0");
    CHECK(read_all(paths.system_dir / "nvcuda.dll") ==
          "LUPINE_nvcuda.dll_1.0.0");
  }

  // Also test failure during activating rolls back v2 -> v1 cleanly.
  InstallOptions v2_act;
  v2_act.package_dir = pkg2;
  v2_act.test_fail_stage = "activating";
  auto r = inst.install_or_upgrade(v2_act, true);
  CHECK(!r.ok && r.rolled_back);
  CHECK(read_all(paths.system_dir / "nvcuda.dll") == "LUPINE_nvcuda.dll_1.0.0");
  OwnershipDatabase db;
  CHECK(load_ownership_db_file(paths.ownership_db_path(), &db));
  CHECK(db.package_version == "1.0.0");

  std::filesystem::remove_all(root, ec);
}

void test_p1_8_dry_run_non_mutating_and_upgrade_semantics() {
  auto root = std::filesystem::temp_directory_path() / "lupine_inst_p1_8";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  auto pkg1 = make_package(root / "pkg_v1", "1.0.0", true);
  auto pkg2 = make_package(root / "pkg_v2", "2.0.0", false); // drops nvml.dll
  auto paths = make_paths(root);
  FakeMetadataProbe probe;
  WinDriverInstaller inst(paths, {"windows", "x86_64", 22621}, &probe);

  // Dry-run on fresh state creates NO directories or files.
  InstallOptions dry;
  dry.package_dir = pkg1;
  dry.server = "10.0.0.5:14833";
  dry.dry_run = true;
  CHECK(inst.install_or_upgrade(dry, false).ok);
  CHECK(!std::filesystem::exists(paths.state_dir()));

  // Install v1 with custom admin policy.
  InstallOptions v1;
  v1.package_dir = pkg1;
  v1.server = "10.0.0.5:14833";
  v1.enabled = false;
  v1.allow_user_override = false;
  v1.connect_timeout_ms = 2222;
  CHECK(inst.install_or_upgrade(v1, false).ok);
  CHECK(std::filesystem::exists(paths.system_dir / "nvcuda.dll"));
  CHECK(std::filesystem::exists(paths.system_dir / "nvml.dll"));

  // Plant a pending transaction journal; dry-run MUST NOT run recovery on it!
  write_text_file(paths.transaction_journal_path(),
                  "{\"tx_id\":\"tx-pending\",\"stage\":\"staging\"}");
  dry.package_dir = pkg2;
  CHECK(inst.install_or_upgrade(dry, true).ok);
  CHECK(read_all(paths.transaction_journal_path()).find("\"staging\"") !=
        std::string::npos);

  // Real upgrade to v2 (drops nvml.dll, preserves admin policy when omitted).
  InstallOptions v2;
  v2.package_dir = pkg2;
  auto up = inst.install_or_upgrade(v2, true);
  CHECK(up.ok);
  CHECK(up.recovered_interrupted); // Recovered the planted pending staging tx.
  CHECK(!std::filesystem::exists(paths.system_dir / "nvml.dll")); // No orphan!
  PersistentConfig cfg;
  CHECK(load_persistent_config_file(paths.config_path(), &cfg));
  CHECK(cfg.server == "10.0.0.5:14833");
  CHECK(cfg.enabled == false);
  CHECK(cfg.allow_user_override == false);
  CHECK(cfg.connect_timeout_ms == 2222);

  // Switching refuse -> side-by-side removes previously placed Lupine System32
  // nvcuda.dll so it is not orphaned.
  InstallOptions sbs;
  sbs.package_dir = pkg2;
  sbs.coexistence_policy = CoexistencePolicy::SideBySide;
  auto up_sbs = inst.install_or_upgrade(sbs, true);
  CHECK(up_sbs.ok);
  CHECK(!std::filesystem::exists(paths.system_dir / "nvcuda.dll"));

  // Rollback from side-by-side restores previously dropped Lupine System32 DLL!
  auto rb = inst.rollback();
  CHECK(rb.ok && rb.rolled_back);
  CHECK(std::filesystem::exists(paths.system_dir / "nvcuda.dll"));

  std::filesystem::remove_all(root, ec);
}

void test_p1_8_uninstall_failed_delete_and_foreign_preserve() {
  auto root = std::filesystem::temp_directory_path() / "lupine_inst_uninst";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  auto pkg1 = make_package(root / "pkg_v1", "1.0.0", true);
  auto paths = make_paths(root);
  FakeMetadataProbe probe;
  FakeLockHandler locks;
  WinDriverInstaller inst(paths, {"windows", "x86_64", 22621}, &probe, &locks);

  InstallOptions v1;
  v1.package_dir = pkg1;
  v1.server = "10.0.0.5:14833";
  CHECK(inst.install_or_upgrade(v1, false).ok);

  // Failed uninstall deletion MUST return ok=false and retain ownership record!
  locks.fail_remove = true;
  auto bad_u = inst.uninstall({});
  CHECK(!bad_u.ok);
  OwnershipDatabase retained;
  CHECK(load_ownership_db_file(paths.ownership_db_path(), &retained));
  CHECK(!retained.records.empty());

  // Now simulate foreign replacement of nvcuda.dll and allow deletions.
  locks.fail_remove = false;
  write_text_file(paths.system_dir / "nvcuda.dll", "OTHER_VENDOR_CUDA_DLL");
  auto u = inst.uninstall({/*purge_config=*/true});
  CHECK(u.ok);
  CHECK(read_all(paths.system_dir / "nvcuda.dll") == "OTHER_VENDOR_CUDA_DLL");
  CHECK(!u.preserved_foreign_files.empty());
  CHECK(!std::filesystem::exists(paths.system_dir / "nvml.dll"));
  CHECK(!std::filesystem::exists(paths.config_path()));

  std::filesystem::remove_all(root, ec);
}

void test_locked_file_reports_restart_and_reboot() {
  auto root = std::filesystem::temp_directory_path() / "lupine_inst_locked";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  auto pkg1 = make_package(root / "pkg_v1", "1.0.0", false);
  auto pkg2 = make_package(root / "pkg_v2", "2.0.0", false);
  auto paths = make_paths(root);
  FakeMetadataProbe probe;
  FakeLockHandler locks;
  WinDriverInstaller inst(paths, {"windows", "x86_64", 22621}, &probe, &locks);

  InstallOptions v1;
  v1.package_dir = pkg1;
  v1.server = "10.0.0.5:14833";
  CHECK(inst.install_or_upgrade(v1, false).ok);

  locks.simulate_locked_replace = true;
  InstallOptions v2;
  v2.package_dir = pkg2;
  auto up = inst.install_or_upgrade(v2, true);
  CHECK(up.ok);
  CHECK(up.restart_apps_required);
  CHECK(up.reboot_required);
  CHECK(!up.locking_processes.empty());
  CHECK(!up.deferred_delete_files.empty());

  std::filesystem::remove_all(root, ec);
}

} // namespace

int main() {
  test_coexistence_refuse_and_side_by_side();
  test_p0_1_rollback_preserves_nvidia_replacement();
  test_p0_2_early_staging_failure_preserves_live_metadata();
  test_p1_8_dry_run_non_mutating_and_upgrade_semantics();
  test_p1_8_uninstall_failed_delete_and_foreign_preserve();
  test_locked_file_reports_restart_and_reboot();
  std::cout << "windriver_installer_test PASSED\n";
  return 0;
}

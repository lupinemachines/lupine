#include "windriver/core/installer.h"
#include "windriver/core/json_util.h"
#include "windriver/core/sha256.h"
#include "windriver/core/util.h"

#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
// clang-format off
#include <windows.h>
#include <restartmanager.h>
// clang-format on
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lupine::windriver {

namespace {

std::string make_tx_id() {
  static uint64_t counter = 0;
  return "tx-" + std::to_string(now_epoch_ms()) + "-" +
         std::to_string(++counter);
}

class InstallerOpLock {
public:
  bool acquire(const std::filesystem::path &state_root,
               std::string *out_error) {
#ifdef _WIN32
    std::string key =
        "Local\\LupineWinDriverLock_" +
        sha256_hex_string(state_root.lexically_normal().string()).substr(0, 16);
    std::wstring wkey = utf8_to_wide(key);
    mutex_ = CreateMutexW(nullptr, FALSE, wkey.c_str());
    if (mutex_ == nullptr) {
      if (out_error != nullptr) {
        *out_error = "Failed to create installer lock mutex";
      }
      return false;
    }
    DWORD rc = WaitForSingleObject(mutex_, 5000);
    if (rc != WAIT_OBJECT_0 && rc != WAIT_ABANDONED) {
      CloseHandle(mutex_);
      mutex_ = nullptr;
      if (out_error != nullptr) {
        *out_error =
            "Another lupine-windriver operation is already in progress";
      }
      return false;
    }
    return true;
#else
    std::error_code ec;
    std::filesystem::create_directories(state_root, ec);
    std::filesystem::path lock_path = state_root / ".installer.lock";
    fd_ = open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd_ < 0 || flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
      }
      if (out_error != nullptr) {
        *out_error =
            "Another lupine-windriver operation is already in progress";
      }
      return false;
    }
    return true;
#endif
  }

  ~InstallerOpLock() {
#ifdef _WIN32
    if (mutex_ != nullptr) {
      ReleaseMutex(mutex_);
      CloseHandle(mutex_);
    }
#else
    if (fd_ >= 0) {
      flock(fd_, LOCK_UN);
      close(fd_);
    }
#endif
  }

private:
#ifdef _WIN32
  HANDLE mutex_ = nullptr;
#else
  int fd_ = -1;
#endif
};

bool copy_file_checked(const std::filesystem::path &src,
                       const std::filesystem::path &dst,
                       std::string *out_error) {
  if (is_reparse_or_symlink(src) || is_reparse_or_symlink(dst)) {
    if (out_error != nullptr) {
      *out_error = "Refusing symlink/reparse point during file copy";
    }
    return false;
  }
  std::error_code ec;
  if (dst.has_parent_path()) {
    std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
      if (out_error != nullptr) {
        *out_error = "Failed to create directory " +
                     dst.parent_path().string() + ": " + ec.message();
      }
      return false;
    }
  }
  std::filesystem::copy_file(
      src, dst, std::filesystem::copy_options::overwrite_existing, ec);
  if (ec) {
    if (out_error != nullptr) {
      *out_error = "Failed to copy " + src.string() + " to " + dst.string() +
                   ": " + ec.message();
    }
    return false;
  }
  return true;
}

} // namespace

InstallerPaths default_installer_paths() {
  InstallerPaths p;
#ifdef _WIN32
  char sysdir[MAX_PATH + 1] = {};
  UINT len = GetSystemDirectoryA(sysdir, MAX_PATH);
  p.system_dir = (len > 0 && len < MAX_PATH)
                     ? std::filesystem::path(std::string(sysdir, len))
                     : std::filesystem::path("C:\\Windows\\System32");
  const char *pf = std::getenv("ProgramFiles");
  p.install_dir =
      (pf != nullptr && pf[0] != '\0')
          ? (std::filesystem::path(pf) / "Lupine" / "WinDriver")
          : std::filesystem::path("C:\\Program Files\\Lupine\\WinDriver");
  // Admin-owned state directory under ProgramFiles (never user-writable
  // ProgramData) to eliminate local privilege escalation via pre-planted state.
  p.state_root = p.install_dir / "state";
#else
  p.system_dir = "/tmp/lupine-windriver/system32";
  p.install_dir = "/tmp/lupine-windriver/install";
  p.state_root = "/tmp/lupine-windriver/state";
#endif
  return p;
}

std::vector<LockingProcessInfo> DefaultFileLockHandler::find_locking_processes(
    const std::filesystem::path &path) const {
  std::vector<LockingProcessInfo> result;
#ifdef _WIN32
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return result;
  }
  DWORD session = 0;
  WCHAR session_key[CCH_RM_SESSION_KEY + 1] = {};
  if (RmStartSession(&session, 0, session_key) != ERROR_SUCCESS) {
    return result;
  }
  LPCWSTR resources[1] = {path.c_str()};
  if (RmRegisterResources(session, 1, resources, 0, nullptr, 0, nullptr) ==
      ERROR_SUCCESS) {
    UINT needed = 0, count = 0;
    DWORD reason = RmRebootReasonNone;
    if (RmGetList(session, &needed, &count, nullptr, &reason) ==
            ERROR_MORE_DATA &&
        needed > 0) {
      std::vector<RM_PROCESS_INFO> infos(needed);
      count = needed;
      if (RmGetList(session, &needed, &count, infos.data(), &reason) ==
          ERROR_SUCCESS) {
        for (UINT i = 0; i < count; ++i) {
          result.push_back({infos[i].Process.dwProcessId,
                            wide_to_utf8(std::wstring(infos[i].strAppName))});
        }
      }
    }
  }
  RmEndSession(session);
#else
  (void)path;
#endif
  return result;
}

bool DefaultFileLockHandler::replace_file_safely(
    const std::filesystem::path &source,
    const std::filesystem::path &destination, const std::string &tx_id,
    bool expect_absent, bool *used_deferred, std::string *deferred_path,
    std::string *out_error) const {
  if (used_deferred != nullptr) {
    *used_deferred = false;
  }
  if (deferred_path != nullptr) {
    deferred_path->clear();
  }
  if (is_reparse_or_symlink(source) || is_reparse_or_symlink(destination)) {
    if (out_error != nullptr) {
      *out_error = "Refusing symlink/reparse point at " + destination.string();
    }
    return false;
  }
  std::error_code ec;
  if (destination.has_parent_path()) {
    std::filesystem::create_directories(destination.parent_path(), ec);
  }
  std::filesystem::path staged_next = destination;
  staged_next += ".lupine.new." + tx_id;
  if (!copy_file_checked(source, staged_next, out_error)) {
    return false;
  }

#ifdef _WIN32
  if (expect_absent) {
    // Non-replacing rename fails if another process/installer raced a file in.
    if (MoveFileExW(staged_next.c_str(), destination.c_str(),
                    MOVEFILE_WRITE_THROUGH)) {
      return true;
    }
    DWORD err = GetLastError();
    std::filesystem::remove(staged_next, ec);
    if (out_error != nullptr) {
      *out_error = "Non-replacing activation failed for " +
                   destination.string() + " (Win32 error " +
                   std::to_string(err) + ")";
    }
    return false;
  }
  if (MoveFileExW(staged_next.c_str(), destination.c_str(),
                  MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    return true;
  }
  std::filesystem::path old_aside = destination;
  old_aside += ".lupine.old." + tx_id;
  if (MoveFileExW(destination.c_str(), old_aside.c_str(),
                  MOVEFILE_REPLACE_EXISTING)) {
    MoveFileExW(old_aside.c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
    if (MoveFileExW(staged_next.c_str(), destination.c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
      if (used_deferred != nullptr) {
        *used_deferred = true;
      }
      if (deferred_path != nullptr) {
        *deferred_path = old_aside.string();
      }
      return true;
    }
    MoveFileExW(old_aside.c_str(), destination.c_str(),
                MOVEFILE_REPLACE_EXISTING);
  }
  DWORD err = GetLastError();
  std::filesystem::remove(staged_next, ec);
  if (out_error != nullptr) {
    *out_error = "Failed to activate " + destination.string() +
                 " (Win32 error " + std::to_string(err) + ")";
  }
  return false;
#else
  if (expect_absent) {
    if (link(staged_next.c_str(), destination.c_str()) == 0) {
      std::filesystem::remove(staged_next, ec);
      return true;
    }
    std::filesystem::remove(staged_next, ec);
    if (out_error != nullptr) {
      *out_error = "Non-replacing activation failed (target appeared): " +
                   destination.string();
    }
    return false;
  }
  std::filesystem::rename(staged_next, destination, ec);
  if (ec) {
    std::filesystem::remove(staged_next, ec);
    if (out_error != nullptr) {
      *out_error =
          "Failed to activate " + destination.string() + ": " + ec.message();
    }
    return false;
  }
  return true;
#endif
}

bool DefaultFileLockHandler::remove_file_safely(
    const std::filesystem::path &target, const std::string &tx_id,
    bool *used_deferred, std::string *deferred_path,
    std::string *out_error) const {
  if (used_deferred != nullptr) {
    *used_deferred = false;
  }
  if (deferred_path != nullptr) {
    deferred_path->clear();
  }
  if (is_reparse_or_symlink(target)) {
    if (out_error != nullptr) {
      *out_error =
          "Refusing to remove symlink/reparse point: " + target.string();
    }
    return false;
  }
  std::error_code ec;
  if (!std::filesystem::exists(target, ec)) {
    return true;
  }
  if (std::filesystem::remove(target, ec)) {
    return true;
  }
#ifdef _WIN32
  std::filesystem::path old_aside = target;
  old_aside += ".lupine.del." + tx_id;
  if (MoveFileExW(target.c_str(), old_aside.c_str(),
                  MOVEFILE_REPLACE_EXISTING)) {
    MoveFileExW(old_aside.c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
    if (used_deferred != nullptr) {
      *used_deferred = true;
    }
    if (deferred_path != nullptr) {
      *deferred_path = old_aside.string();
    }
    return true;
  }
#endif
  if (out_error != nullptr) {
    *out_error = "Failed to remove " + target.string() + ": " + ec.message();
  }
  return false;
}

WinDriverInstaller::WinDriverInstaller(InstallerPaths paths,
                                       HostEnvironment host,
                                       const IFileMetadataProbe *probe,
                                       const IFileLockHandler *lock_handler)
    : paths_(std::move(paths)), host_(std::move(host)), default_probe_(true),
      probe_(probe != nullptr ? probe : &default_probe_),
      lock_handler_(lock_handler != nullptr ? lock_handler
                                            : &default_lock_handler_) {}

bool WinDriverInstaller::is_allowed_destination(
    const std::filesystem::path &dst) const {
  return path_is_strictly_inside(dst, paths_.system_dir) ||
         path_is_strictly_inside(dst, paths_.install_dir);
}

bool WinDriverInstaller::load_active_config(bool use_registry,
                                            PersistentConfig *out) const {
#ifdef _WIN32
  if (use_registry) {
    return load_registry_config(true, out);
  }
#else
  (void)use_registry;
#endif
  return load_persistent_config_file(paths_.config_path(), out);
}

bool WinDriverInstaller::save_active_config(bool use_registry,
                                            const PersistentConfig &cfg,
                                            std::string *out_error) const {
#ifdef _WIN32
  if (use_registry) {
    return save_registry_config(true, cfg, out_error);
  }
#else
  (void)use_registry;
#endif
  return save_persistent_config_file(paths_.config_path(), cfg, out_error);
}

bool WinDriverInstaller::load_journal(const std::filesystem::path &path,
                                      TransactionJournal *out) const {
  std::string text;
  JsonValue root;
  if (!read_file_text(path, &text) || !json_parse(text, &root) ||
      !root.is_object()) {
    return false;
  }
  TransactionJournal j;
  j.tx_id = root.get_string("tx_id");
  j.operation = root.get_string("operation");
  j.stage = root.get_string("stage");
  j.backup_dir = root.get_string("backup_dir");
  j.staging_dir = root.get_string("staging_dir");
  j.previous_version = root.get_string("previous_version");
  j.target_version = root.get_string("target_version");
  j.had_previous_ownership = root.get_bool("had_previous_ownership", false);
  j.had_previous_manifest = root.get_bool("had_previous_manifest", false);
  j.had_previous_config = root.get_bool("had_previous_config", false);
  if (const JsonValue *backups = root.find("backups");
      backups != nullptr && backups->is_array()) {
    for (const auto &item : backups->array_val) {
      if (!item.is_object()) {
        continue;
      }
      BackupEntry b;
      b.destination_path = item.get_string("destination_path");
      b.backup_file = item.get_string("backup_file");
      b.placed_sha256 = to_lower_ascii(item.get_string("placed_sha256"));
      b.existed_before = item.get_bool("existed_before", false);
      b.shared_system_file = item.get_bool("shared_system_file", false);
      j.backups.push_back(std::move(b));
    }
  }
  *out = std::move(j);
  return true;
}

bool WinDriverInstaller::save_journal(const std::filesystem::path &path,
                                      const TransactionJournal &journal,
                                      std::string *out_error) const {
  std::map<std::string, JsonValue> obj;
  obj["tx_id"] = JsonValue::make_string(journal.tx_id);
  obj["operation"] = JsonValue::make_string(journal.operation);
  obj["stage"] = JsonValue::make_string(journal.stage);
  obj["backup_dir"] = JsonValue::make_string(journal.backup_dir);
  obj["staging_dir"] = JsonValue::make_string(journal.staging_dir);
  obj["previous_version"] = JsonValue::make_string(journal.previous_version);
  obj["target_version"] = JsonValue::make_string(journal.target_version);
  obj["had_previous_ownership"] =
      JsonValue::make_bool(journal.had_previous_ownership);
  obj["had_previous_manifest"] =
      JsonValue::make_bool(journal.had_previous_manifest);
  obj["had_previous_config"] =
      JsonValue::make_bool(journal.had_previous_config);

  std::vector<JsonValue> backups;
  for (const auto &b : journal.backups) {
    std::map<std::string, JsonValue> bo;
    bo["destination_path"] = JsonValue::make_string(b.destination_path);
    bo["backup_file"] = JsonValue::make_string(b.backup_file);
    bo["placed_sha256"] =
        JsonValue::make_string(to_lower_ascii(b.placed_sha256));
    bo["existed_before"] = JsonValue::make_bool(b.existed_before);
    bo["shared_system_file"] = JsonValue::make_bool(b.shared_system_file);
    backups.push_back(JsonValue::make_object(std::move(bo)));
  }
  obj["backups"] = JsonValue::make_array(std::move(backups));
  return write_file_atomic(
      path, json_serialize(JsonValue::make_object(std::move(obj)), 2),
      out_error);
}

std::vector<WinDriverInstaller::FilePlacement>
WinDriverInstaller::plan_placements(const PackageManifest &manifest,
                                    const std::filesystem::path &staging_dir,
                                    bool mutate_system_dir) const {
  std::vector<FilePlacement> placements;
  for (const auto &entry : manifest.files) {
    const char *fixed_name = allowed_filename_for_role(entry.target_role);
    if (fixed_name == nullptr) {
      continue;
    }
    std::filesystem::path staged = staging_dir / entry.relative_path;
    std::error_code ec;
    if (!std::filesystem::exists(staged, ec)) {
      continue;
    }
    if (entry.target_role == "system32_cuda" ||
        entry.target_role == "system32_nvml") {
      placements.push_back(
          {entry, staged, paths_.install_dir / "bin" / fixed_name, false});
      if (mutate_system_dir) {
        placements.push_back(
            {entry, staged, paths_.system_dir / fixed_name, true});
      }
    } else if (entry.target_role == "install_cli" ||
               entry.target_role == "install_svc") {
      placements.push_back(
          {entry, staged, paths_.install_dir / "bin" / fixed_name, false});
    } else if (entry.target_role == "installer_script") {
      placements.push_back(
          {entry, staged, paths_.install_dir / fixed_name, false});
    }
  }
  return placements;
}

bool WinDriverInstaller::execute_rollback_from_journal(
    const TransactionJournal &journal, bool use_registry,
    OperationResult *result) {
  std::error_code ec;

  // Phase-aware rollback (P0 #2): if the transaction failed during staging or
  // backing_up, NO live targets or metadata were mutated. Clean up only the
  // temporary staging/backup directories and leave all live files/config
  // intact!
  if (journal.stage == "staging" || journal.stage == "backing_up") {
    if (!journal.staging_dir.empty() &&
        path_is_strictly_inside(journal.staging_dir, paths_.staging_root())) {
      std::filesystem::remove_all(journal.staging_dir, ec);
    }
    if (journal.stage == "backing_up" && !journal.backup_dir.empty() &&
        path_is_strictly_inside(journal.backup_dir, paths_.backup_root())) {
      std::filesystem::remove_all(journal.backup_dir, ec);
    }
    TransactionJournal updated = journal;
    updated.stage = "rolled_back";
    save_journal(paths_.transaction_journal_path(), updated, nullptr);
    result->rolled_back = true;
    result->active_version = journal.previous_version;
    return true;
  }

  bool all_ok = true;
  std::filesystem::path backup_dir(journal.backup_dir);
  if (backup_dir.empty() ||
      !path_is_strictly_inside(backup_dir, paths_.backup_root())) {
    result->error = "Rollback refused: invalid backup directory in journal";
    return false;
  }

  // Restore files in reverse order, verifying ownership SHA-256 BEFORE mutating
  // or deleting ANY file (P0 #1: never overwrite/delete a foreign
  // replacement!).
  for (auto it = journal.backups.rbegin(); it != journal.backups.rend(); ++it) {
    std::filesystem::path dst(it->destination_path);
    if (!is_allowed_destination(dst) || is_reparse_or_symlink(dst)) {
      result->warnings.push_back(
          "Rollback skipped disallowed or symlink destination: " +
          dst.string());
      all_ok = false;
      continue;
    }

    // Check current on-disk file before mutating!
    FileIdentityInfo current = probe_->inspect_file(dst);
    if (current.exists) {
      if (it->placed_sha256.empty() ||
          !equals_ci(current.sha256, it->placed_sha256)) {
        // File was replaced by NVIDIA or another installer after Lupine wrote
        // it (or was never written to yet if activation failed earlier).
        if (!it->existed_before) {
          result->preserved_foreign_files.push_back(dst.string());
          result->warnings.push_back(
              "Rollback preserved foreign/modified file at " + dst.string());
          continue;
        }
        // Check if on-disk already matches the backup file (e.g. failure
        // occurred before this target was activated).
        std::string backup_hash;
        if (!it->backup_file.empty() &&
            sha256_file_hex(backup_dir / it->backup_file, &backup_hash) &&
            equals_ci(current.sha256, backup_hash)) {
          continue; // Already at pre-tx state.
        }
        result->preserved_foreign_files.push_back(dst.string());
        result->warnings.push_back(
            "Rollback preserved foreign-replaced file at " + dst.string() +
            " (on-disk sha256=" + current.sha256 + ")");
        continue;
      }
    }

    bool deferred = false;
    std::string deferred_path;
    std::string io_err;
    if (it->existed_before && !it->backup_file.empty()) {
      std::filesystem::path src = backup_dir / it->backup_file;
      if (!std::filesystem::exists(src, ec)) {
        result->warnings.push_back("Rollback missing backup file for " +
                                   dst.string() + "; leaving target untouched");
        all_ok = false;
        continue;
      }
      if (!lock_handler_->replace_file_safely(src, dst, journal.tx_id + "-rb",
                                              false, &deferred, &deferred_path,
                                              &io_err)) {
        result->warnings.push_back("Rollback failed to restore " +
                                   dst.string() + ": " + io_err);
        all_ok = false;
      }
    } else if (current.exists) {
      if (!lock_handler_->remove_file_safely(
              dst, journal.tx_id + "-rb", &deferred, &deferred_path, &io_err)) {
        result->warnings.push_back("Rollback failed to remove " + dst.string() +
                                   ": " + io_err);
        all_ok = false;
      }
    }
    if (deferred) {
      result->restart_apps_required = true;
      result->reboot_required = true;
      result->deferred_delete_files.push_back(deferred_path);
    }
  }

  // Restore metadata coherently — NEVER delete live metadata if backup missing!
  auto restore_meta = [&](bool existed, const char *backup_name,
                          const std::filesystem::path &target) {
    std::filesystem::path backup_src = backup_dir / backup_name;
    if (existed) {
      if (!std::filesystem::exists(backup_src, ec)) {
        result->warnings.push_back("Rollback missing metadata backup " +
                                   std::string(backup_name) +
                                   "; preserving live metadata");
        all_ok = false;
        return;
      }
      std::string err;
      if (!copy_file_checked(backup_src, target, &err)) {
        result->warnings.push_back("Rollback metadata restore failed: " + err);
        all_ok = false;
      }
    } else {
      std::filesystem::remove(target, ec);
    }
  };
  restore_meta(journal.had_previous_ownership, "_meta_ownership.json",
               paths_.ownership_db_path());
  restore_meta(journal.had_previous_manifest, "_meta_active_manifest.json",
               paths_.active_manifest_path());

  // Restore config back into authoritative store (Registry or file).
  std::filesystem::path cfg_backup = backup_dir / "_meta_config.json";
  if (journal.had_previous_config) {
    PersistentConfig prev_cfg;
    std::string err;
    if (!load_persistent_config_file(cfg_backup, &prev_cfg, &err) ||
        !save_active_config(use_registry, prev_cfg, &err)) {
      result->warnings.push_back("Rollback config restore failed: " + err);
      all_ok = false;
    }
  } else if (!use_registry) {
    std::filesystem::remove(paths_.config_path(), ec);
  }
#ifdef _WIN32
  else if (use_registry) {
    delete_registry_config(true, nullptr);
  }
#endif

  if (!journal.staging_dir.empty() &&
      path_is_strictly_inside(journal.staging_dir, paths_.staging_root())) {
    std::filesystem::remove_all(journal.staging_dir, ec);
  }

  TransactionJournal updated = journal;
  updated.stage = "rolled_back";
  save_journal(paths_.transaction_journal_path(), updated, nullptr);
  result->rolled_back = true;
  result->active_version = journal.previous_version;
  return all_ok;
}

OperationResult
WinDriverInstaller::recover_interrupted_transaction(bool use_registry,
                                                    bool enforce_acls) {
  OperationResult result;
  std::string dir_err;
  if (!ensure_secure_dir(paths_.state_dir(), true, enforce_acls, &dir_err)) {
    result.error = dir_err;
    return result;
  }
  TransactionJournal journal;
  if (!load_journal(paths_.transaction_journal_path(), &journal)) {
    result.ok = true;
    return result;
  }
  if (journal.stage == "committed" || journal.stage == "rolled_back" ||
      journal.stage.empty()) {
    result.ok = true;
    return result;
  }
  result.tx_id = journal.tx_id;
  result.warnings.push_back("Detected interrupted transaction " +
                            journal.tx_id + " at stage '" + journal.stage +
                            "'; rolling back");
  bool rb_ok = execute_rollback_from_journal(journal, use_registry, &result);
  result.recovered_interrupted = true;
  result.ok = rb_ok;
  if (!rb_ok && result.error.empty()) {
    result.error = "Interrupted transaction recovery failed";
  }
  return result;
}

OperationResult
WinDriverInstaller::install_or_upgrade(const InstallOptions &options,
                                       bool is_upgrade) {
  OperationResult result;

  // Step 1: Load & verify package manifest BEFORE touching any
  // state/filesystem.
  PackageManifest manifest;
  std::string manifest_err;
  if (!load_manifest_file(options.package_dir / "manifest.json", &manifest,
                          &manifest_err)) {
    result.error = "Manifest load failed: " + manifest_err;
    return result;
  }
  ManifestVerificationResult verify =
      verify_package_manifest(manifest, options.package_dir, host_);
  if (!verify.ok) {
    std::ostringstream ss;
    ss << "Manifest verification failed:";
    for (const auto &e : verify.errors) {
      ss << " " << e << ";";
    }
    result.error = ss.str();
    return result;
  }

  if (options.server.has_value() && !options.server->empty()) {
    std::string server_err;
    if (!validate_server_spec(*options.server, &server_err)) {
      result.error = "Invalid server endpoint: " + server_err;
      return result;
    }
  }

  // Dry-run MUST NOT run recovery or mutate any directory, file, or registry!
  if (options.dry_run) {
    OwnershipDatabase existing_db;
    load_ownership_db_file(paths_.ownership_db_path(), &existing_db);
    PersistentConfig existing_cfg;
    load_active_config(options.use_registry, &existing_cfg);
    CoexistencePolicy policy = options.coexistence_policy.value_or(
        is_upgrade ? existing_cfg.coexistence_policy
                   : CoexistencePolicy::Refuse);
    std::vector<std::pair<std::filesystem::path, std::string>> shared_targets;
    for (const auto &entry : manifest.files) {
      if (entry.target_role == "system32_cuda" ||
          entry.target_role == "system32_nvml") {
        shared_targets.emplace_back(
            paths_.system_dir / allowed_filename_for_role(entry.target_role),
            entry.target_role);
      }
    }
    CoexistenceDecision coex =
        evaluate_coexistence(shared_targets, policy, existing_db, *probe_);
    if (!coex.allowed) {
      result.error = coex.summary;
      return result;
    }
    result.mutated_system_dir = coex.mutate_system_dir;
    if (coex.mutate_system_dir) {
      for (const auto &[path, _] : shared_targets) {
        auto locks = lock_handler_->find_locking_processes(path);
        if (!locks.empty()) {
          result.restart_apps_required = true;
          result.locking_processes.insert(result.locking_processes.end(),
                                          locks.begin(), locks.end());
        }
      }
    }
    result.ok = true;
    result.active_version = manifest.package_version;
    return result;
  }

  // Step 2: Lock down admin-owned state directories (fail closed on ACL/symlink
  // errors) and serialize concurrent installer operations BEFORE reading state.
  std::string sec_err;
  if (!ensure_secure_dir(paths_.install_dir, false, options.enforce_acls,
                         &sec_err) ||
      !ensure_secure_dir(paths_.state_dir(), true, options.enforce_acls,
                         &sec_err)) {
    result.error = sec_err;
    return result;
  }
  InstallerOpLock op_lock;
  if (!op_lock.acquire(paths_.state_dir(), &sec_err)) {
    result.error = sec_err;
    return result;
  }

  // Step 3: Recover any incomplete prior transaction; stop if recovery fails!
  OperationResult recovery = recover_interrupted_transaction(
      options.use_registry, options.enforce_acls);
  if (!recovery.ok) {
    result.error = "Cannot proceed: " + recovery.error;
    result.warnings = std::move(recovery.warnings);
    return result;
  }
  if (recovery.recovered_interrupted) {
    result.recovered_interrupted = true;
    result.warnings.insert(result.warnings.end(), recovery.warnings.begin(),
                           recovery.warnings.end());
  }

  // Step 4: Load existing ownership & config (preserve existing admin policy on
  // upgrade unless explicitly overridden).
  OwnershipDatabase existing_ownership;
  bool had_existing_ownership =
      load_ownership_db_file(paths_.ownership_db_path(), &existing_ownership);
  PersistentConfig existing_cfg;
  bool had_existing_cfg =
      load_active_config(options.use_registry, &existing_cfg);

  CoexistencePolicy policy = options.coexistence_policy.value_or(
      (is_upgrade && had_existing_cfg) ? existing_cfg.coexistence_policy
                                       : CoexistencePolicy::Refuse);

  std::vector<std::pair<std::filesystem::path, std::string>> shared_targets;
  for (const auto &entry : manifest.files) {
    if (entry.target_role == "system32_cuda" ||
        entry.target_role == "system32_nvml") {
      shared_targets.emplace_back(
          paths_.system_dir / allowed_filename_for_role(entry.target_role),
          entry.target_role);
    }
  }
  CoexistenceDecision coex =
      evaluate_coexistence(shared_targets, policy, existing_ownership, *probe_);
  if (!coex.allowed) {
    result.error = coex.summary;
    return result;
  }
  result.mutated_system_dir = coex.mutate_system_dir;
  if (!coex.mutate_system_dir) {
    result.warnings.push_back(coex.summary);
  }

  if (coex.mutate_system_dir) {
    for (const auto &[path, _] : shared_targets) {
      auto locks = lock_handler_->find_locking_processes(path);
      if (!locks.empty()) {
        result.restart_apps_required = true;
        result.locking_processes.insert(result.locking_processes.end(),
                                        locks.begin(), locks.end());
      }
    }
  }

  // Step 5: Begin journaled transaction (stage = staging).
  const std::string tx_id = make_tx_id();
  result.tx_id = tx_id;

  TransactionJournal journal;
  journal.tx_id = tx_id;
  journal.operation = is_upgrade ? "upgrade" : "install";
  journal.stage = "staging";
  journal.staging_dir = (paths_.staging_root() / tx_id).string();
  journal.backup_dir = (paths_.backup_root() / tx_id).string();
  journal.previous_version =
      had_existing_ownership ? existing_ownership.package_version : "";
  journal.target_version = manifest.package_version;
  journal.had_previous_ownership = had_existing_ownership;
  std::error_code ec;
  journal.had_previous_manifest =
      std::filesystem::exists(paths_.active_manifest_path(), ec);
  journal.had_previous_config = had_existing_cfg;

  std::string err;
  if (!save_journal(paths_.transaction_journal_path(), journal, &err)) {
    result.error = "Failed to initialize transaction journal: " + err;
    return result;
  }

  std::filesystem::path staging_dir(journal.staging_dir);
  if (!ensure_secure_dir(staging_dir, true, options.enforce_acls, &err)) {
    result.error = err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }
  for (const auto &entry : manifest.files) {
    std::filesystem::path src = options.package_dir / entry.relative_path;
    if (!std::filesystem::exists(src, ec)) {
      continue;
    }
    std::filesystem::path dst = staging_dir / entry.relative_path;
    if (!copy_file_checked(src, dst, &err)) {
      result.error = err;
      execute_rollback_from_journal(journal, options.use_registry, &result);
      return result;
    }
    std::string staged_hash;
    if (!sha256_file_hex(dst, &staged_hash) ||
        !equals_ci(staged_hash, entry.sha256)) {
      result.error = "Staged SHA-256 verification failed for " + entry.name;
      execute_rollback_from_journal(journal, options.use_registry, &result);
      return result;
    }
  }
  if (options.test_fail_stage == "staging") {
    result.error = "Injected failure at stage 'staging'";
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  // Step 6: Durable backup of targets + orphaned shared files + metadata.
  journal.stage = "backing_up";
  std::filesystem::path backup_dir(journal.backup_dir);
  if (!ensure_secure_dir(backup_dir, true, options.enforce_acls, &err)) {
    result.error = err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  auto placements =
      plan_placements(manifest, staging_dir, coex.mutate_system_dir);
  std::set<std::string> new_targets;
  for (const auto &p : placements) {
    new_targets.insert(
        to_lower_ascii(p.destination_path.lexically_normal().string()));
  }

  // Identify previously Lupine-owned System32 files dropped by switching to
  // side-by-side mode or removing optional nvml.dll (P1 #8).
  std::vector<OwnershipRecord> dropped_shared;
  for (const auto &rec : existing_ownership.records) {
    if (!rec.shared_system_file) {
      continue;
    }
    std::string key = to_lower_ascii(
        std::filesystem::path(rec.target_path).lexically_normal().string());
    if (new_targets.count(key) == 0 &&
        is_allowed_destination(rec.target_path)) {
      dropped_shared.push_back(rec);
    }
  }

  size_t backup_idx = 0;
  for (const auto &place : placements) {
    BackupEntry b;
    b.destination_path = place.destination_path.string();
    b.shared_system_file = place.shared_system_file;
    b.placed_sha256 = to_lower_ascii(place.entry.sha256);
    b.existed_before = std::filesystem::exists(place.destination_path, ec);
    if (b.existed_before) {
      b.backup_file =
          "file_" + std::to_string(++backup_idx) + "_" + place.entry.name;
      if (!copy_file_checked(place.destination_path, backup_dir / b.backup_file,
                             &err)) {
        result.error = "Backup failed: " + err;
        execute_rollback_from_journal(journal, options.use_registry, &result);
        return result;
      }
    }
    journal.backups.push_back(std::move(b));
  }
  for (const auto &rec : dropped_shared) {
    std::string reason;
    if (file_matches_owned_sha256(rec.target_path, rec.lupine_sha256, *probe_,
                                  &reason)) {
      BackupEntry b;
      b.destination_path = rec.target_path;
      b.shared_system_file = true;
      b.existed_before = true;
      b.placed_sha256 =
          ""; // File is being removed; if absent on rollback, restore.
      b.backup_file =
          "drop_" + std::to_string(++backup_idx) + "_" +
          std::filesystem::path(rec.target_path).filename().string();
      if (!copy_file_checked(rec.target_path, backup_dir / b.backup_file,
                             &err)) {
        result.error = "Backup of dropped file failed: " + err;
        execute_rollback_from_journal(journal, options.use_registry, &result);
        return result;
      }
      journal.backups.push_back(std::move(b));
    } else if (std::filesystem::exists(rec.target_path, ec)) {
      result.preserved_foreign_files.push_back(rec.target_path);
      result.warnings.push_back(reason);
    }
  }

  // Require metadata backups to succeed before activating!
  if (journal.had_previous_ownership &&
      !copy_file_checked(paths_.ownership_db_path(),
                         backup_dir / "_meta_ownership.json", &err)) {
    result.error = "Ownership metadata backup failed: " + err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }
  if (journal.had_previous_manifest &&
      !copy_file_checked(paths_.active_manifest_path(),
                         backup_dir / "_meta_active_manifest.json", &err)) {
    result.error = "Manifest metadata backup failed: " + err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }
  if (journal.had_previous_config &&
      !save_persistent_config_file(backup_dir / "_meta_config.json",
                                   existing_cfg, &err)) {
    result.error = "Config backup failed: " + err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  if (!save_journal(paths_.transaction_journal_path(), journal, &err)) {
    result.error = "Failed to persist backup journal: " + err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }
  if (options.test_fail_stage == "backing_up") {
    result.error = "Injected failure at stage 'backing_up'";
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  // Step 7: Durable journal transitioned to activating BEFORE mutating targets.
  journal.stage = "activating";
  if (!save_journal(paths_.transaction_journal_path(), journal, &err)) {
    result.error = "Failed to record activating stage: " + err;
    journal.stage = "backing_up";
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  OwnershipDatabase next_ownership;
  next_ownership.schema_version = 1;
  next_ownership.package_version = manifest.package_version;
  next_ownership.install_root = paths_.install_dir.string();
  next_ownership.system_dir = paths_.system_dir.string();
  next_ownership.coexistence_policy = policy;
  const uint64_t ts = now_epoch_ms();

  for (size_t i = 0; i < placements.size(); ++i) {
    const auto &place = placements[i];
    if (options.test_fail_stage == "activating" && i == placements.size() - 1) {
      result.error = "Injected failure at stage 'activating'";
      execute_rollback_from_journal(journal, options.use_registry, &result);
      return result;
    }
    // Re-verify final staged copy immediately before activation (TOCTOU
    // defense).
    std::string final_hash;
    if (!sha256_file_hex(place.staged_path, &final_hash) ||
        !equals_ci(final_hash, place.entry.sha256)) {
      result.error =
          "Staged file changed before activation: " + place.entry.name;
      execute_rollback_from_journal(journal, options.use_registry, &result);
      return result;
    }
    const bool expect_absent = !journal.backups[i].existed_before;
    bool deferred = false;
    std::string deferred_path;
    if (!lock_handler_->replace_file_safely(
            place.staged_path, place.destination_path, tx_id, expect_absent,
            &deferred, &deferred_path, &err)) {
      result.error = err;
      execute_rollback_from_journal(journal, options.use_registry, &result);
      return result;
    }
    if (deferred) {
      result.restart_apps_required = true;
      result.reboot_required = true;
      result.deferred_delete_files.push_back(deferred_path);
    }
    result.installed_files.push_back(place.destination_path.string());
    next_ownership.upsert({place.destination_path.string(),
                           place.entry.target_role, place.entry.sha256,
                           manifest.package_version, ts,
                           place.shared_system_file});
  }

  // Remove previously Lupine-owned System32 files dropped by side-by-side or
  // optional component changes.
  for (const auto &rec : dropped_shared) {
    std::string reason;
    if (!file_matches_owned_sha256(rec.target_path, rec.lupine_sha256, *probe_,
                                   &reason)) {
      continue;
    }
    bool deferred = false;
    std::string deferred_path;
    if (!lock_handler_->remove_file_safely(rec.target_path, tx_id, &deferred,
                                           &deferred_path, &err)) {
      result.error = "Failed to remove dropped shared file " + rec.target_path +
                     ": " + err;
      execute_rollback_from_journal(journal, options.use_registry, &result);
      return result;
    }
    result.removed_files.push_back(rec.target_path);
    if (deferred) {
      result.restart_apps_required = true;
      result.reboot_required = true;
      result.deferred_delete_files.push_back(deferred_path);
    }
  }

  // Step 8: Coherently activate metadata + config (preserving existing policy
  // on upgrade unless explicitly overridden!).
  journal.stage = "configuring";
  save_journal(paths_.transaction_journal_path(), journal, nullptr);

  if (!save_ownership_db_file(paths_.ownership_db_path(), next_ownership,
                              &err) ||
      !save_manifest_file(paths_.active_manifest_path(), manifest, &err)) {
    result.error = "Failed to persist metadata: " + err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  PersistentConfig cfg = had_existing_cfg ? existing_cfg : PersistentConfig{};
  if (options.server.has_value()) {
    cfg.server = *options.server;
  }
  if (options.enabled.has_value()) {
    cfg.enabled = *options.enabled;
  } else if (!is_upgrade && !had_existing_cfg) {
    cfg.enabled = true;
  }
  if (options.allow_user_override.has_value()) {
    cfg.allow_user_override = *options.allow_user_override;
  }
  if (options.connect_timeout_ms.has_value()) {
    cfg.connect_timeout_ms =
        clamp_connect_timeout_ms(*options.connect_timeout_ms);
  }
  if (options.max_connect_retries.has_value()) {
    cfg.max_connect_retries =
        clamp_max_connect_retries(*options.max_connect_retries);
  }
  if (options.probe_timeout_ms.has_value()) {
    cfg.probe_timeout_ms = clamp_probe_timeout_ms(*options.probe_timeout_ms);
  }
  if (options.workload_id.has_value()) {
    cfg.workload_id = *options.workload_id;
  }
  cfg.coexistence_policy = policy;

  if (options.test_fail_stage == "configuring") {
    result.error = "Injected failure at stage 'configuring'";
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  if (!save_active_config(options.use_registry, cfg, &err)) {
    result.error = "Failed to persist configuration: " + err;
    execute_rollback_from_journal(journal, options.use_registry, &result);
    return result;
  }

  journal.stage = "committed";
  save_journal(paths_.transaction_journal_path(), journal, nullptr);
  save_journal(paths_.last_backup_path(), journal, nullptr);
  std::filesystem::remove_all(staging_dir, ec);

  result.ok = true;
  result.active_version = manifest.package_version;
  return result;
}

OperationResult WinDriverInstaller::repair(const InstallOptions &options) {
  return install_or_upgrade(options, true);
}

OperationResult WinDriverInstaller::rollback(bool use_registry,
                                             bool enforce_acls) {
  OperationResult result;
  std::string sec_err;
  if (!ensure_secure_dir(paths_.state_dir(), true, enforce_acls, &sec_err)) {
    result.error = sec_err;
    return result;
  }
  InstallerOpLock op_lock;
  if (!op_lock.acquire(paths_.state_dir(), &sec_err)) {
    result.error = sec_err;
    return result;
  }

  TransactionJournal active;
  if (load_journal(paths_.transaction_journal_path(), &active) &&
      active.stage != "committed" && active.stage != "rolled_back" &&
      !active.stage.empty()) {
    result.tx_id = active.tx_id;
    result.ok = execute_rollback_from_journal(active, use_registry, &result);
    result.recovered_interrupted = true;
    return result;
  }

  TransactionJournal last;
  if (!load_journal(paths_.last_backup_path(), &last)) {
    result.error = "No backup snapshot available to roll back";
    return result;
  }
  result.tx_id = last.tx_id;
  result.ok = execute_rollback_from_journal(last, use_registry, &result);
  if (result.ok) {
    // Consume last_backup.json so a stale snapshot cannot be replayed (P0 #1).
    std::error_code ec;
    std::filesystem::remove(paths_.last_backup_path(), ec);
  } else if (result.error.empty()) {
    result.error = "Rollback completed with errors";
  }
  return result;
}

OperationResult WinDriverInstaller::uninstall(const UninstallOptions &options) {
  OperationResult result;
  result.tx_id = make_tx_id();

  if (!options.dry_run) {
    std::string sec_err;
    if (!ensure_secure_dir(paths_.state_dir(), true, options.enforce_acls,
                           &sec_err)) {
      result.error = sec_err;
      return result;
    }
    InstallerOpLock op_lock;
    if (!op_lock.acquire(paths_.state_dir(), &sec_err)) {
      result.error = sec_err;
      return result;
    }
  }

  OwnershipDatabase db;
  if (!load_ownership_db_file(paths_.ownership_db_path(), &db)) {
    result.warnings.push_back(
        "No ownership database found; nothing to remove from shared folders");
    result.ok = true;
    return result;
  }

  OwnershipDatabase remaining = db;
  remaining.records.clear();
  bool any_delete_failed = false;

  for (const auto &rec : db.records) {
    if (!is_allowed_destination(rec.target_path)) {
      result.warnings.push_back("Skipped disallowed ownership path: " +
                                rec.target_path);
      continue;
    }
    std::string reason;
    if (rec.shared_system_file &&
        !file_matches_owned_sha256(rec.target_path, rec.lupine_sha256, *probe_,
                                   &reason)) {
      std::error_code ec;
      if (std::filesystem::exists(rec.target_path, ec)) {
        result.preserved_foreign_files.push_back(rec.target_path);
        result.warnings.push_back(reason);
      }
      continue;
    }

    auto locks = lock_handler_->find_locking_processes(rec.target_path);
    if (!locks.empty()) {
      result.restart_apps_required = true;
      result.locking_processes.insert(result.locking_processes.end(),
                                      locks.begin(), locks.end());
    }

    if (options.dry_run) {
      result.removed_files.push_back(rec.target_path);
      continue;
    }

    bool deferred = false;
    std::string deferred_path;
    std::string err;
    if (!lock_handler_->remove_file_safely(rec.target_path, result.tx_id,
                                           &deferred, &deferred_path, &err)) {
      // Failed deletions MUST keep their ownership records and fail uninstall!
      any_delete_failed = true;
      remaining.records.push_back(rec);
      result.warnings.push_back(err);
    } else {
      result.removed_files.push_back(rec.target_path);
      if (deferred) {
        result.restart_apps_required = true;
        result.reboot_required = true;
        result.deferred_delete_files.push_back(deferred_path);
      }
    }
  }

  if (!options.dry_run) {
    std::error_code ec;
    if (any_delete_failed) {
      save_ownership_db_file(paths_.ownership_db_path(), remaining, nullptr);
      result.ok = false;
      result.error =
          "One or more Lupine-owned files could not be deleted; remaining "
          "ownership records were preserved";
      return result;
    }
    std::filesystem::remove(paths_.ownership_db_path(), ec);
    std::filesystem::remove(paths_.active_manifest_path(), ec);
    std::filesystem::remove(paths_.transaction_journal_path(), ec);
    std::filesystem::remove(paths_.last_backup_path(), ec);
    if (options.purge_config) {
      std::filesystem::remove(paths_.config_path(), ec);
      std::filesystem::remove(paths_.device_state_path(), ec);
#ifdef _WIN32
      if (options.use_registry) {
        delete_registry_config(true, nullptr);
        delete_registry_config(false, nullptr);
      }
#endif
    }
  }

  result.ok = true;
  return result;
}

} // namespace lupine::windriver

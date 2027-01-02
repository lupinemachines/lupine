#ifndef LUPINE_WINDRIVER_INSTALLER_H
#define LUPINE_WINDRIVER_INSTALLER_H

#include "windriver/core/coexistence.h"
#include "windriver/core/config.h"
#include "windriver/core/manifest.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace lupine::windriver {

struct InstallerPaths {
  std::filesystem::path system_dir;
  std::filesystem::path install_dir;
  // Admin-owned state root (defaults to <install_dir>\state on Windows, NOT
  // user-writable ProgramData).
  std::filesystem::path state_root;

  std::filesystem::path state_dir() const { return state_root; }
  std::filesystem::path staging_root() const { return state_root / "staging"; }
  std::filesystem::path backup_root() const { return state_root / "backup"; }
  std::filesystem::path ownership_db_path() const {
    return state_root / "ownership.json";
  }
  std::filesystem::path active_manifest_path() const {
    return state_root / "active_manifest.json";
  }
  std::filesystem::path transaction_journal_path() const {
    return state_root / "transaction.json";
  }
  std::filesystem::path last_backup_path() const {
    return state_root / "last_backup.json";
  }
  std::filesystem::path config_path() const {
    return state_root / "config.json";
  }
  std::filesystem::path device_state_path() const {
    return state_root / "device_state.json";
  }
};

InstallerPaths default_installer_paths();

struct LockingProcessInfo {
  uint32_t pid = 0;
  std::string name;
};

class IFileLockHandler {
public:
  virtual ~IFileLockHandler() = default;
  virtual std::vector<LockingProcessInfo>
  find_locking_processes(const std::filesystem::path &path) const = 0;
  // Replaces destination with source. If expect_absent is true, uses
  // non-replacing creation to prevent TOCTOU overwrites of racing files.
  virtual bool replace_file_safely(const std::filesystem::path &source,
                                   const std::filesystem::path &destination,
                                   const std::string &tx_id, bool expect_absent,
                                   bool *used_deferred,
                                   std::string *deferred_path,
                                   std::string *out_error) const = 0;
  virtual bool remove_file_safely(const std::filesystem::path &target,
                                  const std::string &tx_id, bool *used_deferred,
                                  std::string *deferred_path,
                                  std::string *out_error) const = 0;
};

class DefaultFileLockHandler : public IFileLockHandler {
public:
  std::vector<LockingProcessInfo>
  find_locking_processes(const std::filesystem::path &path) const override;
  bool replace_file_safely(const std::filesystem::path &source,
                           const std::filesystem::path &destination,
                           const std::string &tx_id, bool expect_absent,
                           bool *used_deferred, std::string *deferred_path,
                           std::string *out_error) const override;
  bool remove_file_safely(const std::filesystem::path &target,
                          const std::string &tx_id, bool *used_deferred,
                          std::string *deferred_path,
                          std::string *out_error) const override;
};

struct InstallOptions {
  std::filesystem::path package_dir;
  std::optional<std::string> server;
  std::optional<CoexistencePolicy> coexistence_policy;
  std::optional<uint32_t> connect_timeout_ms;
  std::optional<uint32_t> max_connect_retries;
  std::optional<uint32_t> probe_timeout_ms;
  std::optional<std::string> workload_id;
  std::optional<bool> allow_user_override;
  std::optional<bool> enabled;
  bool dry_run = false;
  bool use_registry = false; // Single config store on real Windows installs
  bool enforce_acls = false; // Fail-closed admin ACLs on real Windows installs
  // Internal unit-test failure injection hook (not exposed via CLI).
  std::string test_fail_stage;
};

struct UninstallOptions {
  bool purge_config = false;
  bool dry_run = false;
  bool use_registry = false;
  bool enforce_acls = false;
};

struct OperationResult {
  bool ok = false;
  bool rolled_back = false;
  bool recovered_interrupted = false;
  bool restart_apps_required = false;
  bool reboot_required = false;
  bool mutated_system_dir = false;
  std::string tx_id;
  std::string active_version;
  std::vector<std::string> installed_files;
  std::vector<std::string> removed_files;
  std::vector<std::string> preserved_foreign_files;
  std::vector<std::string> deferred_delete_files;
  std::vector<LockingProcessInfo> locking_processes;
  std::vector<std::string> warnings;
  std::string error;
};

class WinDriverInstaller {
public:
  WinDriverInstaller(InstallerPaths paths, HostEnvironment host,
                     const IFileMetadataProbe *probe = nullptr,
                     const IFileLockHandler *lock_handler = nullptr);

  OperationResult recover_interrupted_transaction(bool use_registry = false,
                                                  bool enforce_acls = false);
  OperationResult install_or_upgrade(const InstallOptions &options,
                                     bool is_upgrade = false);
  OperationResult repair(const InstallOptions &options);
  OperationResult rollback(bool use_registry = false,
                           bool enforce_acls = false);
  OperationResult uninstall(const UninstallOptions &options);

  const InstallerPaths &paths() const { return paths_; }

private:
  struct FilePlacement {
    ManifestFileEntry entry;
    std::filesystem::path staged_path;
    std::filesystem::path destination_path;
    bool shared_system_file = false;
  };

  struct BackupEntry {
    std::string destination_path;
    std::string backup_file;
    std::string
        placed_sha256; // Exact SHA-256 Lupine placed (for safe rollback)
    bool existed_before = false;
    bool shared_system_file = false;
  };

  struct TransactionJournal {
    std::string tx_id;
    std::string operation;
    std::string stage; // staging, backing_up, activating, configuring,
                       // committed, rolled_back
    std::string backup_dir;
    std::string staging_dir;
    std::string previous_version;
    std::string target_version;
    bool had_previous_ownership = false;
    bool had_previous_manifest = false;
    bool had_previous_config = false;
    std::vector<BackupEntry> backups;
  };

  bool load_journal(const std::filesystem::path &path,
                    TransactionJournal *out) const;
  bool save_journal(const std::filesystem::path &path,
                    const TransactionJournal &journal,
                    std::string *out_error) const;
  bool is_allowed_destination(const std::filesystem::path &dst) const;
  bool load_active_config(bool use_registry, PersistentConfig *out) const;
  bool save_active_config(bool use_registry, const PersistentConfig &cfg,
                          std::string *out_error) const;
  bool execute_rollback_from_journal(const TransactionJournal &journal,
                                     bool use_registry,
                                     OperationResult *result);
  std::vector<FilePlacement>
  plan_placements(const PackageManifest &manifest,
                  const std::filesystem::path &staging_dir,
                  bool mutate_system_dir) const;

  InstallerPaths paths_;
  HostEnvironment host_;
  DefaultFileMetadataProbe default_probe_;
  DefaultFileLockHandler default_lock_handler_;
  const IFileMetadataProbe *probe_;
  const IFileLockHandler *lock_handler_;
};

} // namespace lupine::windriver

#endif

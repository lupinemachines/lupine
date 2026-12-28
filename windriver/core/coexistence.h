#ifndef LUPINE_WINDRIVER_COEXISTENCE_H
#define LUPINE_WINDRIVER_COEXISTENCE_H

#include "windriver/core/config.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lupine::windriver {

enum class FileOwnershipKind {
  Absent,
  LupineOwned,
  NvidiaDriver,
  ThirdPartyUnknown,
};

struct FileIdentityInfo {
  bool exists = false;
  bool is_reparse = false;
  std::string sha256;
  uint64_t size_bytes = 0;
  std::string company_name;
  std::string product_name;
  std::string file_version;
};

struct OwnershipRecord {
  std::string target_path;
  std::string role;
  std::string lupine_sha256;
  std::string installed_version;
  uint64_t installed_at_epoch_ms = 0;
  bool shared_system_file = false;
};

struct OwnershipDatabase {
  uint32_t schema_version = 1;
  std::string package_version;
  std::string install_root;
  std::string system_dir;
  CoexistencePolicy coexistence_policy = CoexistencePolicy::Refuse;
  std::vector<OwnershipRecord> records;

  const OwnershipRecord *find_by_path(const std::string &target_path) const;
  void upsert(OwnershipRecord record);
};

class IFileMetadataProbe {
public:
  virtual ~IFileMetadataProbe() = default;
  virtual FileIdentityInfo
  inspect_file(const std::filesystem::path &path) const = 0;
  virtual bool host_has_local_nvidia_driver() const = 0;
};

class DefaultFileMetadataProbe : public IFileMetadataProbe {
public:
  explicit DefaultFileMetadataProbe(bool check_host_nvidia_registry = true);
  FileIdentityInfo
  inspect_file(const std::filesystem::path &path) const override;
  bool host_has_local_nvidia_driver() const override;

private:
  bool check_host_nvidia_registry_ = true;
};

struct TargetConflictReport {
  std::string target_path;
  std::string role;
  FileOwnershipKind kind = FileOwnershipKind::Absent;
  FileIdentityInfo identity;
  std::string reason;
};

struct CoexistenceDecision {
  bool allowed = false;
  bool mutate_system_dir = false;
  bool local_nvidia_detected = false;
  std::vector<TargetConflictReport> reports;
  std::string summary;
};

const char *file_ownership_kind_name(FileOwnershipKind kind);

FileOwnershipKind classify_target_file(const std::filesystem::path &target_path,
                                       const OwnershipDatabase &ownership_db,
                                       const IFileMetadataProbe &probe,
                                       FileIdentityInfo *out_info = nullptr);

CoexistenceDecision evaluate_coexistence(
    const std::vector<std::pair<std::filesystem::path, std::string>>
        &shared_targets,
    CoexistencePolicy policy, const OwnershipDatabase &ownership_db,
    const IFileMetadataProbe &probe);

// Strict SHA-256 verification: returns true iff target exists, is not a
// reparse point, and its SHA-256 matches expected_lupine_sha256 exactly.
bool file_matches_owned_sha256(const std::filesystem::path &target_path,
                               const std::string &expected_lupine_sha256,
                               const IFileMetadataProbe &probe,
                               std::string *out_reason = nullptr);

bool parse_ownership_db_json(const std::string &text, OwnershipDatabase *out,
                             std::string *out_error = nullptr);
std::string serialize_ownership_db_json(const OwnershipDatabase &db);
bool load_ownership_db_file(const std::filesystem::path &path,
                            OwnershipDatabase *out,
                            std::string *out_error = nullptr);
bool save_ownership_db_file(const std::filesystem::path &path,
                            const OwnershipDatabase &db,
                            std::string *out_error = nullptr);

} // namespace lupine::windriver

#endif

#include "windriver/core/coexistence.h"
#include "windriver/core/json_util.h"
#include "windriver/core/sha256.h"
#include "windriver/core/util.h"

#include <algorithm>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace lupine::windriver {

namespace {

std::string normalize_path_key(const std::string &path) {
  std::string out = std::filesystem::path(path).lexically_normal().string();
  std::replace(out.begin(), out.end(), '\\', '/');
#ifdef _WIN32
  out = to_lower_ascii(out);
#endif
  return out;
}

#ifdef _WIN32
std::string query_pe_version_string(const void *version_block,
                                    const wchar_t *key) {
  struct LangCodePage {
    WORD language;
    WORD code_page;
  };
  LangCodePage *translations = nullptr;
  UINT trans_bytes = 0;
  std::vector<LangCodePage> candidates;
  if (VerQueryValueW(version_block, L"\\VarFileInfo\\Translation",
                     reinterpret_cast<LPVOID *>(&translations), &trans_bytes) &&
      translations != nullptr && trans_bytes >= sizeof(LangCodePage)) {
    for (size_t i = 0; i < trans_bytes / sizeof(LangCodePage); ++i) {
      candidates.push_back(translations[i]);
    }
  }
  candidates.push_back({0x0409, 0x04B0});
  candidates.push_back({0x0409, 0x04E4});

  for (const auto &cp : candidates) {
    wchar_t subblock[128] = {};
    swprintf(subblock, 128, L"\\StringFileInfo\\%04x%04x\\%ls", cp.language,
             cp.code_page, key);
    wchar_t *value = nullptr;
    UINT len = 0;
    if (VerQueryValueW(version_block, subblock,
                       reinterpret_cast<LPVOID *>(&value), &len) &&
        value != nullptr && len > 0) {
      return wide_to_utf8(std::wstring(value));
    }
  }
  return {};
}

void inspect_pe_version_info(const std::filesystem::path &path,
                             FileIdentityInfo *info) {
  DWORD handle = 0;
  DWORD size = GetFileVersionInfoSizeW(path.c_str(), &handle);
  if (size == 0) {
    return;
  }
  std::vector<uint8_t> block(size);
  if (!GetFileVersionInfoW(path.c_str(), 0, size, block.data())) {
    return;
  }
  info->company_name = query_pe_version_string(block.data(), L"CompanyName");
  info->product_name = query_pe_version_string(block.data(), L"ProductName");
  info->file_version = query_pe_version_string(block.data(), L"FileVersion");
}
#endif

} // namespace

const OwnershipRecord *
OwnershipDatabase::find_by_path(const std::string &target_path) const {
  std::string needle = normalize_path_key(target_path);
  for (const auto &rec : records) {
    if (normalize_path_key(rec.target_path) == needle) {
      return &rec;
    }
  }
  return nullptr;
}

void OwnershipDatabase::upsert(OwnershipRecord record) {
  std::string needle = normalize_path_key(record.target_path);
  for (auto &rec : records) {
    if (normalize_path_key(rec.target_path) == needle) {
      rec = std::move(record);
      return;
    }
  }
  records.push_back(std::move(record));
}

DefaultFileMetadataProbe::DefaultFileMetadataProbe(
    bool check_host_nvidia_registry)
    : check_host_nvidia_registry_(check_host_nvidia_registry) {}

FileIdentityInfo DefaultFileMetadataProbe::inspect_file(
    const std::filesystem::path &path) const {
  FileIdentityInfo info;
  if (is_reparse_or_symlink(path)) {
    info.exists = true;
    info.is_reparse = true;
    return info;
  }
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return info;
  }
  info.exists = true;
  sha256_file_hex(path, &info.sha256, &info.size_bytes);
#ifdef _WIN32
  inspect_pe_version_info(path, &info);
#endif
  return info;
}

bool DefaultFileMetadataProbe::host_has_local_nvidia_driver() const {
  if (!check_host_nvidia_registry_) {
    return false;
  }
#ifdef _WIN32
  HKEY key = nullptr;
  if (RegOpenKeyExW(HKEY_LOCAL_MACHINE,
                    L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm", 0,
                    KEY_READ, &key) == ERROR_SUCCESS) {
    RegCloseKey(key);
    return true;
  }
#endif
  return false;
}

const char *file_ownership_kind_name(FileOwnershipKind kind) {
  switch (kind) {
  case FileOwnershipKind::Absent:
    return "absent";
  case FileOwnershipKind::LupineOwned:
    return "lupine-owned";
  case FileOwnershipKind::NvidiaDriver:
    return "nvidia-driver";
  case FileOwnershipKind::ThirdPartyUnknown:
    return "third-party-unknown";
  }
  return "unknown";
}

FileOwnershipKind classify_target_file(const std::filesystem::path &target_path,
                                       const OwnershipDatabase &ownership_db,
                                       const IFileMetadataProbe &probe,
                                       FileIdentityInfo *out_info) {
  FileIdentityInfo info = probe.inspect_file(target_path);
  if (out_info != nullptr) {
    *out_info = info;
  }
  if (!info.exists) {
    return FileOwnershipKind::Absent;
  }
  if (info.is_reparse) {
    return FileOwnershipKind::ThirdPartyUnknown;
  }
  const OwnershipRecord *recorded =
      ownership_db.find_by_path(target_path.string());
  if (recorded != nullptr) {
    // When an ownership record exists, require exact SHA-256 match. Never fall
    // back to string/metadata heuristics if the on-disk hash changed.
    if (!recorded->lupine_sha256.empty() && !info.sha256.empty() &&
        equals_ci(recorded->lupine_sha256, info.sha256)) {
      return FileOwnershipKind::LupineOwned;
    }
    if (contains_ci(info.company_name, "NVIDIA") ||
        contains_ci(info.product_name, "NVIDIA")) {
      return FileOwnershipKind::NvidiaDriver;
    }
    return FileOwnershipKind::ThirdPartyUnknown;
  }
  if (contains_ci(info.company_name, "NVIDIA") ||
      contains_ci(info.product_name, "NVIDIA")) {
    return FileOwnershipKind::NvidiaDriver;
  }
  return FileOwnershipKind::ThirdPartyUnknown;
}

CoexistenceDecision evaluate_coexistence(
    const std::vector<std::pair<std::filesystem::path, std::string>>
        &shared_targets,
    CoexistencePolicy policy, const OwnershipDatabase &ownership_db,
    const IFileMetadataProbe &probe) {
  CoexistenceDecision decision;
  decision.local_nvidia_detected = probe.host_has_local_nvidia_driver();

  bool any_conflict = false;
  std::ostringstream conflict_reasons;
  if (decision.local_nvidia_detected) {
    any_conflict = true;
    conflict_reasons << "Local NVIDIA driver (nvlddmkm) detected; ";
  }

  for (const auto &[path, role] : shared_targets) {
    TargetConflictReport report;
    report.target_path = path.string();
    report.role = role;
    report.kind =
        classify_target_file(path, ownership_db, probe, &report.identity);

    if (report.kind == FileOwnershipKind::NvidiaDriver) {
      any_conflict = true;
      report.reason = "Existing NVIDIA-owned file at " + path.string();
      conflict_reasons << report.reason << "; ";
    } else if (report.kind == FileOwnershipKind::ThirdPartyUnknown) {
      any_conflict = true;
      report.reason = report.identity.is_reparse
                          ? ("Refusing symlink/reparse target " + path.string())
                          : ("Existing non-Lupine file at " + path.string() +
                             " (sha256=" + report.identity.sha256 + ")");
      conflict_reasons << report.reason << "; ";
    } else if (report.kind == FileOwnershipKind::LupineOwned) {
      report.reason = "Existing file matches Lupine ownership SHA-256";
    } else {
      report.reason = "Target path is absent";
    }
    decision.reports.push_back(std::move(report));
  }

  if (policy == CoexistencePolicy::SideBySide) {
    decision.allowed = true;
    decision.mutate_system_dir = false;
    decision.summary =
        "Side-by-side mode: System32 will not be populated; Lupine DLLs are "
        "installed under the install directory only.";
    return decision;
  }

  if (any_conflict) {
    decision.allowed = false;
    decision.mutate_system_dir = false;
    decision.summary =
        "Refusing to modify System32 due to coexistence conflict: " +
        conflict_reasons.str() +
        "Use --coexistence side-by-side to avoid touching System32.";
    return decision;
  }

  decision.allowed = true;
  decision.mutate_system_dir = true;
  decision.summary =
      "Coexistence checks passed: shared targets are absent or Lupine-owned.";
  return decision;
}

bool file_matches_owned_sha256(const std::filesystem::path &target_path,
                               const std::string &expected_lupine_sha256,
                               const IFileMetadataProbe &probe,
                               std::string *out_reason) {
  FileIdentityInfo info = probe.inspect_file(target_path);
  if (!info.exists) {
    if (out_reason != nullptr) {
      *out_reason = "File already absent";
    }
    return false;
  }
  if (info.is_reparse) {
    if (out_reason != nullptr) {
      *out_reason =
          "Refusing to modify symlink/reparse point: " + target_path.string();
    }
    return false;
  }
  if (!expected_lupine_sha256.empty() && !info.sha256.empty() &&
      equals_ci(info.sha256, expected_lupine_sha256)) {
    if (out_reason != nullptr) {
      *out_reason = "SHA-256 matches Lupine-placed hash";
    }
    return true;
  }
  if (out_reason != nullptr) {
    *out_reason = "Ownership changed for " + target_path.string() +
                  " (on-disk sha256=" + info.sha256 +
                  ", expected=" + expected_lupine_sha256 +
                  "); preserving foreign file";
  }
  return false;
}

bool parse_ownership_db_json(const std::string &text, OwnershipDatabase *out,
                             std::string *out_error) {
  if (out == nullptr) {
    return false;
  }
  JsonValue root;
  if (!json_parse(text, &root, out_error) || !root.is_object()) {
    return false;
  }
  OwnershipDatabase db;
  db.schema_version = static_cast<uint32_t>(root.get_int("schema_version", 1));
  db.package_version = root.get_string("package_version");
  db.install_root = root.get_string("install_root");
  db.system_dir = root.get_string("system_dir");
  parse_coexistence_policy(root.get_string("coexistence_policy", "refuse"),
                           &db.coexistence_policy);
  if (const JsonValue *recs = root.find("records");
      recs != nullptr && recs->is_array()) {
    for (const auto &item : recs->array_val) {
      if (!item.is_object()) {
        continue;
      }
      OwnershipRecord rec;
      rec.target_path = item.get_string("target_path");
      rec.role = item.get_string("role");
      rec.lupine_sha256 = to_lower_ascii(item.get_string("lupine_sha256"));
      rec.installed_version = item.get_string("installed_version");
      rec.installed_at_epoch_ms = static_cast<uint64_t>(
          std::max<int64_t>(0, item.get_int("installed_at_epoch_ms", 0)));
      rec.shared_system_file = item.get_bool("shared_system_file", false);
      if (!rec.target_path.empty()) {
        db.records.push_back(std::move(rec));
      }
    }
  }
  *out = std::move(db);
  return true;
}

std::string serialize_ownership_db_json(const OwnershipDatabase &db) {
  std::map<std::string, JsonValue> obj;
  obj["schema_version"] = JsonValue::make_int(db.schema_version);
  obj["package_version"] = JsonValue::make_string(db.package_version);
  obj["install_root"] = JsonValue::make_string(db.install_root);
  obj["system_dir"] = JsonValue::make_string(db.system_dir);
  obj["coexistence_policy"] =
      JsonValue::make_string(coexistence_policy_name(db.coexistence_policy));

  std::vector<JsonValue> recs;
  recs.reserve(db.records.size());
  for (const auto &rec : db.records) {
    std::map<std::string, JsonValue> r;
    r["target_path"] = JsonValue::make_string(rec.target_path);
    r["role"] = JsonValue::make_string(rec.role);
    r["lupine_sha256"] =
        JsonValue::make_string(to_lower_ascii(rec.lupine_sha256));
    r["installed_version"] = JsonValue::make_string(rec.installed_version);
    r["installed_at_epoch_ms"] =
        JsonValue::make_int(static_cast<int64_t>(rec.installed_at_epoch_ms));
    r["shared_system_file"] = JsonValue::make_bool(rec.shared_system_file);
    recs.push_back(JsonValue::make_object(std::move(r)));
  }
  obj["records"] = JsonValue::make_array(std::move(recs));
  return json_serialize(JsonValue::make_object(std::move(obj)), 2);
}

bool load_ownership_db_file(const std::filesystem::path &path,
                            OwnershipDatabase *out, std::string *out_error) {
  std::string text;
  return read_file_text(path, &text, out_error) &&
         parse_ownership_db_json(text, out, out_error);
}

bool save_ownership_db_file(const std::filesystem::path &path,
                            const OwnershipDatabase &db,
                            std::string *out_error) {
  return write_file_atomic(path, serialize_ownership_db_json(db), out_error);
}

} // namespace lupine::windriver

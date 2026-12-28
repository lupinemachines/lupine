#include "windriver/core/manifest.h"
#include "windriver/core/json_util.h"
#include "windriver/core/sha256.h"
#include "windriver/core/util.h"

#include <algorithm>
#include <set>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace lupine::windriver {

namespace {

bool is_hex_sha256(const std::string &value) {
  if (value.size() != 64) {
    return false;
  }
  return std::all_of(value.begin(), value.end(), [](unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
           (c >= 'A' && c <= 'F');
  });
}

} // namespace

const char *allowed_filename_for_role(const std::string &role) {
  if (role == "system32_cuda") {
    return "nvcuda.dll";
  }
  if (role == "system32_nvml") {
    return "nvml.dll";
  }
  if (role == "install_cli") {
    return "lupine-windriver.exe";
  }
  if (role == "install_svc") {
    return "lupine-windriver-svc.exe";
  }
  if (role == "installer_script") {
    return "Install-LupineWinDriver.ps1";
  }
  return nullptr;
}

HostEnvironment detect_host_environment() {
  HostEnvironment env;
#ifdef _WIN32
  env.os_name = "windows";
#if defined(_M_ARM64) || defined(__aarch64__)
  env.architecture = "arm64";
#else
  env.architecture = "x86_64";
#endif
  HKEY key = nullptr;
  if (RegOpenKeyExW(HKEY_LOCAL_MACHINE,
                    L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", 0,
                    KEY_READ, &key) == ERROR_SUCCESS) {
    wchar_t buf[32] = {};
    DWORD type = 0, bytes = sizeof(buf);
    if (RegQueryValueExW(key, L"CurrentBuildNumber", nullptr, &type,
                         reinterpret_cast<LPBYTE>(buf),
                         &bytes) == ERROR_SUCCESS &&
        type == REG_SZ) {
      env.os_build = static_cast<uint32_t>(_wtoi(buf));
    }
    RegCloseKey(key);
  }
#elif defined(__APPLE__)
  env.os_name = "macos";
  env.architecture =
#if defined(__aarch64__)
      "arm64";
#else
      "x86_64";
#endif
  env.os_build = 0;
#else
  env.os_name = "linux";
  env.architecture =
#if defined(__aarch64__)
      "arm64";
#else
      "x86_64";
#endif
  env.os_build = 0;
#endif
  return env;
}

bool is_safe_relative_path(const std::string &relative_path) {
  if (relative_path.empty() || relative_path.front() == '/' ||
      relative_path.front() == '\\' ||
      (relative_path.size() >= 2 && relative_path[1] == ':')) {
    return false;
  }
  // Reject backslashes or traversal segments uniformly across platforms.
  if (relative_path.find('\\') != std::string::npos) {
    return false;
  }
  std::filesystem::path p(relative_path);
  if (p.is_absolute()) {
    return false;
  }
  for (const auto &part : p) {
    if (part == ".." || part == ".") {
      return false;
    }
  }
  return true;
}

bool parse_manifest_json(const std::string &text, PackageManifest *out,
                         std::string *out_error) {
  if (out == nullptr) {
    return false;
  }
  JsonValue root;
  if (!json_parse(text, &root, out_error) || !root.is_object()) {
    if (out_error != nullptr && out_error->empty()) {
      *out_error = "Manifest root must be a JSON object";
    }
    return false;
  }
  PackageManifest manifest;
  manifest.schema_version =
      static_cast<uint32_t>(root.get_int("schema_version", 0));
  if (manifest.schema_version != 1) {
    if (out_error != nullptr) {
      *out_error = "Unsupported manifest schema_version: " +
                   std::to_string(manifest.schema_version);
    }
    return false;
  }
  manifest.package_version = root.get_string("package_version");
  manifest.cuda_header_version = root.get_string("cuda_header_version");
  manifest.nvml_header_version = root.get_string("nvml_header_version");
  manifest.architecture = root.get_string("architecture");
  manifest.min_os_build =
      static_cast<uint32_t>(root.get_int("min_os_build", 17763));

  const JsonValue *files = root.find("files");
  if (files == nullptr || !files->is_array()) {
    if (out_error != nullptr) {
      *out_error = "Manifest missing required 'files' array";
    }
    return false;
  }
  std::set<std::string> seen_roles;
  for (const auto &item : files->array_val) {
    if (!item.is_object()) {
      if (out_error != nullptr) {
        *out_error = "Manifest file entry must be an object";
      }
      return false;
    }
    ManifestFileEntry entry;
    entry.name = item.get_string("name");
    entry.relative_path = item.get_string("relative_path");
    entry.target_role = item.get_string("target_role");
    entry.sha256 = to_lower_ascii(item.get_string("sha256"));
    entry.size_bytes = static_cast<uint64_t>(
        std::max<int64_t>(0, item.get_int("size_bytes", 0)));
    entry.required = item.get_bool("required", true);

    const char *expected_name = allowed_filename_for_role(entry.target_role);
    if (expected_name == nullptr) {
      if (out_error != nullptr) {
        *out_error = "Unsupported manifest target_role: " + entry.target_role;
      }
      return false;
    }
    if (entry.name != expected_name) {
      if (out_error != nullptr) {
        *out_error = "Manifest entry name '" + entry.name +
                     "' does not match allowed filename '" + expected_name +
                     "' for role '" + entry.target_role + "'";
      }
      return false;
    }
    if (!seen_roles.insert(entry.target_role).second) {
      if (out_error != nullptr) {
        *out_error = "Duplicate target_role in manifest: " + entry.target_role;
      }
      return false;
    }
    if (!is_safe_relative_path(entry.relative_path) ||
        !is_hex_sha256(entry.sha256)) {
      if (out_error != nullptr) {
        *out_error = "Invalid relative_path or sha256 for " + entry.name;
      }
      return false;
    }
    manifest.files.push_back(std::move(entry));
  }
  *out = std::move(manifest);
  return true;
}

std::string serialize_manifest_json(const PackageManifest &manifest) {
  std::map<std::string, JsonValue> obj;
  obj["schema_version"] = JsonValue::make_int(manifest.schema_version);
  obj["package_version"] = JsonValue::make_string(manifest.package_version);
  obj["cuda_header_version"] =
      JsonValue::make_string(manifest.cuda_header_version);
  obj["nvml_header_version"] =
      JsonValue::make_string(manifest.nvml_header_version);
  obj["architecture"] = JsonValue::make_string(manifest.architecture);
  obj["min_os_build"] = JsonValue::make_int(manifest.min_os_build);

  std::vector<JsonValue> files;
  files.reserve(manifest.files.size());
  for (const auto &entry : manifest.files) {
    std::map<std::string, JsonValue> f;
    f["name"] = JsonValue::make_string(entry.name);
    f["relative_path"] = JsonValue::make_string(entry.relative_path);
    f["target_role"] = JsonValue::make_string(entry.target_role);
    f["sha256"] = JsonValue::make_string(to_lower_ascii(entry.sha256));
    f["size_bytes"] =
        JsonValue::make_int(static_cast<int64_t>(entry.size_bytes));
    f["required"] = JsonValue::make_bool(entry.required);
    files.push_back(JsonValue::make_object(std::move(f)));
  }
  obj["files"] = JsonValue::make_array(std::move(files));
  return json_serialize(JsonValue::make_object(std::move(obj)), 2);
}

bool load_manifest_file(const std::filesystem::path &path, PackageManifest *out,
                        std::string *out_error) {
  std::string text;
  return read_file_text(path, &text, out_error) &&
         parse_manifest_json(text, out, out_error);
}

bool save_manifest_file(const std::filesystem::path &path,
                        const PackageManifest &manifest,
                        std::string *out_error) {
  return write_file_atomic(path, serialize_manifest_json(manifest), out_error);
}

ManifestVerificationResult
verify_package_manifest(const PackageManifest &manifest,
                        const std::filesystem::path &package_dir,
                        const HostEnvironment &host) {
  ManifestVerificationResult result;
  if (manifest.schema_version != 1) {
    result.errors.push_back("Unsupported manifest schema version");
  }
  if (manifest.package_version.empty()) {
    result.errors.push_back("Manifest missing package_version");
  }
  if (manifest.architecture != "x86_64" && manifest.architecture != "arm64") {
    result.errors.push_back("Unsupported manifest architecture: " +
                            manifest.architecture);
  } else if (!host.architecture.empty() &&
             manifest.architecture != host.architecture) {
    result.errors.push_back("Architecture mismatch: package is " +
                            manifest.architecture + " but host is " +
                            host.architecture);
  }
  if (host.os_name == "windows" && host.os_build != 0 &&
      host.os_build < manifest.min_os_build) {
    result.errors.push_back("Unsupported Windows build " +
                            std::to_string(host.os_build) + " (minimum " +
                            std::to_string(manifest.min_os_build) + ")");
  }

  bool has_cuda_dll = false;
  std::set<std::string> seen_roles;
  for (const auto &entry : manifest.files) {
    const char *expected_name = allowed_filename_for_role(entry.target_role);
    if (expected_name == nullptr || entry.name != expected_name) {
      result.errors.push_back("Disallowed manifest entry name/role: " +
                              entry.name + " (" + entry.target_role + ")");
      continue;
    }
    if (!seen_roles.insert(entry.target_role).second) {
      result.errors.push_back("Duplicate manifest target_role: " +
                              entry.target_role);
      continue;
    }
    if (entry.target_role == "system32_cuda") {
      has_cuda_dll = true;
    }
    if (!is_safe_relative_path(entry.relative_path)) {
      result.errors.push_back("Unsafe relative_path: " + entry.relative_path);
      continue;
    }
    std::filesystem::path full_path = package_dir / entry.relative_path;
    if (is_reparse_or_symlink(full_path)) {
      result.errors.push_back("Refusing symlink/reparse package file: " +
                              entry.relative_path);
      continue;
    }
    std::error_code ec;
    if (!std::filesystem::exists(full_path, ec)) {
      if (entry.required) {
        result.errors.push_back("Missing required package file: " +
                                entry.relative_path);
      }
      continue;
    }
    std::string actual_hex;
    uint64_t actual_size = 0;
    std::string hash_err;
    if (!sha256_file_hex(full_path, &actual_hex, &actual_size, &hash_err)) {
      result.errors.push_back(hash_err);
      continue;
    }
    if (entry.size_bytes != 0 && actual_size != entry.size_bytes) {
      result.errors.push_back("Size mismatch for " + entry.relative_path);
      continue;
    }
    if (to_lower_ascii(entry.sha256) != actual_hex) {
      result.errors.push_back("SHA-256 mismatch for " + entry.relative_path);
      continue;
    }
    result.verified_files.push_back(entry.relative_path);
  }

  if (!has_cuda_dll) {
    result.errors.push_back(
        "Manifest must declare a required system32_cuda (nvcuda.dll) entry");
  }
  result.ok = result.errors.empty();
  return result;
}

} // namespace lupine::windriver

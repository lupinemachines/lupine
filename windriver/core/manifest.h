#ifndef LUPINE_WINDRIVER_MANIFEST_H
#define LUPINE_WINDRIVER_MANIFEST_H

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lupine::windriver {

struct ManifestFileEntry {
  std::string name;
  std::string relative_path;
  // Allowed target roles (each maps to one fixed filename):
  //   "system32_cuda"    -> nvcuda.dll
  //   "system32_nvml"    -> nvml.dll
  //   "install_cli"      -> lupine-windriver.exe
  //   "install_svc"      -> lupine-windriver-svc.exe
  //   "installer_script" -> Install-LupineWinDriver.ps1
  std::string target_role;
  std::string sha256;
  uint64_t size_bytes = 0;
  bool required = true;
};

struct PackageManifest {
  uint32_t schema_version = 1;
  std::string package_version;
  std::string cuda_header_version;
  std::string nvml_header_version;
  std::string architecture;      // "x86_64" or "arm64"
  uint32_t min_os_build = 17763; // Windows 10 1809+
  std::vector<ManifestFileEntry> files;
};

struct HostEnvironment {
  std::string os_name = "windows";
  std::string architecture = "x86_64";
  uint32_t os_build = 22621;
};

struct ManifestVerificationResult {
  bool ok = false;
  std::vector<std::string> errors;
  std::vector<std::string> verified_files;
};

HostEnvironment detect_host_environment();
const char *allowed_filename_for_role(const std::string &role);
bool is_safe_relative_path(const std::string &relative_path);

bool parse_manifest_json(const std::string &text, PackageManifest *out,
                         std::string *out_error = nullptr);
std::string serialize_manifest_json(const PackageManifest &manifest);

bool load_manifest_file(const std::filesystem::path &path, PackageManifest *out,
                        std::string *out_error = nullptr);
bool save_manifest_file(const std::filesystem::path &path,
                        const PackageManifest &manifest,
                        std::string *out_error = nullptr);

ManifestVerificationResult
verify_package_manifest(const PackageManifest &manifest,
                        const std::filesystem::path &package_dir,
                        const HostEnvironment &host);

} // namespace lupine::windriver

#endif

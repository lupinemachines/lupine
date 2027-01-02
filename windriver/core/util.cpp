#include "windriver/core/util.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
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
#include <aclapi.h>
#include <sddl.h>
// clang-format on
#endif

namespace lupine::windriver {

uint64_t now_epoch_ms() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch())
          .count());
}

std::string trim(const std::string &value) {
  size_t begin = 0;
  while (begin < value.size() &&
         std::isspace(static_cast<unsigned char>(value[begin]))) {
    ++begin;
  }
  size_t end = value.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(value[end - 1]))) {
    --end;
  }
  return value.substr(begin, end - begin);
}

std::string to_lower_ascii(std::string value) {
  std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

bool equals_ci(const std::string &a, const std::string &b) {
  return to_lower_ascii(a) == to_lower_ascii(b);
}

bool contains_ci(const std::string &haystack, const std::string &needle) {
  return to_lower_ascii(haystack).find(to_lower_ascii(needle)) !=
         std::string::npos;
}

bool is_reparse_or_symlink(const std::filesystem::path &path) {
#ifdef _WIN32
  DWORD attrs = GetFileAttributesW(path.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES) {
    return false;
  }
  return (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
  std::error_code ec;
  return std::filesystem::is_symlink(path, ec);
#endif
}

bool path_is_strictly_inside(const std::filesystem::path &candidate,
                             const std::filesystem::path &root) {
  if (candidate.empty() || root.empty()) {
    return false;
  }
  std::filesystem::path norm_cand = candidate.lexically_normal();
  std::filesystem::path norm_root = root.lexically_normal();
  auto cand_it = norm_cand.begin();
  auto root_it = norm_root.begin();
  for (; root_it != norm_root.end(); ++root_it, ++cand_it) {
    if (cand_it == norm_cand.end()) {
      return false;
    }
#ifdef _WIN32
    if (!equals_ci(cand_it->string(), root_it->string())) {
      return false;
    }
#else
    if (*cand_it != *root_it) {
      return false;
    }
#endif
  }
  if (cand_it == norm_cand.end()) {
    return false;
  }
  for (; cand_it != norm_cand.end(); ++cand_it) {
    if (*cand_it == "..") {
      return false;
    }
  }
  return true;
}

bool read_file_text(const std::filesystem::path &path, std::string *out,
                    std::string *out_error) {
  if (is_reparse_or_symlink(path)) {
    if (out_error != nullptr) {
      *out_error = "Refusing to read symlink/reparse point: " + path.string();
    }
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (out_error != nullptr) {
      *out_error = "Failed to open " + path.string();
    }
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  if (in.bad()) {
    if (out_error != nullptr) {
      *out_error = "Failed to read " + path.string();
    }
    return false;
  }
  *out = ss.str();
  return true;
}

bool write_file_atomic(const std::filesystem::path &path,
                       const std::string &content, std::string *out_error) {
  if (is_reparse_or_symlink(path)) {
    if (out_error != nullptr) {
      *out_error = "Refusing to write symlink/reparse point: " + path.string();
    }
    return false;
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    if (is_reparse_or_symlink(path.parent_path())) {
      if (out_error != nullptr) {
        *out_error = "Refusing to write inside symlink/reparse directory: " +
                     path.parent_path().string();
      }
      return false;
    }
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (out_error != nullptr) {
        *out_error = "Failed to create directory " +
                     path.parent_path().string() + ": " + ec.message();
      }
      return false;
    }
  }
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  if (is_reparse_or_symlink(tmp)) {
    if (out_error != nullptr) {
      *out_error = "Refusing to overwrite temp symlink: " + tmp.string();
    }
    return false;
  }
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      if (out_error != nullptr) {
        *out_error = "Failed to open temp file " + tmp.string();
      }
      return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out.good()) {
      if (out_error != nullptr) {
        *out_error = "Failed to write temp file " + tmp.string();
      }
      return false;
    }
  }
#ifdef _WIN32
  if (!MoveFileExW(tmp.c_str(), path.c_str(),
                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    DWORD err = GetLastError();
    std::filesystem::remove(tmp, ec);
    if (out_error != nullptr) {
      *out_error = "Failed to atomically replace " + path.string() +
                   " (Win32 error " + std::to_string(err) + ")";
    }
    return false;
  }
#else
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    if (out_error != nullptr) {
      *out_error = "Failed to replace " + path.string() + ": " + ec.message();
    }
    return false;
  }
#endif
  return true;
}

bool ensure_secure_dir(const std::filesystem::path &dir, bool admin_only_read,
                       bool enforce_acls, std::string *out_error) {
  std::error_code ec;
  // Walk existing ancestors down to dir to reject reparse points along the way.
  std::filesystem::path accum;
  for (const auto &part : dir.lexically_normal()) {
    accum /= part;
    if (std::filesystem::exists(accum, ec) && is_reparse_or_symlink(accum)) {
      if (out_error != nullptr) {
        *out_error =
            "Refusing directory with reparse point/symlink component: " +
            accum.string();
      }
      return false;
    }
  }
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    if (out_error != nullptr) {
      *out_error =
          "Failed to create directory " + dir.string() + ": " + ec.message();
    }
    return false;
  }
  if (is_reparse_or_symlink(dir)) {
    if (out_error != nullptr) {
      *out_error =
          "Target directory is a reparse point/symlink: " + dir.string();
    }
    return false;
  }
#ifdef _WIN32
  if (enforce_acls) {
    // Protected DACL owned by Administrators/SYSTEM; fail closed on any error.
    const wchar_t *sddl =
        admin_only_read
            ? L"D:P(A;OICI;GA;;;SY)(A;OICI;GA;;;BA)"
            : L"D:P(A;OICI;GA;;;SY)(A;OICI;GA;;;BA)(A;OICI;GR;;;BU)";
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, SDDL_REVISION_1, &sd, nullptr)) {
      if (out_error != nullptr) {
        *out_error = "Failed to construct ACL descriptor (Win32 error " +
                     std::to_string(GetLastError()) + ")";
      }
      return false;
    }
    BOOL dacl_present = FALSE;
    BOOL dacl_defaulted = FALSE;
    PACL dacl = nullptr;
    bool ok = false;
    if (GetSecurityDescriptorDacl(sd, &dacl_present, &dacl, &dacl_defaulted) &&
        dacl_present && dacl != nullptr) {
      DWORD rc = SetNamedSecurityInfoW(
          const_cast<LPWSTR>(dir.c_str()), SE_FILE_OBJECT,
          DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
          nullptr, nullptr, dacl, nullptr);
      if (rc == ERROR_SUCCESS) {
        ok = true;
      } else if (out_error != nullptr) {
        *out_error = "Failed to apply protected ACL to " + dir.string() +
                     " (Win32 error " + std::to_string(rc) + ")";
      }
    }
    LocalFree(sd);
    return ok;
  }
#else
  (void)admin_only_read;
  (void)enforce_acls;
#endif
  return true;
}

bool extract_first_host_port(const std::string &endpoint, std::string *host,
                             std::string *port) {
  std::string token = trim(endpoint);
  size_t comma = token.find(',');
  if (comma != std::string::npos) {
    token = trim(token.substr(0, comma));
  }
  size_t hash = token.find('#');
  if (hash != std::string::npos) {
    token.erase(hash);
  }
  *port = "14833";
  if (token.compare(0, 8, "https://") == 0) {
    token.erase(0, 8);
    *port = "443";
  } else if (token.compare(0, 7, "http://") == 0) {
    token.erase(0, 7);
  } else if (token.find("://") != std::string::npos) {
    return false;
  }
  if (token.empty() || token.find_first_of(" \t\r\n/\\") != std::string::npos) {
    return false;
  }
  if (token.front() == '[') {
    size_t close = token.find(']');
    if (close == std::string::npos) {
      return false;
    }
    *host = token.substr(1, close - 1);
    if (close + 1 < token.size()) {
      if (token[close + 1] != ':') {
        return false;
      }
      *port = token.substr(close + 2);
    }
  } else {
    size_t colon = token.find(':');
    if (colon != std::string::npos && colon == token.rfind(':')) {
      *host = token.substr(0, colon);
      *port = token.substr(colon + 1);
    } else {
      *host = token;
    }
  }
  return !host->empty() && !port->empty();
}

bool validate_server_spec(const std::string &spec, std::string *out_error) {
  std::string trimmed = trim(spec);
  if (trimmed.empty()) {
    if (out_error != nullptr) {
      *out_error = "Server endpoint must not be empty";
    }
    return false;
  }
  size_t begin = 0;
  while (begin <= trimmed.size()) {
    size_t comma = trimmed.find(',', begin);
    std::string token = trim(trimmed.substr(begin, comma - begin));
    begin = comma == std::string::npos ? trimmed.size() + 1 : comma + 1;
    std::string host;
    std::string port;
    if (token.empty() || !extract_first_host_port(token, &host, &port)) {
      if (out_error != nullptr) {
        *out_error = "Invalid server endpoint: " + token;
      }
      return false;
    }
    if (!std::all_of(port.begin(), port.end(),
                     [](unsigned char c) { return std::isdigit(c) != 0; })) {
      if (out_error != nullptr) {
        *out_error = "Non-numeric port in endpoint: " + port;
      }
      return false;
    }
    long p = std::strtol(port.c_str(), nullptr, 10);
    if (p <= 0 || p > 65535) {
      if (out_error != nullptr) {
        *out_error = "Port out of range in endpoint: " + port;
      }
      return false;
    }
  }
  return true;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string &value) {
  if (value.empty()) {
    return {};
  }
  int len = MultiByteToWideChar(CP_UTF8, 0, value.data(),
                                static_cast<int>(value.size()), nullptr, 0);
  if (len <= 0) {
    return {};
  }
  std::wstring out(static_cast<size_t>(len), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
                      out.data(), len);
  return out;
}

std::string wide_to_utf8(const std::wstring &value) {
  if (value.empty()) {
    return {};
  }
  int len = WideCharToMultiByte(CP_UTF8, 0, value.data(),
                                static_cast<int>(value.size()), nullptr, 0,
                                nullptr, nullptr);
  if (len <= 0) {
    return {};
  }
  std::string out(static_cast<size_t>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()),
                      out.data(), len, nullptr, nullptr);
  return out;
}

bool in_windows_loader_callout() {
  using rtl_bool_fn = BOOLEAN(NTAPI *)();
  HMODULE ntdll = GetModuleHandleA("ntdll.dll");
  if (ntdll == nullptr) {
    return false;
  }
  auto in_callout = reinterpret_cast<rtl_bool_fn>(
      GetProcAddress(ntdll, "RtlIsThreadWithinLoaderCallout"));
  auto shutting_down = reinterpret_cast<rtl_bool_fn>(
      GetProcAddress(ntdll, "RtlDllShutdownInProgress"));
  return (in_callout != nullptr && in_callout() != 0) ||
         (shutting_down != nullptr && shutting_down() != 0);
}
#endif

} // namespace lupine::windriver

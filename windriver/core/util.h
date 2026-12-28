#ifndef LUPINE_WINDRIVER_UTIL_H
#define LUPINE_WINDRIVER_UTIL_H

#include <cstdint>
#include <filesystem>
#include <string>

namespace lupine::windriver {

uint64_t now_epoch_ms();
std::string trim(const std::string &value);
std::string to_lower_ascii(std::string value);
bool equals_ci(const std::string &a, const std::string &b);
bool contains_ci(const std::string &haystack, const std::string &needle);

bool read_file_text(const std::filesystem::path &path, std::string *out,
                    std::string *out_error = nullptr);
bool write_file_atomic(const std::filesystem::path &path,
                       const std::string &content,
                       std::string *out_error = nullptr);

// Security helpers: reject symlinks/reparse points and enforce admin-only ACLs.
bool is_reparse_or_symlink(const std::filesystem::path &path);
bool path_is_strictly_inside(const std::filesystem::path &candidate,
                             const std::filesystem::path &root);
bool ensure_secure_dir(const std::filesystem::path &dir, bool admin_only_read,
                       bool enforce_acls, std::string *out_error = nullptr);

bool extract_first_host_port(const std::string &endpoint, std::string *host,
                             std::string *port);
bool validate_server_spec(const std::string &spec,
                          std::string *out_error = nullptr);

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string &value);
std::string wide_to_utf8(const std::wstring &value);
bool in_windows_loader_callout();
#endif

} // namespace lupine::windriver

#endif

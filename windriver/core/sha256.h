#ifndef LUPINE_WINDRIVER_SHA256_H
#define LUPINE_WINDRIVER_SHA256_H

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace lupine::windriver {

std::string sha256_hex_bytes(const void *data, size_t length);
std::string sha256_hex_string(const std::string &data);
bool sha256_file_hex(const std::filesystem::path &path, std::string *out_hex,
                     uint64_t *out_size = nullptr,
                     std::string *out_error = nullptr);

} // namespace lupine::windriver

#endif

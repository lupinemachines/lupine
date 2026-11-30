// The client loader's bundle: fetched on a bootstrap connection to the server
// the client connects to (bootstrap.h), checked against its strong ETag and
// its manifest's file hashes, and kept in the cache the Python client keeps
// (python/lupine/_bundles.py): one directory per bundle under clients/, and a
// selector per server and platform naming the bundle last served, so an
// unchanged one costs a 304. The CUDA and NVML loaders share the bundle.

#include "client_loader.h"
#include "transport.h"

// puff.h, as zlib ships it, declares C without a C++ guard.
extern "C" {
#include "puff.h"
}

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

#if defined(__x86_64__)
constexpr char kPlatform[] = "linux/amd64";
#elif defined(__aarch64__)
constexpr char kPlatform[] = "linux/arm64";
#else
#error "the client loader is built for Linux amd64 and arm64"
#endif
constexpr char kBundlePath[] = "/.well-known/lupine/client/v1/";

std::string sha256_hex(const std::string &data) {
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int length = 0;
  if (EVP_Digest(data.data(), data.size(), digest, &length, EVP_sha256(),
                 nullptr) != 1) {
    return {};
  }
  static const char hex[] = "0123456789abcdef";
  std::string out;
  for (unsigned int i = 0; i < length; ++i) {
    out.push_back(hex[digest[i] >> 4]);
    out.push_back(hex[digest[i] & 15]);
  }
  return out;
}

bool read_file(const std::string &path, std::string *contents) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }
  contents->clear();
  char buffer[64 * 1024];
  ssize_t received;
  while ((received = ::read(fd, buffer, sizeof(buffer))) > 0) {
    contents->append(buffer, static_cast<size_t>(received));
  }
  ::close(fd);
  return received == 0;
}

bool write_file(const std::string &path, const std::string &contents,
                mode_t mode) {
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
  if (fd < 0) {
    return false;
  }
  size_t offset = 0;
  while (offset < contents.size()) {
    ssize_t written =
        ::write(fd, contents.data() + offset, contents.size() - offset);
    if (written <= 0) {
      ::close(fd);
      return false;
    }
    offset += static_cast<size_t>(written);
  }
  return ::fchmod(fd, mode) == 0 && ::close(fd) == 0;
}

bool make_directories(const std::string &path) {
  for (size_t slash = path.find('/', 1);; slash = path.find('/', slash + 1)) {
    std::string prefix = path.substr(0, slash);
    if (::mkdir(prefix.c_str(), 0700) != 0 && errno != EEXIST) {
      return false;
    }
    if (slash == std::string::npos) {
      return true;
    }
  }
}

void remove_directory(const std::string &path) {
  if (DIR *directory = ::opendir(path.c_str())) {
    while (dirent *entry = ::readdir(directory)) {
      if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
        ::unlink((path + "/" + entry->d_name).c_str());
      }
    }
    ::closedir(directory);
  }
  ::rmdir(path.c_str());
}

std::string cache_root() {
  if (const char *dir = getenv("LUPINE_CACHE_DIR"); dir != nullptr && *dir) {
    return dir;
  }
  if (const char *dir = getenv("XDG_CACHE_HOME"); dir != nullptr && *dir) {
    return std::string(dir) + "/lupine";
  }
  const char *home = getenv("HOME");
  return std::string(home != nullptr ? home : "") + "/.cache/lupine";
}

// A strong ETag's digest: "sha256:<64 lowercase hex>", quoted.
std::string etag_digest(const std::string &etag) {
  if (etag.size() != 73 || etag.front() != '"' || etag.back() != '"' ||
      etag.compare(1, 7, "sha256:") != 0) {
    return {};
  }
  std::string digest = etag.substr(8, 64);
  if (digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
    return {};
  }
  return digest;
}

std::string trim(std::string value) {
  value.erase(0, value.find_first_not_of(" \t\r\n"));
  value.erase(value.find_last_not_of(" \t\r\n") + 1);
  return value;
}

// A response's field, by its lowercase name.
std::string response_field(const lupine_bootstrap_headers &response,
                           const char *name) {
  for (const auto &field : response) {
    if (field.first == name) {
      return field.second;
    }
  }
  return {};
}

// The quoted string after "key": in json's [begin, end), or empty.
std::string json_string(const std::string &json, size_t begin, size_t end,
                        const char *key) {
  const std::string quoted = std::string("\"") + key + "\"";
  size_t at = json.find(quoted, begin);
  if (at == std::string::npos || at >= end) {
    return {};
  }
  at = json.find_first_not_of(" \t\r\n", at + quoted.size());
  if (at == std::string::npos || json[at] != ':') {
    return {};
  }
  at = json.find_first_not_of(" \t\r\n", at + 1);
  if (at == std::string::npos || json[at] != '"') {
    return {};
  }
  size_t close = json.find('"', at + 1);
  return close == std::string::npos || close > end
             ? std::string()
             : json.substr(at + 1, close - at - 1);
}

struct bundle_file {
  std::string path;
  std::string sha256;
};

// The manifest cmake/bundle_codegen.py writes: schema 1, this platform among
// its platforms, and each file's name and SHA-256. Names are plain: the
// bundle is one directory.
bool parse_manifest(const std::string &json, std::vector<bundle_file> *files) {
  const size_t schema = json.find("\"schema\"");
  const size_t platforms = json.find("\"platforms\"");
  const size_t list = json.find("\"files\"");
  if (schema == std::string::npos || platforms == std::string::npos ||
      list == std::string::npos) {
    return false;
  }
  if (json.find_first_not_of(" \t\r\n:", schema + 8) == std::string::npos ||
      json.compare(json.find_first_not_of(" \t\r\n:", schema + 8), 1, "1") !=
          0) {
    return false;
  }
  const size_t platforms_end = json.find(']', platforms);
  const std::string platform = std::string("\"") + kPlatform + "\"";
  if (platforms_end == std::string::npos ||
      json.find(platform, platforms) > platforms_end) {
    return false;
  }
  const size_t files_end = json.find(']', list);
  files->clear();
  for (size_t object = json.find('{', list);
       object != std::string::npos && object < files_end;
       object = json.find('{', object + 1)) {
    const size_t object_end = json.find('}', object);
    bundle_file file{json_string(json, object, object_end, "path"),
                     json_string(json, object, object_end, "sha256")};
    if (file.path.empty() || file.path.find('/') != std::string::npos ||
        file.path[0] == '.' || file.sha256.size() != 64) {
      return false;
    }
    files->push_back(std::move(file));
  }
  return !files->empty();
}

// Whether directory holds the bundle etag names, every file as its manifest
// hashes it.
bool valid_directory(const std::string &directory, const std::string &etag) {
  std::string stored, manifest, contents;
  std::vector<bundle_file> files;
  if (!read_file(directory + "/.etag", &stored) || trim(stored) != etag ||
      !read_file(directory + "/manifest.json", &manifest) ||
      !parse_manifest(manifest, &files)) {
    return false;
  }
  for (const bundle_file &file : files) {
    if (!read_file(directory + "/" + file.path, &contents) ||
        sha256_hex(contents) != file.sha256) {
      return false;
    }
  }
  return !files.empty();
}

// Whether a valid bundle's manifest lists file.
bool lists(const std::string &directory, const char *file) {
  std::string manifest;
  std::vector<bundle_file> files;
  return read_file(directory + "/manifest.json", &manifest) &&
         parse_manifest(manifest, &files) &&
         std::any_of(
             files.begin(), files.end(),
             [&](const bundle_file &listed) { return listed.path == file; });
}

uint32_t le32(const std::string &data, size_t at) {
  uint32_t value;
  memcpy(&value, data.data() + at, sizeof(value));
  return value;
}

uint16_t le16(const std::string &data, size_t at) {
  uint16_t value;
  memcpy(&value, data.data() + at, sizeof(value));
  return value;
}

// Writes a zip's entries, stored or deflated, into directory.
bool extract(const std::string &zip, const std::string &directory,
             std::string *error) {
  // The end of central directory record is within the last 64 KiB.
  size_t end = std::string::npos;
  for (size_t at = zip.size() >= 22 ? zip.size() - 22 : std::string::npos;
       at != std::string::npos && zip.size() - at <= 22 + 65535; --at) {
    if (zip.compare(at, 4, "PK\x05\x06") == 0) {
      end = at;
      break;
    }
    if (at == 0) {
      break;
    }
  }
  if (end == std::string::npos) {
    *error = "the client bundle is not a zip";
    return false;
  }
  const size_t entries = le16(zip, end + 10);
  size_t at = le32(zip, end + 16);
  for (size_t i = 0; i < entries; ++i) {
    if (at + 46 > zip.size() || zip.compare(at, 4, "PK\x01\x02") != 0) {
      *error = "the client bundle's directory is damaged";
      return false;
    }
    const uint16_t method = le16(zip, at + 10);
    const uint32_t packed = le32(zip, at + 20);
    const uint32_t size = le32(zip, at + 24);
    const uint16_t name_length = le16(zip, at + 28);
    const size_t local = le32(zip, at + 42);
    const std::string name = zip.substr(at + 46, name_length);
    at += 46 + name_length + le16(zip, at + 30) + le16(zip, at + 32);
    if (name.empty() || name.find('/') != std::string::npos || name[0] == '.' ||
        local + 30 > zip.size() || zip.compare(local, 4, "PK\x03\x04") != 0) {
      *error = "the client bundle has an entry it can't hold: " + name;
      return false;
    }
    const size_t data =
        local + 30 + le16(zip, local + 26) + le16(zip, local + 28);
    if (data + packed > zip.size()) {
      *error = "the client bundle is truncated";
      return false;
    }
    std::string contents;
    if (method == 0 && packed == size) {
      contents = zip.substr(data, packed);
    } else if (method == 8) {
      contents.resize(size);
      unsigned long out = size, in = packed;
      if (puff(reinterpret_cast<unsigned char *>(&contents[0]), &out,
               reinterpret_cast<const unsigned char *>(zip.data() + data),
               &in) != 0 ||
          out != size) {
        *error = "the client bundle's " + name + " does not inflate";
        return false;
      }
    } else {
      *error = "the client bundle's " + name + " uses an unknown compression";
      return false;
    }
    if (!write_file(directory + "/" + name, contents,
                    name == "manifest.json" ? 0644 : 0755)) {
      *error = "cannot write " + directory + "/" + name;
      return false;
    }
  }
  return true;
}

// Unpacks a served bundle into the cache, unless it's there already, and
// returns its directory.
bool install(const std::string &cache, const std::string &body,
             const std::string &etag, std::string *directory,
             std::string *error) {
  const std::string digest = etag_digest(etag);
  if (digest.empty()) {
    *error = "the server's client bundle has no strong ETag";
    return false;
  }
  if (sha256_hex(body) != digest) {
    *error = "the client bundle does not match its ETag";
    return false;
  }
  *directory = cache + "/clients/" + digest;
  if (valid_directory(*directory, etag)) {
    return true;
  }
  char staging[] = "/.tmp-XXXXXX";
  std::string temporary = cache + "/clients" + staging;
  if (!make_directories(cache + "/clients") ||
      ::mkdtemp(&temporary[0]) == nullptr) {
    *error = "cannot create a directory in " + cache;
    return false;
  }
  bool installed = extract(body, temporary, error) &&
                   write_file(temporary + "/.etag", etag + "\n", 0644) &&
                   valid_directory(temporary, etag);
  if (installed && ::rename(temporary.c_str(), directory->c_str()) != 0 &&
      !valid_directory(*directory, etag)) {
    // Not another process's install: a damaged one, which this replaces.
    remove_directory(*directory);
    installed = ::rename(temporary.c_str(), directory->c_str()) == 0;
  }
  remove_directory(temporary);
  if (!installed && error->empty()) {
    *error = "the client bundle's files do not match its manifest";
  }
  return installed;
}

void write_selector(const std::string &path, const std::string &etag) {
  std::string temporary = path + ".tmp";
  temporary += std::to_string(::getpid());
  if (make_directories(path.substr(0, path.rfind('/'))) &&
      write_file(temporary, etag + "\n", 0644)) {
    ::rename(temporary.c_str(), path.c_str());
  }
  ::unlink(temporary.c_str());
}

} // namespace

const char *lupine_loader_platform() { return kPlatform; }

bool lupine_loader_fetch_bundle(const char *file, std::string *directory,
                                std::string *etag,
                                lupine_client_connection_v1 *connection,
                                std::string *server, std::string *error) {
  std::string first;
  if (!lupine_client_transport_server(&first)) {
    *error = "no server: set LUPINE_SERVER, or a LUPINE_CONNECTION_LIBRARY "
             "that names one";
    return false;
  }
  const std::string cache = cache_root();
  const std::string selector =
      cache + "/selectors/" +
      sha256_hex(first + std::string(1, '\0') + kPlatform);
  std::string previous;
  read_file(selector, &previous);
  previous = trim(previous);
  lupine_bootstrap_headers headers = {
      {"accept", "application/vnd.lupine.client-bundle.v1+zip"}};
  if (!etag_digest(previous).empty() &&
      valid_directory(cache + "/clients/" + etag_digest(previous), previous)) {
    headers.emplace_back("if-none-match", previous);
  } else {
    previous.clear();
  }
  lupine_bootstrap_headers response;
  std::string body;
  const int status = lupine_client_transport_bootstrap(
      std::string(kBundlePath) + kPlatform, headers, &response, &body,
      connection, server);
  bool fetched = false;
  if (status == 304 && !previous.empty()) {
    *directory = cache + "/clients/" + etag_digest(previous);
    *etag = previous;
    fetched = true;
  } else if (status == 200) {
    *etag = response_field(response, "etag");
    fetched = install(cache, body, *etag, directory, error);
    if (fetched) {
      write_selector(selector, *etag);
    }
  } else {
    *error = status < 0 ? "no response from " + first
                        : first + " answered " + std::to_string(status);
  }
  if (fetched && !lists(*directory, file)) {
    *error = "the client bundle has no " + std::string(file);
    fetched = false;
  }
  if (!fetched && status >= 0) {
    lupine_client_transport_close_bootstrap(*connection);
    connection->fd = -1;
  }
  return fetched;
}

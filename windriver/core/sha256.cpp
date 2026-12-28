#include "windriver/core/sha256.h"
#include "windriver/core/util.h"

#include <array>
#include <cstring>
#include <fstream>

#ifdef _WIN32
// clang-format off
#include <windows.h>
#include <bcrypt.h>
// clang-format on
#endif

namespace lupine::windriver {

namespace {

std::string bytes_to_hex(const uint8_t digest[32]) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (int i = 0; i < 32; ++i) {
    out.push_back(kHex[(digest[i] >> 4) & 0x0fu]);
    out.push_back(kHex[digest[i] & 0x0fu]);
  }
  return out;
}

#ifndef _WIN32
constexpr uint32_t kRoundConstants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

struct PortableSha256 {
  uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t bits = 0;
  uint8_t buf[64] = {};
  size_t len = 0;

  static uint32_t rotr(uint32_t v, unsigned n) {
    return (v >> n) | (v << (32u - n));
  }

  void block(const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
             (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s[0], b0 = s[1], c = s[2], d = s[3], e = s[4], f = s[5],
             g = s[6], h = s[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t t1 = h + s1 + ((e & f) ^ ((~e) & g)) + kRoundConstants[i] + w[i];
      uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t t2 = s0 + ((a & b0) ^ (a & c) ^ (b0 & c));
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b0;
      b0 = a;
      a = t1 + t2;
    }
    s[0] += a;
    s[1] += b0;
    s[2] += c;
    s[3] += d;
    s[4] += e;
    s[5] += f;
    s[6] += g;
    s[7] += h;
  }

  void update(const void *data, size_t n) {
    const auto *p = static_cast<const uint8_t *>(data);
    bits += static_cast<uint64_t>(n) * 8u;
    while (n > 0) {
      size_t take = std::min(64u - len, n);
      std::memcpy(buf + len, p, take);
      len += take;
      p += take;
      n -= take;
      if (len == 64u) {
        block(buf);
        len = 0;
      }
    }
  }

  void finish(uint8_t out[32]) {
    uint64_t total = bits;
    uint8_t pad[64] = {0x80u};
    size_t pad_len = len < 56u ? (56u - len) : (120u - len);
    update(pad, std::min<size_t>(pad_len, 64u));
    if (pad_len > 64u) {
      uint8_t zeros[64] = {};
      update(zeros, pad_len - 64u);
    }
    for (int i = 7; i >= 0; --i) {
      buf[len++] = static_cast<uint8_t>((total >> (i * 8)) & 0xffu);
    }
    block(buf);
    for (int i = 0; i < 8; ++i) {
      out[i * 4] = static_cast<uint8_t>(s[i] >> 24);
      out[i * 4 + 1] = static_cast<uint8_t>(s[i] >> 16);
      out[i * 4 + 2] = static_cast<uint8_t>(s[i] >> 8);
      out[i * 4 + 3] = static_cast<uint8_t>(s[i]);
    }
  }
};
#endif

} // namespace

std::string sha256_hex_bytes(const void *data, size_t length) {
  uint8_t digest[32] = {};
#ifdef _WIN32
  BCRYPT_ALG_HANDLE alg = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) ==
      0) {
    if (BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) == 0) {
      if (length > 0 && data != nullptr) {
        BCryptHashData(hash,
                       const_cast<PUCHAR>(static_cast<const UCHAR *>(data)),
                       static_cast<ULONG>(length), 0);
      }
      BCryptFinishHash(hash, digest, sizeof(digest), 0);
      BCryptDestroyHash(hash);
    }
    BCryptCloseAlgorithmProvider(alg, 0);
  }
#else
  PortableSha256 h;
  if (length > 0 && data != nullptr) {
    h.update(data, length);
  }
  h.finish(digest);
#endif
  return bytes_to_hex(digest);
}

std::string sha256_hex_string(const std::string &data) {
  return sha256_hex_bytes(data.data(), data.size());
}

bool sha256_file_hex(const std::filesystem::path &path, std::string *out_hex,
                     uint64_t *out_size, std::string *out_error) {
  if (out_hex == nullptr) {
    return false;
  }
  if (is_reparse_or_symlink(path)) {
    if (out_error != nullptr) {
      *out_error = "Refusing to hash symlink/reparse point: " + path.string();
    }
    return false;
  }
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    if (out_error != nullptr) {
      *out_error = "Failed to open file for SHA-256: " + path.string();
    }
    return false;
  }
  uint8_t digest[32] = {};
  char buffer[65536];
  uint64_t total = 0;
#ifdef _WIN32
  BCRYPT_ALG_HANDLE alg = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) !=
          0 ||
      BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) != 0) {
    if (alg != nullptr) {
      BCryptCloseAlgorithmProvider(alg, 0);
    }
    if (out_error != nullptr) {
      *out_error = "BCrypt SHA-256 initialization failed";
    }
    return false;
  }
  while (input.good()) {
    input.read(buffer, sizeof(buffer));
    std::streamsize count = input.gcount();
    if (count > 0) {
      BCryptHashData(hash, reinterpret_cast<PUCHAR>(buffer),
                     static_cast<ULONG>(count), 0);
      total += static_cast<uint64_t>(count);
    }
  }
  bool ok =
      !input.bad() && BCryptFinishHash(hash, digest, sizeof(digest), 0) == 0;
  BCryptDestroyHash(hash);
  BCryptCloseAlgorithmProvider(alg, 0);
  if (!ok) {
    if (out_error != nullptr) {
      *out_error = "Failed to hash file: " + path.string();
    }
    return false;
  }
#else
  PortableSha256 h;
  while (input.good()) {
    input.read(buffer, sizeof(buffer));
    std::streamsize count = input.gcount();
    if (count > 0) {
      h.update(buffer, static_cast<size_t>(count));
      total += static_cast<uint64_t>(count);
    }
  }
  if (input.bad()) {
    if (out_error != nullptr) {
      *out_error = "I/O error reading file for SHA-256: " + path.string();
    }
    return false;
  }
  h.finish(digest);
#endif
  *out_hex = bytes_to_hex(digest);
  if (out_size != nullptr) {
    *out_size = total;
  }
  return true;
}

} // namespace lupine::windriver

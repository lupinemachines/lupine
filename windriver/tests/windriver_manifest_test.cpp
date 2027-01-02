#include "windriver/core/manifest.h"
#include "windriver/core/sha256.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

using namespace lupine::windriver;

namespace {

void write_bytes(const std::filesystem::path &path, const std::string &data) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

void test_sha256_nist_vectors() {
  CHECK(sha256_hex_string("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex_string("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha256_hex_string(
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void test_manifest_verification_and_security() {
  auto tmp = std::filesystem::temp_directory_path() / "lupine_manifest_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp, ec);

  const std::string cuda_payload = "LUPINE_CUDA_DLL_PAYLOAD_V1";
  const std::string nvml_payload = "LUPINE_NVML_DLL_PAYLOAD_V1";
  write_bytes(tmp / "nvcuda.dll", cuda_payload);
  write_bytes(tmp / "nvml.dll", nvml_payload);

  std::string cuda_hash, nvml_hash, err;
  uint64_t cuda_sz = 0, nvml_sz = 0;
  CHECK(sha256_file_hex(tmp / "nvcuda.dll", &cuda_hash, &cuda_sz, &err));
  CHECK(sha256_file_hex(tmp / "nvml.dll", &nvml_hash, &nvml_sz, &err));
  CHECK(cuda_hash == sha256_hex_string(cuda_payload));
  CHECK(cuda_sz == cuda_payload.size());

  PackageManifest m;
  m.package_version = "2.3.8";
  m.architecture = "x86_64";
  m.min_os_build = 17763;
  m.files.push_back(
      {"nvcuda.dll", "nvcuda.dll", "system32_cuda", cuda_hash, cuda_sz, true});
  m.files.push_back(
      {"nvml.dll", "nvml.dll", "system32_nvml", nvml_hash, nvml_sz, false});

  HostEnvironment host{"windows", "x86_64", 22621};

  // Valid manifest passes.
  CHECK(save_manifest_file(tmp / "manifest.json", m, &err));
  PackageManifest loaded;
  CHECK(load_manifest_file(tmp / "manifest.json", &loaded, &err));
  auto res = verify_package_manifest(loaded, tmp, host);
  CHECK(res.ok);
  CHECK(res.verified_files.size() == 2);

  // Missing optional file still passes.
  std::filesystem::remove(tmp / "nvml.dll", ec);
  res = verify_package_manifest(loaded, tmp, host);
  CHECK(res.ok);
  CHECK(res.verified_files.size() == 1);

  // Architecture mismatch fails.
  HostEnvironment arm_host{"windows", "arm64", 22621};
  CHECK(!verify_package_manifest(loaded, tmp, arm_host).ok);

  // OS build too old fails.
  HostEnvironment old_host{"windows", "x86_64", 15063};
  CHECK(!verify_package_manifest(loaded, tmp, old_host).ok);

  // Tampered file fails.
  write_bytes(tmp / "nvcuda.dll", "TAMPERED_PAYLOAD_EXACTLEN!");
  CHECK(!verify_package_manifest(loaded, tmp, host).ok);
  write_bytes(tmp / "nvcuda.dll", cuda_payload);

  // P0 #3 regression: path traversal in name or relative_path MUST fail!
  PackageManifest trav = loaded;
  trav.files[0].name = "../escaped.dll";
  CHECK(!verify_package_manifest(trav, tmp, host).ok);

  trav = loaded;
  trav.files[0].relative_path = "../nvcuda.dll";
  CHECK(!verify_package_manifest(trav, tmp, host).ok);

  trav = loaded;
  trav.files[0].name = "other.dll"; // Doesn't match fixed role filename.
  CHECK(!verify_package_manifest(trav, tmp, host).ok);

  trav = loaded;
  trav.files[0].target_role = "arbitrary_role";
  CHECK(!verify_package_manifest(trav, tmp, host).ok);

  // Duplicate target_role rejected.
  PackageManifest dup = loaded;
  dup.files.push_back(dup.files[0]);
  CHECK(!verify_package_manifest(dup, tmp, host).ok);

#ifndef _WIN32
  // Symlinked payload rejected.
  write_bytes(tmp / "real.bin", cuda_payload);
  std::filesystem::remove(tmp / "nvcuda.dll", ec);
  std::filesystem::create_symlink(tmp / "real.bin", tmp / "nvcuda.dll", ec);
  if (!ec) {
    CHECK(!verify_package_manifest(loaded, tmp, host).ok);
  }
#endif

  std::filesystem::remove_all(tmp, ec);
}

} // namespace

int main() {
  test_sha256_nist_vectors();
  test_manifest_verification_and_security();
  std::cout << "windriver_manifest_test PASSED\n";
  return 0;
}

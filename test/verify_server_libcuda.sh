#!/usr/bin/env bash
# Verify libcuda.so.1 resolution order in a lupine-server image (GPU-less safe).
set -euo pipefail

[[ $# -eq 1 ]] || { echo "usage: $0 <server-image>" >&2; exit 2; }

docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --entrypoint bash "$1" -lc '
set -euo pipefail

bin=/opt/lupine/bin/lupine_driver_server
lib=/opt/lupine/lib/liblupine-server.so
compat=/usr/local/cuda/compat
test -x "$bin" && test -e "$lib" && test -e "$compat/libcuda.so.1"

assert_libcuda() {
  local label="$1" target="$2" pattern="$3" out actual
  out="$(ldd "$target")"
  ! grep -q "not found" <<<"$out" || { echo "FAIL ($label): $out" >&2; exit 1; }
  actual="$(awk '\''$1 == "libcuda.so.1" { print $3; exit }'\'' <<<"$out")"
  [[ "$actual" =~ $pattern ]] || { echo "FAIL ($label): $target -> $actual (want $pattern)" >&2; exit 1; }
  echo "OK ($label): $target -> $actual"
}

install_fake_host() {
  mkdir -p "$1"
  cp -L "$compat/libcuda.so.1" "$1/libcuda.so.999.00.00"
  ln -sfn libcuda.so.999.00.00 "$1/libcuda.so.1"
}

# 1. LD_LIBRARY_PATH must not unconditionally put CUDA compat ahead of the host driver.
case ":${LD_LIBRARY_PATH:-}:" in
  *:/usr/local/cuda/compat:*|*:/usr/local/cuda-*/compat:*)
    echo "FAIL: LD_LIBRARY_PATH includes CUDA compat: ${LD_LIBRARY_PATH}" >&2; exit 1 ;;
esac

# 2. GPU-less / AMD-only fallback resolves via zzz-cuda-compat.conf.
assert_libcuda "no-host-bin" "$bin" "^$compat/libcuda\.so\.1$"
assert_libcuda "no-host-lib" "$lib" "^$compat/libcuda\.so\.1$"

case "$(dpkg --print-architecture)" in
  amd64) multiarch=x86_64-linux-gnu ;;
  arm64) multiarch=aarch64-linux-gnu ;;
  *) echo "Unsupported architecture: $(dpkg --print-architecture)" >&2; exit 1 ;;
esac
host_dir="/usr/lib/$multiarch"

# 3. NCT 1.18.1+ Arch-style /usr/lib mount with zz-nvcr-*.conf beats zzz-cuda-compat.conf.
install_fake_host /usr/lib
printf "%s\n" "/lib/$multiarch" "$host_dir" /lib /usr/lib > /etc/ld.so.conf.d/zz-nvcr-test.conf
ldconfig
assert_libcuda "nct-zz-nvcr-usr-lib" "$bin" "^(/usr)?/lib/libcuda\.so\.1$"
rm -f /usr/lib/libcuda.so.999.00.00 /usr/lib/libcuda.so.1 /etc/ld.so.conf.d/zz-nvcr-test.conf

# 4. Multiarch host mount (plain ldconfig, 00-nvcr, 00-compat, and legacy direct-arg ldconfig).
install_fake_host "$host_dir"
ldconfig
assert_libcuda "host-multiarch-bin" "$bin" "^(/usr)?/lib/$multiarch/libcuda\.so\.1$"
assert_libcuda "host-multiarch-lib" "$lib" "^(/usr)?/lib/$multiarch/libcuda\.so\.1$"

printf "%s\n" "$host_dir" > /etc/ld.so.conf.d/00-nvcr-test.conf
ldconfig
assert_libcuda "host-00-nvcr" "$bin" "^(/usr)?/lib/$multiarch/libcuda\.so\.1$"

printf "%s\n" "$compat" > /etc/ld.so.conf.d/00-compat-test.conf
ldconfig
assert_libcuda "older-host-00-compat" "$bin" "^$compat/libcuda\.so\.1$"
rm -f /etc/ld.so.conf.d/00-compat-test.conf /etc/ld.so.conf.d/00-nvcr-test.conf

ldconfig "$host_dir"
assert_libcuda "legacy-ldconfig-host" "$bin" "^(/usr)?/lib/$multiarch/libcuda\.so\.1$"

ldconfig "$compat" "$host_dir"
assert_libcuda "legacy-ldconfig-compat" "$bin" "^$compat/libcuda\.so\.1$"

# 5. Legacy /usr/local/nvidia/lib64 mount wins via LD_LIBRARY_PATH.
install_fake_host /usr/local/nvidia/lib64
assert_libcuda "legacy-nvidia-lib64" "$bin" "^/usr/local/nvidia/lib64/libcuda\.so\.1$"
'

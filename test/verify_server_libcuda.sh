#!/usr/bin/env bash
# Verify libcuda.so.1 dynamic-linker resolution order in a lupine-server image.
# Runs in a GPU-less container so it works on CPU CI runners and GPU hosts alike.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <server-image>" >&2
  exit 2
fi

image="$1"

docker run --rm \
  -e NVIDIA_VISIBLE_DEVICES=void \
  --entrypoint bash \
  "$image" -lc '
set -euo pipefail

resolve_libcuda() {
  local target="$1"
  local ldd_out
  ldd_out="$(ldd "$target")"
  if grep -q "not found" <<<"$ldd_out"; then
    echo "FAIL: unresolved shared library for $target:" >&2
    echo "$ldd_out" >&2
    exit 1
  fi
  awk '\''$1 == "libcuda.so.1" { print $3; exit }'\'' <<<"$ldd_out"
}

assert_libcuda() {
  local label="$1"
  local target="$2"
  local expected_pattern="$3"
  local actual
  actual="$(resolve_libcuda "$target")"
  if [[ ! "$actual" =~ $expected_pattern ]]; then
    echo "FAIL ($label): $target resolved libcuda.so.1 to '\''$actual'\'', expected pattern '\''$expected_pattern'\''" >&2
    exit 1
  fi
  echo "OK ($label): $target -> $actual"
}

test -x /opt/lupine/bin/lupine_driver_server
test -e /opt/lupine/lib/liblupine-server.so
test -e /usr/local/cuda/compat/libcuda.so.1

# 1. LD_LIBRARY_PATH must not unconditionally put CUDA compat ahead of the host driver.
case ":${LD_LIBRARY_PATH:-}:" in
  *:/usr/local/cuda/compat:*|*:/usr/local/cuda-*/compat:*)
    echo "FAIL: LD_LIBRARY_PATH must not include CUDA compat: ${LD_LIBRARY_PATH}" >&2
    exit 1
    ;;
esac
echo "OK (env): LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"

# 2. Without a host driver (AMD-only / GPU-less host), compat serves as the fallback.
assert_libcuda "no-host-fallback-bin" /opt/lupine/bin/lupine_driver_server "^/usr/local/cuda/compat/libcuda\.so\.1$"
assert_libcuda "no-host-fallback-lib" /opt/lupine/lib/liblupine-server.so "^/usr/local/cuda/compat/libcuda\.so\.1$"

# 3. Host driver injected into /usr/lib/<multiarch> wins after ldconfig (both
#    with Ubuntu multiarch conf alone and with NCT 00-nvcr-*.conf).
case "$(dpkg --print-architecture)" in
  amd64) multiarch="x86_64-linux-gnu" ;;
  arm64) multiarch="aarch64-linux-gnu" ;;
  *) echo "Unsupported architecture: $(dpkg --print-architecture)" >&2; exit 1 ;;
esac

host_dir="/usr/lib/${multiarch}"
cp -L /usr/local/cuda/compat/libcuda.so.1 "${host_dir}/libcuda.so.999.00.00"
ln -sfn libcuda.so.999.00.00 "${host_dir}/libcuda.so.1"
ldconfig
assert_libcuda "host-multiarch-ldconfig" /opt/lupine/bin/lupine_driver_server "^(/usr)?/lib/${multiarch}/libcuda\.so\.1$"
assert_libcuda "host-multiarch-ldconfig-lib" /opt/lupine/lib/liblupine-server.so "^(/usr)?/lib/${multiarch}/libcuda\.so\.1$"

printf "%s\n" "${host_dir}" > /etc/ld.so.conf.d/00-nvcr-test.conf
ldconfig
assert_libcuda "host-nct-nvcr" /opt/lupine/bin/lupine_driver_server "^(/usr)?/lib/${multiarch}/libcuda\.so\.1$"

# 4. When NCT enable-cuda-compat adds 00-compat-*.conf (older host driver),
#    compat takes precedence over the older host driver.
printf "%s\n" "/usr/local/cuda/compat" > /etc/ld.so.conf.d/00-compat-test.conf
ldconfig
assert_libcuda "older-host-nct-compat" /opt/lupine/bin/lupine_driver_server "^/usr/local/cuda/compat/libcuda\.so\.1$"

rm -f /etc/ld.so.conf.d/00-compat-test.conf /etc/ld.so.conf.d/00-nvcr-test.conf
ldconfig

# 5. Legacy NVIDIA runtimes mounting /usr/local/nvidia/lib64 take precedence via LD_LIBRARY_PATH.
mkdir -p /usr/local/nvidia/lib64
cp -L /usr/local/cuda/compat/libcuda.so.1 /usr/local/nvidia/lib64/libcuda.so.999.00.00
ln -sfn libcuda.so.999.00.00 /usr/local/nvidia/lib64/libcuda.so.1
assert_libcuda "legacy-nvidia-lib64" /opt/lupine/bin/lupine_driver_server "^/usr/local/nvidia/lib64/libcuda\.so\.1$"
'

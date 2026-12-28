#!/usr/bin/env python3
"""Verify that Lupine client shared libraries meet manylinux_2_28 portability."""

import os
import re
import subprocess
import sys

ALLOWED_SYSTEM_NEEDED = {
    "libc.so.6",
    "libdl.so.2",
    "libm.so.6",
    "libpthread.so.0",
    "librt.so.1",
    "ld-linux-x86-64.so.2",
    "ld-linux-aarch64.so.1",
}
REQUIRED_SHIMS = {"libcuda.so.1", "libnvidia-ml.so.1"}
FORBIDDEN_VERSION_PREFIXES = ("GLIBCXX_", "CXXABI_", "GCC_", "OPENSSL_")
MAX_GLIBC_VERSION = (2, 28)
MAX_LIBCUDA_BSS_BYTES = 1 * 1024 * 1024


def check_library(path: str, sibling_names: set[str]) -> list[str]:
    errors: list[str] = []
    name = os.path.basename(path)

    dyn = subprocess.check_output(["readelf", "-dW", path], text=True)
    for dep in re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dyn):
        if dep not in ALLOWED_SYSTEM_NEEDED and dep not in sibling_names:
            errors.append(f"{name}: forbidden DT_NEEDED '{dep}'")

    ver = subprocess.check_output(["readelf", "-VW", path], text=True)
    for symver in re.findall(r"Name:\s+(\S+)", ver):
        if symver.startswith("GLIBC_"):
            ver_str = symver[len("GLIBC_"):]
            if ver_str == "PRIVATE" or tuple(int(p) for p in ver_str.split(".")) > MAX_GLIBC_VERSION:
                errors.append(f"{name}: requires {symver} (> GLIBC_{MAX_GLIBC_VERSION[0]}.{MAX_GLIBC_VERSION[1]})")
        elif symver.startswith(FORBIDDEN_VERSION_PREFIXES):
            errors.append(f"{name}: forbidden symbol version requirement '{symver}'")

    if name.startswith("libcuda.so"):
        sec = subprocess.check_output(["readelf", "-SW", path], text=True)
        m = re.search(r"\.bss\s+NOBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", sec)
        if not m or int(m.group(1), 16) > MAX_LIBCUDA_BSS_BYTES:
            errors.append(f"{name}: invalid or oversized .bss (limit {MAX_LIBCUDA_BSS_BYTES}B)")

    return errors


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write(f"usage: {sys.argv[0]} <lib-dir>\n")
        return 2

    lib_dir = sys.argv[1]
    lib_dir_real = os.path.realpath(lib_dir)
    entries = sorted(e for e in os.listdir(lib_dir) if ".so" in e)
    sibling_names = set(entries)

    seen_realpaths: set[str] = set()
    checked: list[str] = []
    errors: list[str] = []

    missing = sorted(REQUIRED_SHIMS - sibling_names)
    if missing:
        errors.append(f"missing required shims: {', '.join(missing)}")

    for entry in entries:
        real_path = os.path.realpath(os.path.join(lib_dir, entry))
        if not os.path.isfile(real_path):
            errors.append(f"{entry}: dangling symlink or non-file target")
            continue
        if os.path.commonpath([lib_dir_real, real_path]) != lib_dir_real:
            errors.append(f"{entry}: resolves outside {lib_dir} ({real_path})")
            continue
        if real_path in seen_realpaths:
            continue
        seen_realpaths.add(real_path)
        checked.append(os.path.basename(real_path))
        errors.extend(check_library(real_path, sibling_names))

    if errors:
        sys.stderr.write("manylinux_2_28 verification failed:\n" + "".join(f"  - {e}\n" for e in errors))
        return 1

    print(f"manylinux_2_28 verification passed for: {', '.join(checked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

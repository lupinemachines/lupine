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

FORBIDDEN_VERSION_PREFIXES = ("GLIBCXX_", "CXXABI_", "GCC_", "OPENSSL_")
MAX_GLIBC_VERSION = (2, 28)
MAX_LIBCUDA_BSS_BYTES = 1 * 1024 * 1024


def parse_version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def check_library(path: str, sibling_names: set[str]) -> list[str]:
    errors: list[str] = []
    name = os.path.basename(path)

    dyn = subprocess.check_output(["readelf", "-dW", path], text=True)
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dyn)
    for dep in needed:
        if dep not in ALLOWED_SYSTEM_NEEDED and dep not in sibling_names:
            errors.append(f"{name}: forbidden DT_NEEDED '{dep}'")

    ver = subprocess.check_output(["readelf", "-VW", path], text=True)
    for m in re.finditer(r"Name:\s+(\S+)", ver):
        symver = m.group(1)
        if symver.startswith("GLIBC_"):
            ver_str = symver[len("GLIBC_"):]
            if ver_str == "PRIVATE":
                errors.append(f"{name}: references GLIBC_PRIVATE")
            elif parse_version_tuple(ver_str) > MAX_GLIBC_VERSION:
                errors.append(
                    f"{name}: requires {symver} (> GLIBC_{MAX_GLIBC_VERSION[0]}.{MAX_GLIBC_VERSION[1]})"
                )
        elif symver.startswith(FORBIDDEN_VERSION_PREFIXES):
            errors.append(f"{name}: forbidden symbol version requirement '{symver}'")

    if name.startswith("libcuda.so"):
        sec = subprocess.check_output(["readelf", "-SW", path], text=True)
        m = re.search(
            r"\.bss\s+NOBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", sec
        )
        if not m:
            errors.append(f"{name}: missing .bss section")
        else:
            bss_bytes = int(m.group(1), 16)
            if bss_bytes > MAX_LIBCUDA_BSS_BYTES:
                errors.append(
                    f"{name}: .bss is {bss_bytes} bytes (limit {MAX_LIBCUDA_BSS_BYTES})"
                )

    return errors


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write(f"usage: {sys.argv[0]} <lib-dir>\n")
        return 2

    lib_dir = sys.argv[1]
    entries = sorted(os.listdir(lib_dir))
    sibling_names = {entry for entry in entries if ".so" in entry}

    seen_realpaths: set[str] = set()
    checked: list[str] = []
    errors: list[str] = []

    for entry in entries:
        if ".so" not in entry:
            continue
        full_path = os.path.join(lib_dir, entry)
        real_path = os.path.realpath(full_path)
        if real_path in seen_realpaths or not os.path.isfile(real_path):
            continue
        seen_realpaths.add(real_path)
        checked.append(os.path.basename(real_path))
        errors.extend(check_library(real_path, sibling_names))

    if not checked:
        sys.stderr.write(f"no shared libraries found in {lib_dir}\n")
        return 1

    if errors:
        sys.stderr.write("manylinux_2_28 verification failed:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print(f"manylinux_2_28 verification passed for: {', '.join(checked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

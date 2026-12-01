#!/usr/bin/env python3
"""Verify that the tandem Python distributions form one release unit."""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent


def _project(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)["project"]


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# Required driver providers stay stable; the ARM64 macOS wheel also packages
# its application runtime.
REQUIRED = {
    "linux": ("libcuda.so.1", "libnvidia-ml.so.1"),
    "darwin": ("libcuda.dylib", "libnvidia-ml.dylib"),
    "win32": ("nvcuda.dll", "nvml.dll"),
}
CONDITIONAL = {"libnccl", "libnvshmem_host"}
RUNTIMES = {"darwin": ("libcudart.dylib", "liblupine_aten.dylib")}
# The platform wheels published to PyPI, each with its client's platform.
PLATFORM_WHEELS = {
    "manylinux_2_28_x86_64": "linux",
    "manylinux_2_28_aarch64": "linux",
    "macosx_26_0_universal2": "darwin",
    "win_amd64": "win32",
    "win_arm64": "win32",
}
MACOS_RUNTIME_WHEEL = "macosx_26_0_arm64"


def verify_loader(source: bytes) -> None:
    """Check the required providers and supported optional runtime set."""

    found: dict[str, object] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    "_REQUIRED",
                    "_CONDITIONAL",
                    "_RUNTIMES",
                ):
                    found[target.id] = ast.literal_eval(node.value)
    if found.get("_REQUIRED") != REQUIRED:
        raise ValueError(
            f"loader must require the driver and NVML, found {found.get('_REQUIRED')}"
        )
    if set(found.get("_CONDITIONAL", {})) != CONDITIONAL:
        raise ValueError(
            f"loader may condition only NCCL and nvSHMEM, found {found.get('_CONDITIONAL')}"
        )
    if found.get("_RUNTIMES") != RUNTIMES:
        raise ValueError(f"unexpected optional runtime set: {found.get('_RUNTIMES')}")


def verify_metadata(tag: str | None = None) -> str:
    version = _project(ROOT / "pyproject.toml")["version"]

    if tag is not None and tag != f"v{version}":
        raise ValueError(f"release tag {tag!r} does not match version {version}")

    verify_loader((ROOT / "lupine" / "_native.py").read_bytes())
    return version


def _wheel(path: Path, version: str) -> tuple[str, set[str]]:
    """A lupine wheel's platform tag and the native files it packages."""

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        metadata_paths = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError(f"{path} has {len(metadata_paths)} METADATA files")
        metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
        if _normalized(metadata["Name"]) != "lupine" or metadata["Version"] != version:
            raise ValueError(f"{path.name} is not lupine {version}")
        verify_loader(archive.read("lupine/_native.py"))
        native = {name for name in names if name.startswith("lupine/_libs/")}
        for name in native:
            if archive.getinfo(name).file_size == 0:
                raise ValueError(f"{path.name} packages an empty {name}")
    return path.name.removesuffix(".whl").rsplit("-", 1)[1], native


def _client(native: set[str], platform: str, extra: tuple[str, ...] = ()) -> None:
    """Native files form the platform's client: its required shims, NCCL and
    nvSHMEM on Linux, and extra."""

    files = {name.removeprefix("lupine/_libs/") for name in native}
    required = set(REQUIRED[platform]) | set(extra)
    if not required <= files:
        raise ValueError(f"{platform} wheel is missing {sorted(required - files)}")
    stray = {
        name for name in files - required if name.split(".", 1)[0] not in CONDITIONAL
    }
    if stray or (platform != "linux" and files != required):
        raise ValueError(f"{platform} wheel packages unexpected files: {sorted(files - required)}")


def verify_wheels(directory: Path, version: str) -> None:
    found: dict[str, set[str]] = {}
    for path in directory.rglob("*.whl"):
        tag, native = _wheel(path, version)
        if tag in found:
            raise ValueError(f"multiple {tag} wheels")
        found[tag] = native
    if set(found) != set(PLATFORM_WHEELS):
        raise ValueError(
            f"expected the {sorted(PLATFORM_WHEELS)} wheels, found {sorted(found)}"
        )
    for tag, native in found.items():
        _client(native, PLATFORM_WHEELS[tag])


def verify_macos_wheel(directory: Path, version: str) -> None:
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("expected one ARM64 macOS runtime wheel")
    tag, native = _wheel(wheels[0], version)
    if tag != MACOS_RUNTIME_WHEEL:
        raise ValueError(f"the ARM64 macOS runtime wheel is tagged {tag}")
    _client(native, "darwin", RUNTIMES["darwin"])
    with zipfile.ZipFile(wheels[0]) as archive:
        for name in sorted(native):
            with archive.open(name) as source:
                digest = hashlib.sha256()
                size = 0
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    size += len(block)
                print(f"Verified {name}: {size} bytes, sha256:{digest.hexdigest()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="GitHub release tag to validate")
    parser.add_argument("--dist", type=Path, help="directory containing built wheels")
    parser.add_argument("--macos-dist", type=Path, help="directory containing the ARM64 macOS runtime wheel")
    args = parser.parse_args(argv)

    try:
        version = verify_metadata(args.tag)
        if args.dist is not None:
            verify_wheels(args.dist, version)
        if args.macos_dist is not None:
            verify_macos_wheel(args.macos_dist, version)
    except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"release validation failed: {exc}", file=sys.stderr)
        return 1

    print(f"release metadata is consistent for v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

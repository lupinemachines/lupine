"""Check that a platform wheel packages its client, and only its client."""

import os
import subprocess
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]


def _build(output, **env):
    subprocess.run(
        ["uv", "build", "--wheel", str(SOURCE), "--out-dir", str(output)],
        env={
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("LUPINE_CLIENT_DIR", "LUPINE_WHEEL_TAG", "LUPINE_MACOS"))
        }
        | env,
        check=True,
    )
    wheel, = output.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        native = {
            name.removeprefix("lupine/_libs/"): archive.read(name)
            for name in archive.namelist()
            if name.startswith("lupine/_libs/")
        }
    return wheel.name, native


def _directory(path, *names):
    path.mkdir()
    for name in names:
        (path / name).write_bytes(f"{path.name}/{name}".encode())
    return path


def test_linux_wheel_packages_the_client(tmp_path):
    client = _directory(
        tmp_path / "client",
        "libcuda.so.1", "libnvidia-ml.so.1", "libnccl.so.2", "notes.txt",
    )
    name, native = _build(
        tmp_path / "dist",
        LUPINE_CLIENT_DIR=str(client),
        LUPINE_WHEEL_TAG="py3-none-manylinux_2_28_x86_64",
    )
    assert name.endswith("-py3-none-manylinux_2_28_x86_64.whl")
    assert native == {
        name: (client / name).read_bytes()
        for name in ("libcuda.so.1", "libnvidia-ml.so.1", "libnccl.so.2")
    }


def test_macos_runtime_wheel_packages_the_client_and_runtime(tmp_path):
    client = _directory(tmp_path / "client", "libcuda.dylib", "libnvidia-ml.dylib")
    # The runtime contributes its application dylibs only, never a driver.
    runtime = _directory(
        tmp_path / "runtime", "libcudart.dylib", "liblupine_aten.dylib", "libcuda.dylib",
    )
    name, native = _build(
        tmp_path / "dist",
        LUPINE_CLIENT_DIR=str(client),
        LUPINE_MACOS_RUNTIME_DIR=str(runtime),
        LUPINE_WHEEL_TAG="py3-none-macosx_26_0_arm64",
    )
    assert name.endswith("-py3-none-macosx_26_0_arm64.whl")
    assert native == {
        "libcuda.dylib": (client / "libcuda.dylib").read_bytes(),
        "libnvidia-ml.dylib": (client / "libnvidia-ml.dylib").read_bytes(),
        "libcudart.dylib": (runtime / "libcudart.dylib").read_bytes(),
        "liblupine_aten.dylib": (runtime / "liblupine_aten.dylib").read_bytes(),
    }


def test_wheel_without_a_client_is_pure(tmp_path):
    name, native = _build(tmp_path / "dist")
    assert name.endswith("-py3-none-any.whl")
    assert native == {}

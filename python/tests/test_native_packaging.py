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
            if not key.startswith(("LUPINE_CLIENT_DIR", "LUPINE_WHEEL_TAG"))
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


def test_macos_runtime_wheels_package_a_dylib_and_licenses(tmp_path):
    runtime = _directory(tmp_path / "runtime", "libcudart.dylib", "liblupine_aten.dylib")
    for package in ("nvidia-cublas", "torch", "libc6-arm64-cross"):
        (runtime / "licenses" / package).mkdir(parents=True)
        (runtime / "licenses" / package / "LICENSE").write_text(package)
    dist = tmp_path / "dist"
    members = {}
    for name, library in (("cuda", "libcudart.dylib"), ("torch", "liblupine_aten.dylib")):
        subprocess.run(
            ["uv", "build", "--wheel", str(SOURCE / "macos-runtime" / name), "--out-dir", str(dist)],
            env=os.environ | {"LUPINE_MACOS_RUNTIME_DIR": str(runtime)},
            check=True,
        )
        wheel, = dist.glob(f"lupine_macos_{name}-*-py3-none-macosx_26_0_arm64.whl")
        with zipfile.ZipFile(wheel) as archive:
            members[name] = {n for n in archive.namelist() if ".dist-info/" not in n}
            assert archive.read(f"lupine_macos_runtime/{library}") == (runtime / library).read_bytes()
        assert members[name] == {f"lupine_macos_runtime/{library}"} | {
            f"lupine_macos_runtime/licenses/lupine-macos-{name}/{package}/LICENSE"
            for package in ("nvidia-cublas", "torch", "libc6-arm64-cross")
        }
    # Both install into one directory, so they may share no file.
    assert not members["cuda"] & members["torch"]
    subprocess.run(
        ["uv", "run", "--no-project", "--python", ">=3.11", str(SOURCE / "verify_release.py"),
         "--macos-runtime", str(dist)],
        check=True,
    )


def test_wheel_without_a_client_is_pure(tmp_path):
    name, native = _build(tmp_path / "dist")
    assert name.endswith("-py3-none-any.whl")
    assert native == {}

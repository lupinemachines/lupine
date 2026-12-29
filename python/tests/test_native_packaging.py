"""Check that a platform wheel packages its client, and only its client."""

import os
import subprocess
import zipfile
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1]


def _build(output, project=SOURCE, **env):
    subprocess.run(
        ["uv", "build", "--wheel", str(project), "--out-dir", str(output)],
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


@pytest.mark.parametrize(
    "project, library", [("cuda", "libcudart.dylib"), ("torch", "liblupine_aten.dylib")]
)
def test_macos_runtime_wheel_packages_its_dylib_and_licenses(tmp_path, project, library):
    runtime = _directory(tmp_path / "runtime", library)
    (runtime / "licenses" / "torch").mkdir(parents=True)
    (runtime / "licenses" / "torch" / "LICENSE").write_bytes(b"terms")
    name, native = _build(
        tmp_path / "dist",
        SOURCE / "macos-runtime" / project,
        LUPINE_CLIENT_DIR=str(runtime),
        LUPINE_WHEEL_TAG="py3-none-macosx_26_0_arm64",
    )
    url = f"/macos-runtime-{name.split('-')[1]}/{name}"
    named = "torch/pyproject.toml" if project == "cuda" else "../lupine/_backend/native/runtime.py"
    assert url in (SOURCE / "macos-runtime" / named).read_text().replace('"\n    "', "")
    # Both wheels install into one directory, so they may share no file.
    assert native == {
        library: (runtime / library).read_bytes(),
        f"licenses/lupine-macos-{project}/torch/LICENSE": b"terms",
    }


def test_wheel_without_a_client_is_pure(tmp_path):
    name, native = _build(tmp_path / "dist")
    assert name.endswith("-py3-none-any.whl")
    assert native == {}

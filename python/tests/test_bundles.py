import base64
import hashlib
import io
import json
import threading
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lupine import _bundles

# Only the driver and NVML sonames are stable across toolkits, so those are
# all a client demands; a Linux bundle carries the NCCL and nvSHMEM shims too.
REQUIRED = ("libcuda.so.1", "libnvidia-ml.so.1")
NAMES = (
    "libcuda.so.1",
    "libnccl.so.2",
    "libnvidia-ml.so.1",
    "libnvshmem_host.so.3",
)


def bundle_bytes(*, platforms=("linux/amd64",), extra=None, names=NAMES):
    files = []
    contents = {}
    for name in names:
        contents[name] = name.encode()
        files.append(
            {
                "path": name,
                "sha256": hashlib.sha256(contents[name]).hexdigest(),
                "mode": "0755",
            }
        )
    manifest = json.dumps(
        {"schema": 1, "platforms": list(platforms), "files": files}
    ).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("manifest.json", manifest)
        for name, value in contents.items():
            archive.writestr(name, value)
        if extra is not None:
            archive.writestr(extra, b"unsafe")
    return output.getvalue()


@contextmanager
def bundle_server(body):
    state = {"requests": []}
    digest = hashlib.sha256(body).digest()
    etag = f'"sha256:{digest.hex()}"'

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(
                {name.lower(): value for name, value in self.headers.items()}
            )
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("ETag", etag)
            self.send_header(
                "Content-Digest", f"sha-256=:{base64.b64encode(digest).decode()}:"
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"127.0.0.1:{server.server_port}", etag, state
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@contextmanager
def redirect_server(target):
    state = {"requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(
                {name.lower(): value for name, value in self.headers.items()}
            )
            safe_path = self.path.replace("\r", "").replace("\n", "")
            self.send_response(307)
            self.send_header("Location", target + safe_path)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_resolve_downloads_verifies_and_revalidates(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("LUPINE_WORKLOAD_ID", "job-test")
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    with bundle_server(bundle_bytes()) as (server, etag, state):
        directory, selected, platform_name, names = _bundles.resolve(
            (server,), REQUIRED
        )
        assert names == NAMES
        assert selected == etag
        assert platform_name == "linux/amd64"
        assert {path.name for path in directory.iterdir()} == {
            *NAMES,
            "manifest.json",
            ".etag",
        }
        assert state["requests"][0]["x-lupine-workload-id"] == "job-test"

        again, again_etag, _, _ = _bundles.resolve((server,), REQUIRED)
        assert again == directory
        assert again_etag == etag
        assert state["requests"][1]["if-none-match"] == etag


def test_resolve_repairs_a_corrupt_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    with bundle_server(bundle_bytes()) as (server, _, state):
        directory, _, _, _ = _bundles.resolve((server,), REQUIRED)
        (directory / NAMES[0]).write_bytes(b"corrupt")
        repaired, _, _, _ = _bundles.resolve((server,), REQUIRED)
        assert repaired == directory
        assert (repaired / NAMES[0]).read_bytes() == NAMES[0].encode()
        assert "if-none-match" not in state["requests"][1]


def test_resolve_follows_redirect_and_keeps_the_workload_id(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("LUPINE_WORKLOAD_ID", "job-redirect")
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    with (
        bundle_server(bundle_bytes()) as (gateway, etag, gateway_state),
        redirect_server(f"http://{gateway}") as (coordinator, coordinator_state),
    ):
        _, selected, _, _ = _bundles.resolve((coordinator,), REQUIRED)

    assert selected == etag
    assert coordinator_state["requests"][0]["x-lupine-workload-id"] == "job-redirect"
    assert gateway_state["requests"][0]["x-lupine-workload-id"] == "job-redirect"


def test_resolve_rejects_mixed_server_bundles(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    with (
        bundle_server(bundle_bytes()) as (first, _, _),
        bundle_server(bundle_bytes(platforms=("linux/amd64", "linux/arm64"))) as (
            second,
            _,
            _,
        ),
        pytest.raises(ValueError, match="different client bundles"),
    ):
        _bundles.resolve((first, second), REQUIRED)


def test_resolve_rejects_unsafe_archive_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    with (
        bundle_server(bundle_bytes(extra="../escape")) as (server, _, _),
        pytest.raises(ValueError, match="unsafe client bundle path"),
    ):
        _bundles.resolve((server,), REQUIRED)


def test_resolve_rejects_a_bundle_missing_a_required_shim(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    without_nvml = tuple(name for name in NAMES if name != "libnvidia-ml.so.1")
    with (
        bundle_server(bundle_bytes(names=without_nvml)) as (server, _, _),
        pytest.raises(ValueError, match="missing required shims"),
    ):
        _bundles.resolve((server,), REQUIRED)


def test_resolve_rejects_a_file_the_manifest_does_not_declare(monkeypatch, tmp_path):
    monkeypatch.setenv("LUPINE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_bundles, "platform_name", lambda: "linux/amd64")
    with (
        bundle_server(bundle_bytes(extra="libsmuggled.so.1")) as (server, _, _),
        pytest.raises(ValueError, match="unexpected file set"),
    ):
        _bundles.resolve((server,), REQUIRED)


def _windows(monkeypatch, *, build, machine, wow64=None):
    monkeypatch.setattr(_bundles.sys, "platform", "win32")
    monkeypatch.setattr(_bundles.sysconfig, "get_platform", lambda: build)
    # platform.machine() reports the machine, not the process, under WOW64.
    monkeypatch.setattr(_bundles.platform, "machine", lambda: machine)
    if wow64 is None:
        monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising=False)
    else:
        monkeypatch.setenv("PROCESSOR_ARCHITEW6432", wow64)


def test_windows_arm64_selects_the_x64_client_for_an_x64_python(monkeypatch):
    _windows(monkeypatch, build="win-amd64", machine="ARM64", wow64="ARM64")
    assert _bundles.platform_name() == "windows/amd64"
    assert _bundles.host_machine() == "arm64"
    assert not _bundles.native_arm64_windows()


def test_windows_arm64_native_python_selects_the_arm64_client(monkeypatch):
    _windows(monkeypatch, build="win-arm64", machine="ARM64")
    assert _bundles.platform_name() == "windows/arm64"
    assert _bundles.native_arm64_windows()


def test_windows_x64_host_is_unchanged(monkeypatch):
    _windows(monkeypatch, build="win-amd64", machine="AMD64")
    assert _bundles.platform_name() == "windows/amd64"
    assert not _bundles.native_arm64_windows()
    _windows(monkeypatch, build="win32", machine="AMD64", wow64="AMD64")
    assert _bundles.platform_name() is None


def test_unix_platform_keys_follow_the_machine(monkeypatch):
    monkeypatch.setattr(_bundles.sys, "platform", "linux")
    monkeypatch.setattr(_bundles.platform, "machine", lambda: "aarch64")
    assert _bundles.platform_name() == "linux/arm64"
    assert not _bundles.native_arm64_windows()
    monkeypatch.setattr(_bundles.sys, "platform", "darwin")
    monkeypatch.setattr(_bundles.platform, "machine", lambda: "x86_64")
    assert _bundles.platform_name() == "macos/amd64"

#!/usr/bin/env python3
"""The client loaders against a stand-in server (client_loader_test_server.cpp)
that serves this build's clients as its bundle through the server's own
dispatch. A loader fetches the bundle on a bootstrap connection, verifies and
caches it, loads its client, and hands the client that connection, which the
client starts its RPC session on. A later process revalidates its cache with a
304, and without a server a call fails as it would without a driver.

Usage: client_loader_test.py SERVER CUDA_LOADER CUDA_CLIENT NVML_LOADER NVML_CLIENT
"""

import hashlib
import io
import json
import os
import platform
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

server_binary, cuda_loader, cuda_client, nvml_loader, nvml_client = sys.argv[1:6]
PLATFORM = {"x86_64": "linux/amd64", "aarch64": "linux/arm64"}[platform.machine()]
WORKLOAD = "client-loader-test"
failures = 0


def check(condition, message):
    global failures
    print(("ok    " if condition else "FAIL  ") + message)
    failures += 0 if condition else 1


def bundle():
    """A bundle as cmake/bundle_codegen.py writes one, of this build's clients."""
    files = {}
    for name, path in (("libcuda.so.1", cuda_client), ("libnvidia-ml.so.1", nvml_client)):
        with open(path, "rb") as f:
            files[name] = f.read()
    manifest = {
        "files": [
            {"mode": "0755", "path": name, "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in sorted(files.items())
        ],
        "platforms": [PLATFORM],
        "schema": 1,
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    data = out.getvalue()
    return data, f'"sha256:{hashlib.sha256(data).hexdigest()}"'


BUNDLE, ETAG = bundle()

# Each run is a fresh process: what a program's first calls do.
CUDA_PROBE = r"""
import ctypes, json, sys
loader = ctypes.CDLL(sys.argv[1])
def mapped(address):
    with open("/proc/self/maps") as maps:
        for line in maps:
            span, *rest = line.split()
            low, high = (int(x, 16) for x in span.split("-"))
            if low <= address < high:
                return rest[-1] if len(rest) == 5 else ""
    return ""
loader.dlsym.restype = ctypes.c_void_p
stub = loader.dlsym(None, b"cuInit")
pfn = ctypes.c_void_p()
status = ctypes.c_int()
result = loader.cuGetProcAddress_v2(b"cuInit", ctypes.byref(pfn), 12000,
                                    ctypes.c_uint64(0), ctypes.byref(status))
loaded = loader.dlsym(None, b"cuInit")
init = loader.cuInit(0) if result == 0 else result
print(json.dumps({"result": result, "resolved": mapped(pfn.value or 0),
                  "stub": mapped(stub or 0), "loaded": mapped(loaded or 0),
                  "init": init}))
"""

NVML_PROBE = r"""
import ctypes, json, sys
loader = ctypes.CDLL(sys.argv[1])
loader.nvmlErrorString.restype = ctypes.c_char_p
init = loader.nvmlInit_v2()
print(json.dumps({"init": init, "error": loader.nvmlErrorString(init).decode()}))
"""


def probe(code, library, cache, server):
    env = dict(os.environ, LUPINE_CACHE_DIR=cache, LUPINE_WORKLOAD_ID=WORKLOAD)
    env.pop("LUPINE_CONNECTION_LIBRARY", None)
    env["LUPINE_SERVER"] = server
    run = subprocess.run([sys.executable, "-c", code, library], env=env,
                         capture_output=True, text=True, timeout=120)
    lines = run.stdout.strip().splitlines()
    return (json.loads(lines[-1]) if lines else {}), run.stderr


with tempfile.TemporaryDirectory() as work:
    bundle_path = os.path.join(work, "bundle.zip")
    with open(bundle_path, "wb") as f:
        f.write(BUNDLE)
    server = subprocess.Popen([server_binary, bundle_path, ETAG, PLATFORM],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    address = f"127.0.0.1:{int(server.stdout.readline())}"
    reports = queue.Queue()
    answers = queue.Queue()
    threading.Thread(target=lambda: [reports.put(json.loads(line)) for line in server.stdout],
                     daemon=True).start()
    threading.Thread(target=lambda: [answers.put(line.split(" with ")[-1].strip())
                                     for line in server.stderr
                                     if "Answered a bootstrap" in line],
                     daemon=True).start()

    def drain(source):
        """What the server reported for the probe that just ran."""
        time.sleep(0.5)
        items = []
        while not source.empty():
            items.append(source.get())
        return items

    def adopted(connections):
        """Whether the client started its RPC session on the bootstrap
        connection, and asserted its bundle on every connection it opened:
        the handover names the bundle, as no environment variable does."""
        sessions = [c for c in connections if c["rpc"]]
        return any(c["bootstrap"] and c["path"] == "/" and
                   c["workload"] == WORKLOAD for c in sessions) and \
            all(c["client_etag"] == ETAG for c in sessions)

    cache = os.path.join(work, "cache")
    expected = os.path.join(cache, "clients", ETAG[8:-1], "libcuda.so.1")

    out, err = probe(CUDA_PROBE, cuda_loader, cache, address)
    connections = drain(reports)
    check(out.get("result") == 0 and out.get("resolved") == expected,
          f"the first driver call loads the served client from the cache: {out} {err[-2000:]}")
    check(out.get("stub", "").endswith("client-loader/libcuda.so.1") and
          out.get("loaded") == expected,
          "dlsym hands out the loader's stub until the client is loaded, then "
          "the client's own function")
    check(drain(answers) == ["200"], "the bootstrap request fetches the bundle")
    check(adopted(connections),
          f"the client starts its RPC session on the connection it was fetched on: {connections}")

    out, err = probe(CUDA_PROBE, cuda_loader, cache, address)
    drain(reports)
    check(out.get("resolved") == expected and drain(answers) == ["304"],
          f"a later process revalidates its cached client with a 304: {out}")

    if os.path.exists(expected):
        os.remove(expected)
    out, err = probe(CUDA_PROBE, cuda_loader, cache, address)
    drain(reports)
    check(out.get("resolved") == expected and drain(answers) == ["200"],
          "a cache missing its client fetches it again")

    out, err = probe(NVML_PROBE, nvml_loader, cache, address)
    connections = drain(reports)
    check(drain(answers) == ["304"], "the NVML loader shares the cached bundle")
    check(adopted(connections),
          f"the NVML client starts its RPC session on the connection it was fetched on: {out} {connections}")

    # Nothing listens: no client, so a call fails as without a driver.
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        closed = f"127.0.0.1:{unused.getsockname()[1]}"
    with tempfile.TemporaryDirectory() as empty:
        out, err = probe(CUDA_PROBE, cuda_loader, empty, closed)
        check(out.get("result") == 100 and "could not get its client" in err,
              f"without a server a driver call fails with no device: {out}")
        out, err = probe(NVML_PROBE, nvml_loader, empty, closed)
        check(out == {"init": 9, "error": "Driver Not Loaded"},
              f"without a server NVML fails as without a driver, and says so: {out}")

    server.kill()

print("client_loader_test: " + ("PASS" if failures == 0 else "FAIL"))
sys.exit(1 if failures else 0)

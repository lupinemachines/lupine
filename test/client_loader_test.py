#!/usr/bin/env python3
"""The client loader against a stand-in server that serves this build's client
as its bundle: the loader fetches it, verifies and caches it, loads it, and
forwards to it; a later process revalidates its cache with a 304, and without a
server a driver call fails as it would without a GPU.

Usage: client_loader_test.py LOADER CLIENT
"""

import hashlib
import http.server
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import zipfile

loader, client = sys.argv[1:3]
PLATFORM = {"x86_64": "linux/amd64", "aarch64": "linux/arm64"}[platform.machine()]
failures = 0


def check(condition, message):
    global failures
    print(("ok    " if condition else "FAIL  ") + message)
    failures += 0 if condition else 1


def bundle():
    """A bundle as cmake/bundle_codegen.py writes one, of this build's client."""
    with open(client, "rb") as f:
        library = f.read()
    manifest = {
        "files": [
            {"mode": "0755", "path": "libcuda.so.1",
             "sha256": hashlib.sha256(library).hexdigest()}
        ],
        "platforms": [PLATFORM],
        "schema": 1,
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
        archive.writestr("libcuda.so.1", library)
    data = out.getvalue()
    return data, f'"sha256:{hashlib.sha256(data).hexdigest()}"'


BUNDLE, ETAG = bundle()
requests = []


class Server(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        requests.append({k.lower(): v for k, v in self.headers.items()} | {"path": self.path})
        if self.path != f"/.well-known/lupine/client/v1/{PLATFORM}":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.headers.get("If-None-Match") == ETAG:
            self.send_response(304)
            self.send_header("ETag", ETAG)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header("ETag", ETAG)
            self.send_header("Content-Length", str(len(BUNDLE)))
            self.end_headers()
            self.wfile.write(BUNDLE)

    def log_message(self, *_):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()
address = f"127.0.0.1:{server.server_address[1]}"

# Each run is a fresh process: what a program's first driver calls do.
PROBE = r"""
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
pfn = ctypes.c_void_p()
status = ctypes.c_int()
result = loader.cuGetProcAddress_v2(b"cuInit", ctypes.byref(pfn), 12000,
                                    ctypes.c_uint64(0), ctypes.byref(status))
loader.dlsym.restype = ctypes.c_void_p
stub = loader.dlsym(None, b"cuInit")
print(json.dumps({"result": result, "resolved": mapped(pfn.value or 0),
                  "stub": mapped(stub or 0)}))
"""


def probe(cache, server):
    env = dict(os.environ, LUPINE_CACHE_DIR=cache)
    env.pop("LUPINE_CONNECTION_LIBRARY", None)
    if server is None:
        env.pop("LUPINE_SERVER", None)
    else:
        env["LUPINE_SERVER"] = server
    run = subprocess.run([sys.executable, "-c", PROBE, loader], env=env,
                         capture_output=True, text=True, timeout=60)
    lines = run.stdout.strip().splitlines()
    return (json.loads(lines[-1]) if lines else {}), run.stderr


with tempfile.TemporaryDirectory() as cache:
    expected = os.path.join(cache, "clients", ETAG[8:-1], "libcuda.so.1")

    out, err = probe(cache, address)
    check(out.get("result") == 0 and out.get("resolved") == expected,
          f"the first driver call loads the served client from the cache: {out} {err}")
    check(out.get("stub", "").endswith("client-loader/libcuda.so.1"),
          "dlsym hands out the loader's own stub for a driver function")
    check(len(requests) == 1 and requests[0].get("accept") ==
          "application/vnd.lupine.client-bundle.v1+zip" and "if-none-match" not in requests[0]
          and requests[0].get("x-lupine-workload-id"),
          "the first fetch asks for the bundle, naming the workload")

    out, err = probe(cache, address)
    check(out.get("resolved") == expected and len(requests) == 2 and
          requests[1].get("if-none-match") == ETAG,
          f"a later process revalidates its cached client with a 304: {out}")

    if os.path.exists(expected):
        with open(expected, "r+b") as damaged:
            damaged.write(b"\0")
    out, err = probe(cache, address)
    check(out.get("resolved") == expected and len(requests) == 3 and
          "if-none-match" not in requests[2],
          "a damaged cached client is fetched again")

    # Nothing listens: no client, so a driver call fails as without a GPU.
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        closed = f"127.0.0.1:{unused.getsockname()[1]}"
    with tempfile.TemporaryDirectory() as empty:
        out, err = probe(empty, closed)
        check(out.get("result") == 100 and "could not get its client" in err,
              f"without a server a driver call fails with no device: {out}")

server.shutdown()
print("client_loader_test: " + ("PASS" if failures == 0 else "FAIL"))
sys.exit(1 if failures else 0)

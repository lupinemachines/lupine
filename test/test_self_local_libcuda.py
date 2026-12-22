import ctypes
import os
import shutil
import socket
import subprocess
import sys
import tempfile

CUDA_SUCCESS = 0
CUDA_ERROR_NO_DEVICE = 100

if len(sys.argv) == 3 and sys.argv[1] == "--child":
    lib = ctypes.CDLL(sys.argv[2])
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    rc = lib.cuInit(0)
    if rc not in (CUDA_SUCCESS, CUDA_ERROR_NO_DEVICE):
        sys.stderr.write(f"unexpected cuInit result: {rc}\n")
        sys.exit(2)
    sys.exit(0)

lib_path = os.path.realpath(sys.argv[1])


def check(real_libcuda_path: str, preload: str | None = None) -> None:
    env = os.environ.copy()
    env.pop("LUPINE_SERVER", None)
    env.pop("LUPINE_CONNECTION_LIBRARY", None)
    env["LUPINE_REAL_LIBCUDA"] = real_libcuda_path
    if preload is not None:
        env["LD_PRELOAD"] = preload
    proc = subprocess.run(
        [sys.executable, __file__, "--child", lib_path],
        env=env,
        timeout=5,
        check=False,
    )
    assert proc.returncode == 0, f"failed for LUPINE_REAL_LIBCUDA={real_libcuda_path}: rc={proc.returncode}"


# Same file as the loaded client (as when CDI mounts Lupine at /usr/lib/.../libcuda.so.1).
check(lib_path)

# A distinct copy of Lupine's libcuda.so.1 on disk.
with tempfile.TemporaryDirectory() as tmpdir:
    copy_path = os.path.join(tmpdir, "libcuda-copy.so.1")
    shutil.copy2(lib_path, copy_path)
    check(copy_path)

# Loaded after libc, as when a preloaded NCCL shim pulls the client in.
check(lib_path, f"libc.so.6:{lib_path}")

# In the same order, the client's own close() calls have to reach libc's: a
# dropped connection fails cuInit instead of crashing.
with socket.create_server(("127.0.0.1", 0)) as listener:
    listener.settimeout(5)
    env = os.environ.copy()
    env.pop("LUPINE_CONNECTION_LIBRARY", None)
    env["LUPINE_SERVER"] = f"127.0.0.1:{listener.getsockname()[1]}"
    env["LD_PRELOAD"] = f"libc.so.6:{lib_path}"
    child = subprocess.Popen([sys.executable, __file__, "--child", lib_path], env=env)
    try:
        listener.accept()[0].close()
        rc = child.wait(timeout=5)
    finally:
        child.kill()
        child.wait()
    assert rc == 2, f"cuInit did not fail cleanly: rc={rc}"

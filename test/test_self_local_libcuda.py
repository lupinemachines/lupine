import ctypes
import os
import shutil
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
    # Answered locally only when the client takes itself for a real driver.
    mode = ctypes.c_int(0)
    rc = lib.cuThreadExchangeStreamCaptureMode(ctypes.byref(mode))
    if rc != CUDA_SUCCESS:
        sys.stderr.write(f"unexpected cuThreadExchangeStreamCaptureMode result: {rc}\n")
        sys.exit(3)
    sys.exit(0)

lib_path = os.path.realpath(sys.argv[1])
preload_path = os.path.realpath(sys.argv[2]) if len(sys.argv) > 2 else None


def check(real_libcuda_path: str, preload: str | None = None) -> None:
    env = os.environ.copy()
    env.pop("LUPINE_SERVER", None)
    env.pop("LUPINE_CONNECTION_LIBRARY", None)
    env["LUPINE_REAL_LIBCUDA"] = real_libcuda_path
    if preload is not None:
        env["LD_PRELOAD"] = preload
        env["LD_LIBRARY_PATH"] = os.path.dirname(lib_path)
    proc = subprocess.run(
        [sys.executable, __file__, "--child", lib_path],
        env=env,
        timeout=5,
        check=False,
    )
    assert proc.returncode == 0, f"failed for LUPINE_REAL_LIBCUDA={real_libcuda_path} LD_PRELOAD={preload}: rc={proc.returncode}"


# Same file as the loaded client (as when CDI mounts Lupine at /usr/lib/.../libcuda.so.1).
check(lib_path)

# A distinct copy of Lupine's libcuda.so.1 on disk.
with tempfile.TemporaryDirectory() as tmpdir:
    copy_path = os.path.join(tmpdir, "libcuda-copy.so.1")
    shutil.copy2(lib_path, copy_path)
    check(copy_path)

# The client loaded after libc, as the dependency of a preloaded library.
if preload_path is not None:
    check(lib_path, preload_path)

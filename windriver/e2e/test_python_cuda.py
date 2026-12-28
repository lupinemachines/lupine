#!/usr/bin/env python3
"""End-to-end Windows Python CUDA validation for Lupine windriver (#909/#911/#915).

Verifies unmodified Python ctypes Driver API + NVML calls against Lupine's
nvcuda.dll/nvml.dll using the real Windows Registry persistent config path
(HKCU\\SOFTWARE\\Lupine\\WinDriver, with LUPINE_SERVER unset), concurrent
multi-process isolation, disabled policy enforcement, and bounded offline errors.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REG_SUBKEY = r"SOFTWARE\Lupine\WinDriver"


def get_loaded_dll_path(handle: int) -> str:
    if sys.platform != "win32":
        return "<non-windows>"
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    k32.GetModuleFileNameW.restype = ctypes.c_uint32
    buf = ctypes.create_unicode_buffer(1024)
    n = k32.GetModuleFileNameW(ctypes.c_void_p(handle), buf, len(buf))
    return buf.value if n > 0 else "<unknown>"


def get_sym(lib, *names):
    for name in names:
        if hasattr(lib, name):
            return getattr(lib, name)
    raise AttributeError(f"None of {names} found")


def run_driver_check(dll_dir: str | None, tag: int = 1) -> dict:
    path = str(Path(dll_dir) / "nvcuda.dll") if dll_dir else "nvcuda.dll"
    lib = ctypes.WinDLL(path) if sys.platform == "win32" else ctypes.CDLL(path)
    loaded = get_loaded_dll_path(lib._handle)

    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    rc = lib.cuInit(0)
    if rc != 0:
        raise RuntimeError(f"cuInit(0) returned {rc} (loaded={loaded})")

    count = ctypes.c_int(0)
    lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    assert lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0

    dev = ctypes.c_int(0)
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    assert lib.cuDeviceGet(ctypes.byref(dev), 0) == 0

    name_buf = ctypes.create_string_buffer(256)
    lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    assert lib.cuDeviceGetName(name_buf, 256, dev.value) == 0

    # Verify Windows cuDeviceGetLuid export & fallback.
    luid_hex = None
    if hasattr(lib, "cuDeviceGetLuid"):
        luid = (ctypes.c_ubyte * 8)()
        node_mask = ctypes.c_uint(0)
        lib.cuDeviceGetLuid.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.c_int]
        assert lib.cuDeviceGetLuid(luid, ctypes.byref(node_mask), dev.value) == 0
        assert node_mask.value != 0
        luid_hex = bytes(luid).hex()

    # Context + H2D/D2H memory round-trip.
    ctx_create = get_sym(lib, "cuCtxCreate_v2", "cuCtxCreate")
    ctx_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    ctx = ctypes.c_void_p()
    assert ctx_create(ctypes.byref(ctx), 0, dev.value) == 0

    n = 1024
    Arr = ctypes.c_uint32 * n
    src = Arr(*[(i * 131 + tag) & 0xFFFFFFFF for i in range(n)])
    dst = Arr()
    nbytes = ctypes.sizeof(src)

    mem_alloc = get_sym(lib, "cuMemAlloc_v2", "cuMemAlloc")
    mem_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    mem_free = get_sym(lib, "cuMemFree_v2", "cuMemFree")
    mem_free.argtypes = [ctypes.c_uint64]
    htod = get_sym(lib, "cuMemcpyHtoD_v2", "cuMemcpyHtoD")
    htod.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    dtoh = get_sym(lib, "cuMemcpyDtoH_v2", "cuMemcpyDtoH")
    dtoh.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]

    dptr = ctypes.c_uint64()
    t0 = time.perf_counter()
    assert mem_alloc(ctypes.byref(dptr), nbytes) == 0
    assert htod(dptr.value, src, nbytes) == 0
    assert dtoh(dst, dptr.value, nbytes) == 0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert list(dst) == list(src), "H2D/D2H mismatch"

    mem_free(dptr.value)
    ctx_destroy = get_sym(lib, "cuCtxDestroy_v2", "cuCtxDestroy")
    ctx_destroy.argtypes = [ctypes.c_void_p]
    ctx_destroy(ctx)

    return {
        "loaded_dll": loaded,
        "device_count": count.value,
        "device_name": name_buf.value.decode("utf-8", errors="replace"),
        "luid": luid_hex,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def run_nvml_check(dll_dir: str | None) -> dict | None:
    if sys.platform != "win32":
        return None
    path = Path(dll_dir) / "nvml.dll" if dll_dir else Path("nvml.dll")
    if dll_dir and not path.exists():
        return None
    lib = ctypes.WinDLL(str(path))
    init_fn = get_sym(lib, "nvmlInit_v2", "nvmlInit")
    init_fn.restype = ctypes.c_int
    if init_fn() != 0:
        raise RuntimeError("nvmlInit failed")
    count_fn = get_sym(lib, "nvmlDeviceGetCount_v2", "nvmlDeviceGetCount")
    count_fn.argtypes = [ctypes.POINTER(ctypes.c_uint)]
    count = ctypes.c_uint(0)
    assert count_fn(ctypes.byref(count)) == 0
    lib.nvmlShutdown()
    return {"loaded_nvml": get_loaded_dll_path(lib._handle), "nvml_device_count": count.value}


@contextmanager
def temp_hkcu_config(server: str, enabled: bool = True):
    import winreg

    saved: dict[str, tuple[object, int]] = {}
    existed = False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_SUBKEY, 0, winreg.KEY_READ) as k:
            existed = True
            for name in ("Server", "Enabled", "ConnectTimeoutMs", "MaxConnectRetries"):
                try:
                    saved[name] = winreg.QueryValueEx(k, name)
                except FileNotFoundError:
                    pass
    except FileNotFoundError:
        pass

    try:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, REG_SUBKEY, 0, winreg.KEY_WRITE) as k:
            winreg.SetValueEx(k, "Server", 0, winreg.REG_SZ, server)
            winreg.SetValueEx(k, "Enabled", 0, winreg.REG_DWORD, 1 if enabled else 0)
            winreg.SetValueEx(k, "ConnectTimeoutMs", 0, winreg.REG_DWORD, 2000)
            winreg.SetValueEx(k, "MaxConnectRetries", 0, winreg.REG_DWORD, 0)
        yield
    finally:
        if existed:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, REG_SUBKEY, 0, winreg.KEY_WRITE) as k:
                for name in ("Server", "Enabled", "ConnectTimeoutMs", "MaxConnectRetries"):
                    if name in saved:
                        winreg.SetValueEx(k, name, 0, saved[name][1], saved[name][0])
                    else:
                        try:
                            winreg.DeleteValue(k, name)
                        except FileNotFoundError:
                            pass
        else:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, REG_SUBKEY)
            except OSError:
                pass


def spawn_worker(dll_dir: str | None, lupine_server: str | None, tag: int):
    env = os.environ.copy()
    if lupine_server is None:
        env.pop("LUPINE_SERVER", None)
    else:
        env["LUPINE_SERVER"] = lupine_server
    cmd = [sys.executable, __file__, "--worker", f"--tag={tag}"]
    if dll_dir:
        cmd.append(f"--dll-dir={dll_dir}")
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dll-dir", default=None)
    parser.add_argument("--server", default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tag", type=int, default=1)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(run_driver_check(args.dll_dir, tag=args.tag)))
        return 0
    if not args.server:
        raise SystemExit("--server <host:port> is required")

    # 1. Persistent HKCU Registry config (NO LUPINE_SERVER env var!) + concurrency.
    with temp_hkcu_config(args.server, enabled=True):
        p1 = spawn_worker(args.dll_dir, None, tag=11)
        out1, err1 = p1.communicate(timeout=60)
        if p1.returncode != 0:
            raise RuntimeError(f"Persistent Registry worker failed: {err1}")
        r_persist = json.loads(out1)

        c1 = spawn_worker(args.dll_dir, None, tag=22)
        c2 = spawn_worker(args.dll_dir, None, tag=33)
        oc1, ec1 = c1.communicate(timeout=60)
        oc2, ec2 = c2.communicate(timeout=60)
        if c1.returncode != 0 or c2.returncode != 0:
            raise RuntimeError(f"Concurrent workers failed: {ec1} | {ec2}")

    # 2. Explicit LUPINE_SERVER override.
    p_exp = spawn_worker(args.dll_dir, args.server, tag=44)
    out_exp, err_exp = p_exp.communicate(timeout=60)
    if p_exp.returncode != 0:
        raise RuntimeError(f"Explicit LUPINE_SERVER worker failed: {err_exp}")

    # 3. Disabled persistent config rejects cuInit cleanly.
    with temp_hkcu_config(args.server, enabled=False):
        p_dis = spawn_worker(args.dll_dir, None, tag=55)
        p_dis.communicate(timeout=30)
        if p_dis.returncode == 0:
            raise RuntimeError("Expected disabled HKCU config to reject cuInit")

    # 4. Offline unreachable server fails within bounded time.
    with temp_hkcu_config("127.0.0.1:1", enabled=True):
        t_off = time.perf_counter()
        p_off = spawn_worker(args.dll_dir, None, tag=66)
        p_off.communicate(timeout=15)
        offline_ms = (time.perf_counter() - t_off) * 1000.0
        if p_off.returncode == 0:
            raise RuntimeError("Expected offline server to fail cuInit")

    os.environ["LUPINE_SERVER"] = args.server
    nvml_res = run_nvml_check(args.dll_dir)

    print(json.dumps({
        "ok": True,
        "persistent_registry_run": r_persist,
        "explicit_env_run": json.loads(out_exp),
        "concurrent_workers": [json.loads(oc1), json.loads(oc2)],
        "disabled_policy_rejected": True,
        "offline_bounded_failure_ms": round(offline_ms, 2),
        "nvml": nvml_res,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

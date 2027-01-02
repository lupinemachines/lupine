#!/usr/bin/env python3
"""Regression check and benchmark for LD_PRELOAD=libcuda.so.1 startup overhead."""

import os
import re
import shutil
import statistics
import subprocess
import sys
import time

# Before #1229, a 25 MiB static dirty-range queue with a dynamic constructor
# faulted ~6,400 zero pages (~15 ms) on every process start.
MAX_BSS_BYTES = 1 * 1024 * 1024
MAX_DELTA_MINFLT = 2000


def read_bss_size(lib_path: str) -> int:
    readelf = shutil.which("readelf")
    if readelf is None:
        return -1
    out = subprocess.check_output([readelf, "-SW", lib_path], text=True)
    m = re.search(r"\.bss\s+NOBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", out)
    if not m:
        raise AssertionError(f".bss section not found in {lib_path}")
    return int(m.group(1), 16)


def check_lupine_ctors(lib_path: str) -> None:
    nm = shutil.which("nm")
    if nm is None:
        return
    # Older libstdc++ (GCC 11/12, e.g. Ubuntu 22.04) emits a per-TU constructor
    # calling std::ios_base::Init::Init() whenever <iostream> is included.
    undef = subprocess.run([nm, "-u", "-C", lib_path], text=True, capture_output=True)
    if undef.returncode == 0 and "std::ios_base::Init::Init()" in undef.stdout:
        return
    syms = subprocess.run([nm, "-C", lib_path], text=True, capture_output=True)
    if syms.returncode != 0:
        return
    # Ignore statically linked libstdc++.a .cc runtime initializers.
    ctors = [line.strip() for line in syms.stdout.splitlines() if re.search(r"_GLOBAL__sub_I\S*\.cpp\b", line)]
    if ctors:
        raise AssertionError(f"{lib_path} has eager Lupine C++ static constructors:\n" + "\n".join(ctors))


def verify_preload_loaded(lib_path: str, preload_env: dict[str, str]) -> None:
    cat = shutil.which("cat") or "/bin/cat"
    proc = subprocess.run([cat, "/proc/self/maps"], env=preload_env, text=True, capture_output=True)
    if proc.returncode != 0 or "cannot be preloaded" in proc.stderr:
        raise AssertionError(f"LD_PRELOAD failed (rc={proc.returncode}): {proc.stderr.strip()}")
    if lib_path not in proc.stdout:
        raise AssertionError(f"LD_PRELOAD={lib_path} was not mapped into child /proc/self/maps")


def measure_true(env: dict[str, str], runs: int, warmup: int = 2) -> tuple[list[float], list[int]]:
    times_ms: list[float] = []
    minflts: list[int] = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        proc = subprocess.Popen(["/bin/true"], env=env, stderr=subprocess.PIPE)
        _, status, rusage = os.wait4(proc.pid, 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        proc.returncode = os.waitstatus_to_exitcode(status)
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        if proc.returncode != 0 or "cannot be preloaded" in stderr:
            raise AssertionError(f"/bin/true failed (rc={proc.returncode}): {stderr.strip()}")
        if i >= warmup:
            times_ms.append(elapsed_ms)
            minflts.append(rusage.ru_minflt)
    return times_ms, minflts


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write(f"usage: {sys.argv[0]} <path/to/libcuda.so.1> [runs]\n")
        return 2

    lib_path = os.path.realpath(sys.argv[1])
    runs = int(sys.argv[2]) if len(sys.argv) >= 3 else 25

    bss_bytes = read_bss_size(lib_path)
    if bss_bytes > MAX_BSS_BYTES:
        raise AssertionError(f"{lib_path} .bss is {bss_bytes}B (limit {MAX_BSS_BYTES}B)")
    check_lupine_ctors(lib_path)

    base_env = {
        k: v for k, v in os.environ.items()
        if k not in ("LD_PRELOAD", "LUPINE_SERVER", "LUPINE_CONNECTION_LIBRARY")
    }
    preload_env = {**base_env, "LD_PRELOAD": lib_path}
    verify_preload_loaded(lib_path, preload_env)

    base_times, base_minflts = measure_true(base_env, runs)
    preload_times, preload_minflts = measure_true(preload_env, runs)

    base_med = statistics.median(base_times)
    preload_med = statistics.median(preload_times)
    base_flt = int(statistics.median(base_minflts))
    preload_flt = int(statistics.median(preload_minflts))
    delta_flt = preload_flt - base_flt

    print(
        f"preload_startup: bss={bss_bytes}B baseline_median={base_med:.3f}ms "
        f"preload_median={preload_med:.3f}ms overhead={preload_med - base_med:.3f}ms "
        f"minflt={base_flt}->{preload_flt} (delta={delta_flt})"
    )
    if delta_flt > MAX_DELTA_MINFLT:
        raise AssertionError(f"LD_PRELOAD={lib_path} caused {delta_flt} extra minor page faults (limit {MAX_DELTA_MINFLT})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

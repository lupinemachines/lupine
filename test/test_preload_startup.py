#!/usr/bin/env python3
"""Regression check and benchmark for LD_PRELOAD=libcuda.so.1 startup overhead.

When libcuda.so.1 is preloaded into every process in a container (e.g. HAMi
remote GPU mode), non-CUDA processes should pay neither eager static
constructors nor large .bss page-fault storms before any CUDA call is made.
"""

import os
import re
import shutil
import statistics
import subprocess
import sys
import time

# Before issue #1229, a 25 MiB static dirty-range queue with a non-constexpr
# constructor faulted ~6,400 zero pages (~15 ms) on every process start.
MAX_BSS_BYTES = 1 * 1024 * 1024
MAX_DELTA_MINFLT = 2000


def read_bss_size(lib_path: str) -> int:
    readelf = shutil.which("readelf")
    if readelf is None:
        return -1
    out = subprocess.check_output([readelf, "-SW", lib_path], text=True)
    for line in out.splitlines():
        m = re.search(r"\.bss\s+NOBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", line)
        if m:
            return int(m.group(1), 16)
    raise AssertionError(f".bss section not found in {lib_path}")


def find_lupine_static_constructors(lib_path: str) -> list[str]:
    nm = shutil.which("nm")
    if nm is None:
        return []
    proc = subprocess.run([nm, "-C", lib_path], text=True, capture_output=True)
    if proc.returncode != 0:
        # Stripped shared libraries have no regular symbol table; skip nm check.
        return []
    found = []
    for line in proc.stdout.splitlines():
        # Statically linked libstdc++.a contributes small .cc runtime
        # initializers (eh_alloc.cc, locale_inst.cc, ...); flag any Lupine
        # translation unit (.cpp) constructor.
        if re.search(r"_GLOBAL__sub_I\S*\.cpp\b", line):
            found.append(line.strip())
    return found


def measure_true(env: dict[str, str], runs: int, warmup: int = 2) -> tuple[list[float], list[int]]:
    times_ms: list[float] = []
    minflts: list[int] = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        proc = subprocess.Popen(["/bin/true"], env=env)
        _, status, rusage = os.wait4(proc.pid, 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0):
            raise AssertionError(f"/bin/true failed with status={status}")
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
    if bss_bytes >= 0 and bss_bytes > MAX_BSS_BYTES:
        raise AssertionError(
            f"{lib_path} .bss is {bss_bytes} bytes (limit {MAX_BSS_BYTES}); "
            "large static tables must be allocated lazily"
        )

    ctors = find_lupine_static_constructors(lib_path)
    if ctors:
        raise AssertionError(
            f"{lib_path} has eager Lupine C++ static constructors:\n" + "\n".join(ctors)
        )

    base_env = os.environ.copy()
    base_env.pop("LD_PRELOAD", None)
    base_env.pop("LUPINE_SERVER", None)
    base_env.pop("LUPINE_CONNECTION_LIBRARY", None)

    preload_env = base_env.copy()
    preload_env["LD_PRELOAD"] = lib_path

    base_times, base_minflts = measure_true(base_env, runs)
    preload_times, preload_minflts = measure_true(preload_env, runs)

    base_med = statistics.median(base_times)
    preload_med = statistics.median(preload_times)
    overhead_med = preload_med - base_med
    base_flt = int(statistics.median(base_minflts))
    preload_flt = int(statistics.median(preload_minflts))
    delta_flt = preload_flt - base_flt

    print(
        f"preload_startup: bss={bss_bytes}B "
        f"baseline_median={base_med:.3f}ms preload_median={preload_med:.3f}ms "
        f"overhead={overhead_med:.3f}ms "
        f"minflt={base_flt}->{preload_flt} (delta={delta_flt})"
    )

    if delta_flt > MAX_DELTA_MINFLT:
        raise AssertionError(
            f"LD_PRELOAD={lib_path} caused {delta_flt} extra minor page faults "
            f"(limit {MAX_DELTA_MINFLT})"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())

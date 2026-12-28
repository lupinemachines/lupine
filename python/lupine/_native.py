"""Native LUPINE client library loader.

Each platform wheel packages the native client in ``lupine/_libs``: the
CUDA driver API and NVML shims, and on Linux the NCCL and nvSHMEM shims. The
ARM64 macOS wheel also packages the converted CUDA runtime and operators. A
development ``LUPINE_LIBDIR`` points at another client directory instead.

``load()`` preloads the driver and NVML shims, then the packaged CUDA runtime:

============= ================== ====================
Platform      driver shim        NVML shim
============= ================== ====================
linux-x86_64  libcuda.so.1       libnvidia-ml.so.1
linux-aarch64 libcuda.so.1       libnvidia-ml.so.1
macosx-*      libcuda.dylib      libnvidia-ml.dylib
win-*         nvcuda.dll         nvml.dll
============= ================== ====================

NCCL and nvSHMEM cannot work through the driver alone, so their shims are
loaded when the client has them and the platform has no native copy (an
``nvidia-nccl-*`` wheel or a system library).

The shims are preloaded with global visibility so that CUDA consumers
resolve them instead of (or, where a real NVIDIA stack exists, in front of)
the real driver; the program's own CUDA runtime and libraries run against
it:

* PyTorch's CUDA wheels load the driver lazily by soname, so preloading the
  shim routes every driver call to the LUPINE server.
* Natively compiled CUDA code (nvcc/clang) resolves the driver shim directly.

The loader is dependency-free (stdlib only) and never imports torch.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib.util
import os
import sys
import sysconfig
from pathlib import Path

# Shims every client carries, in load order: the driver first, because every
# other shim links against it.
_REQUIRED = {
    "linux": ("libcuda.so.1", "libnvidia-ml.so.1"),
    "darwin": ("libcuda.dylib", "libnvidia-ml.dylib"),
    "win32": ("nvcuda.dll", "nvml.dll"),
}

_DRIVER = {"linux": "libcuda.so.1", "darwin": "libcuda.dylib", "win32": "nvcuda.dll"}

# The ARM64 macOS wheel also packages these application libraries. Their
# embedded Linux libc must stay local.
_RUNTIMES = {"darwin": ("libcudart.dylib", "liblupine_aten.dylib")}

# Shims loaded only when the client has them and no native library answers to
# the same soname: soname stem -> (``nvidia.*`` wheel package,
# ``ctypes.util.find_library`` name).
_CONDITIONAL = {
    "libnccl": ("nvidia.nccl", "nccl"),
    "libnvshmem_host": ("nvidia.nvshmem", "nvshmem_host"),
}

_SUFFIX = {"linux": ".so", "darwin": ".dylib", "win32": ".dll"}

_loaded: dict[str, str] = {}
_handles: dict[str, ctypes.CDLL] = {}


def libdir() -> Path:
    """Directory holding the native client: ``LUPINE_LIBDIR``, else the wheel's."""

    override = os.environ.get("LUPINE_LIBDIR")
    return Path(override) if override else Path(__file__).parent / "_libs"


def native_arm64_windows() -> bool:
    """A native arm64 Python on Windows on ARM.

    NVIDIA publishes no CUDA runtime for Windows arm64, so such a process gets
    the driver and NVML only; a CUDA PyTorch needs an x64 Python, which the OS
    runs under emulation.
    """

    return sys.platform == "win32" and sysconfig.get_platform() == "win-arm64"


def _soname_stem(name: str) -> str:
    return name.split(".", 1)[0]


def _native_available(package: str, library: str) -> bool:
    """Whether the platform already supplies ``library`` outside LUPINE."""

    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            if (Path(location) / "lib").is_dir():
                return True
    return ctypes.util.find_library(library) is not None


def _shim_names(directory: Path) -> tuple[str, ...]:
    """The shims to load from the client directory, driver first."""

    present = sorted(
        entry.name
        for entry in directory.iterdir()
        if _SUFFIX[sys.platform] in entry.name and entry.is_file()
    )
    selected = [name for name in _REQUIRED[sys.platform] if name in present]
    for name in present:
        native = _CONDITIONAL.get(_soname_stem(name))
        if native is not None and (name in _loaded or not _native_available(*native)):
            selected.append(name)
    return tuple(selected)


def load(*, missing_ok: bool = True) -> dict[str, str]:
    """Preload the LUPINE client.

    Returns a map of library name to loaded path. Idempotent: later calls
    only load libraries not already loaded into this process. Raises
    ``LupineError`` (from :mod:`lupine`) when there is no client and
    ``missing_ok`` is false.
    """

    from . import LupineError

    directory = libdir()
    if sys.platform not in _REQUIRED or not directory.is_dir():
        if missing_ok:
            return dict(_loaded)
        raise LupineError(
            "No LUPINE native client for this platform "
            f"({sys.platform}): install a platform wheel of lupine, or set "
            "LUPINE_LIBDIR."
        )

    names = _shim_names(directory)
    missing = [name for name in _REQUIRED[sys.platform] if name not in names]
    if missing:
        if missing_ok:
            return dict(_loaded)
        raise LupineError(f"The LUPINE client is missing: {sorted(missing)}")

    if sys.platform == "win32":
        # LoadLibrary search order includes directories added here; CUDA
        # consumers load "nvcuda.dll" by name.
        os.add_dll_directory(str(directory))
    elif (directory / _DRIVER[sys.platform]).is_file():
        # Triton compiles a small launcher against libcuda and therefore needs
        # a filesystem directory even when the shim is already RTLD_GLOBAL.
        os.environ.setdefault("TRITON_LIBCUDA_PATH", str(directory))

    for name in names:
        if name in _loaded:
            continue
        path = directory / name
        if not path.exists():
            if missing_ok:
                continue
            raise LupineError(f"LUPINE library missing: {path}")
        handle = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        _loaded[name] = str(path)
        if handle is not None:
            _handles[name] = handle
    runtime_names = _RUNTIMES.get(sys.platform, ())
    runtime_directory = Path(
        os.environ.get("LUPINE_RUNTIME_LIBDIR", Path(__file__).parent / "_libs")
    )
    if runtime_names and runtime_directory.is_dir():
        for name in runtime_names:
            if name in _loaded:
                continue
            path = runtime_directory / name
            if not path.is_file():
                if missing_ok:
                    continue
                raise LupineError(f"Packaged LUPINE runtime missing: {path}")
            ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
            _loaded[name] = str(path)
    return dict(_loaded)


def loaded() -> dict[str, str]:
    """Libraries this process loaded through :func:`load`, by name."""

    return dict(_loaded)


def driver_handle() -> ctypes.CDLL | None:
    """Return the loaded native CUDA driver shim handle, if available.

    Checks libraries loaded via :func:`load` first, then (on POSIX) the global
    process symbol table so ``LD_PRELOAD``-ed shims work without calling
    :func:`load`.
    """

    driver_name = _DRIVER.get(sys.platform)
    if driver_name is not None:
        if driver_name in _loaded:
            handle = _handles.get(driver_name)
            if handle is not None:
                return handle
            path = _loaded[driver_name]
            try:
                handle = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                handle = None
            if handle is not None:
                _handles[driver_name] = handle
                return handle
    if sys.platform != "win32":
        try:
            process = ctypes.CDLL(None)
        except OSError:
            return None
        if hasattr(process, "lupine_session_info_capture_v1"):
            return process
    return None

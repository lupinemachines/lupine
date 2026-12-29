"""The packaged PyTorch CUDA operators' C interface (cmake/aten_bridge.cpp)."""

import ctypes as ct
from functools import cached_property

from .. import LupineError, _native
from .ext import torch_version

# Installs python/macos-runtime's wheels, which are too large for PyPI.
MACOS_RUNTIME_URL = (
    "https://github.com/lupinemachines/lupine/releases/download/macos-runtime-1.1.0/"
    "lupine_macos_torch-1.1.0-py3-none-macosx_26_0_arm64.whl"
)

# In the order of csrc/wire.h's aten_api.
ENTRY_POINTS = ("error", "call", "has_kernel", "alloc", "free", "synchronize", "generator")


class Operators:
    def __init__(self, library):
        self.library = library
        self.library.lupine_aten_error.restype = ct.c_char_p
        self.library.lupine_aten_torch_version.restype = ct.c_char_p
        self.library.lupine_aten_device.argtypes = [ct.c_char_p, ct.c_int64, ct.c_void_p]

    def entry_points(self):
        return tuple(
            ct.cast(getattr(self.library, f"lupine_aten_{name}"), ct.c_void_p).value
            for name in ENTRY_POINTS
        )

    def check(self, status):
        if status:
            raise RuntimeError(self.library.lupine_aten_error().decode())

    @cached_property
    def device(self):
        """The GPU's name, major, minor, processors and total memory."""

        name, values = ct.create_string_buffer(256), (ct.c_int64 * 4)()
        self.check(self.library.lupine_aten_device(name, len(name) - 1, values))
        return (name.value.decode(), *values)

    def memory(self):
        """Allocated bytes, their peak, reserved bytes and their peak."""

        values = (ct.c_int64 * 4)()
        self.check(self.library.lupine_aten_memory(values))
        return tuple(values)

    def free_memory(self):
        value = ct.c_int64()
        self.check(self.library.lupine_aten_free_memory(ct.byref(value)))
        return value.value

    def synchronize(self):
        self.check(self.library.lupine_aten_synchronize())

    def empty_cache(self):
        self.check(self.library.lupine_aten_empty_cache())

    def reset_peak_memory(self):
        self.check(self.library.lupine_aten_reset_peak_memory())


def load():
    path = _native.load(missing_ok=False).get("liblupine_aten.dylib")
    library = path and ct.CDLL(path, mode=ct.RTLD_LOCAL)
    # Upgrading lupine doesn't upgrade the library, a separate install.
    if not hasattr(library, "lupine_aten_call"):
        raise LupineError(
            "PyTorch on macOS needs Apple silicon and this version of the Lupine "
            f"runtime: pip install {MACOS_RUNTIME_URL}"
        )
    loaded = Operators(library)
    # Operators' arguments and dtypes change between PyTorch's minor releases.
    installed, packaged = torch_version(), library.lupine_aten_torch_version().decode()
    if installed.split(".")[:2] != packaged.split(".")[:2]:
        raise LupineError(
            f"the Lupine runtime is for PyTorch {packaged}, not {installed}: "
            f"pip install torch=={packaged}"
        )
    return loaded

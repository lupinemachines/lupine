"""Direct calls into the macOS runtime's CUDA libraries, for its tests."""

from __future__ import annotations

import ctypes as ct
import struct

from lupine import _native

I = ct.c_int
U = ct.c_uint
Q = ct.c_int64
P = ct.c_void_p
S = ct.c_size_t
F = ct.c_float


class LinuxInt64(ct.c_int64):
    @classmethod
    def from_param(cls, value):
        return ct.c_int64.from_param(getattr(value, "value", value))


class LinuxUInt64(ct.c_uint64):
    @classmethod
    def from_param(cls, value):
        return ct.c_uint64.from_param(getattr(value, "value", value))


class LinuxFloatSlot(ct.c_double):
    @classmethod
    def from_param(cls, value):
        # Keep the float in the FP argument bank, but reserve an eight-byte
        # spill slot. A double carries the float's bits, not its numeric value.
        value = ct.c_float(getattr(value, "value", value)).value
        bits = struct.pack("<f", value) + b"\0" * 4
        return ct.c_double.from_param(struct.unpack("<d", bits)[0])


class LinuxBoolSlot(ct.c_uint64):
    @classmethod
    def from_param(cls, value):
        return ct.c_uint64.from_param(bool(getattr(value, "value", value)))


def linux_argtypes(types):
    """Give spilled Linux scalar arguments eight-byte AAPCS64 stack slots.

    Apple ARM64 packs narrow stack arguments. Register arguments and the
    separate floating-point register bank retain their declared types.
    """
    general, floating = 0, 0
    result = []
    signed = (ct.c_byte, ct.c_short, ct.c_int, ct.c_long, ct.c_longlong)
    unsigned = (
        ct.c_ubyte,
        ct.c_ushort,
        ct.c_uint,
        ct.c_ulong,
        ct.c_ulonglong,
        ct.c_bool,
    )
    for argument in types:
        if argument in (ct.c_float, ct.c_double):
            if floating >= 8 and argument == ct.c_float:
                argument = LinuxFloatSlot
            floating += 1
        else:
            if general >= 8 and ct.sizeof(argument) < 8:
                if argument is ct.c_bool:
                    argument = LinuxBoolSlot
                elif argument in signed:
                    argument = LinuxInt64
                elif argument in unsigned:
                    argument = LinuxUInt64
                else:
                    raise NotImplementedError("unsupported Linux stack argument type")
            general += 1
        result.append(argument)
    return tuple(result)


class Runtime:
    def __init__(self):
        loaded = _native.load(missing_ok=False)
        self.runtime = ct.CDLL(loaded["libcudart.dylib"], mode=ct.RTLD_LOCAL)
        self.export_abi = getattr(self.runtime, "machso_native_export_abi", None)
        if self.export_abi is not None:
            self.export_abi.argtypes = [ct.c_char_p]
            self.export_abi.restype = I
        self.driver = ct.CDLL(loaded["libcuda.dylib"])
        self.get_count = self.bind(self.runtime, "cudaGetDeviceCount", ct.POINTER(I))
        self.allocate = self.bind(self.runtime, "cudaMalloc", ct.POINTER(P), S)
        self.free = self.bind(self.runtime, "cudaFree", P)
        self.copy = self.bind(self.runtime, "cudaMemcpy", P, P, S, I)
        self.sync = self.bind(self.runtime, "cudaDeviceSynchronize")
        # Driver calls need the context this makes current.
        self.check(self.free(None), "cudaFree(0)")

    def bind(self, library, name, *types):
        function = getattr(library, name)
        native = library is not self.runtime or (
            self.export_abi is not None and self.export_abi(name.encode())
        )
        function.argtypes = types if native else linux_argtypes(types)
        function.restype = I
        return function

    @staticmethod
    def check(status, name):
        if status:
            raise RuntimeError(f"Lupine native {name} failed with CUDA status {status}")

    def malloc(self, size):
        result = P()
        self.check(self.allocate(ct.byref(result), max(size, 1)), "cudaMalloc")
        return result.value

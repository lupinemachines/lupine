"""Package one platform's native client into a wheel.

``LUPINE_CLIENT_DIR`` names a client as native-clients.yml builds it (the
driver and NVML shims, and on Linux NCCL and nvSHMEM), and ``LUPINE_WHEEL_TAG``
the platform tag it runs on. The ARM64 macOS wheel also packages the CUDA
runtime from ``LUPINE_MACOS_RUNTIME_DIR``. Without either directory the wheel
is pure Python, for development against a ``LUPINE_LIBDIR``.
"""

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_SUFFIXES = (".so", ".dylib", ".dll")
_RUNTIMES = ("libcudart.dylib", "liblupine_aten.dylib")


class PlatformHook(BuildHookInterface):
    def initialize(self, version, build_data):
        client = os.environ.get("LUPINE_CLIENT_DIR")
        runtime = os.environ.get("LUPINE_MACOS_RUNTIME_DIR")
        if self.target_name != "wheel" or not (client or runtime):
            return
        tag = os.environ.get("LUPINE_WHEEL_TAG")
        if not tag:
            raise ValueError("LUPINE_WHEEL_TAG names the platform of a native wheel")
        paths = []
        if client:
            paths += [
                path
                for path in sorted(Path(client).resolve().iterdir())
                if path.is_file() and any(s in path.name for s in _SUFFIXES)
            ]
            if not paths:
                raise ValueError(f"{client} holds no native client")
        if runtime:
            for name in _RUNTIMES:
                path = Path(runtime).resolve() / name
                if not path.is_file():
                    raise ValueError(f"Mac runtime package is missing {path}")
                paths.append(path)
        for path in paths:
            build_data["force_include"][str(path)] = f"lupine/_libs/{path.name}"
        build_data["pure_python"] = False
        build_data["tag"] = tag

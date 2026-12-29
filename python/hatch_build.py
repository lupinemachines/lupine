"""Package one platform's native client into a wheel.

``LUPINE_CLIENT_DIR`` names a client as native-clients.yml builds it (the
driver and NVML shims, and on Linux NCCL and nvSHMEM), and ``LUPINE_WHEEL_TAG``
the platform tag it runs on. Without a client the wheel is pure Python, for
development against a ``LUPINE_LIBDIR``. ``macos-runtime`` builds its wheels
with this hook too.
"""

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_SUFFIXES = (".so", ".dylib", ".dll")


class PlatformHook(BuildHookInterface):
    def initialize(self, version, build_data):
        client = os.environ.get("LUPINE_CLIENT_DIR")
        if self.target_name != "wheel" or not client:
            return
        tag = os.environ.get("LUPINE_WHEEL_TAG")
        if not tag:
            raise ValueError("LUPINE_WHEEL_TAG names the platform of a native wheel")
        paths = [
            path
            for path in sorted(Path(client).resolve().iterdir())
            if path.is_file() and any(s in path.name for s in _SUFFIXES)
        ]
        if not paths:
            raise ValueError(f"{client} holds no native client")
        licenses = Path(client).resolve() / "licenses"
        if licenses.is_dir():
            build_data["force_include"][str(licenses)] = (
                f"lupine/_libs/licenses/{self.metadata.name}"
            )
        for path in paths:
            build_data["force_include"][str(path)] = f"lupine/_libs/{path.name}"
        build_data["pure_python"] = False
        build_data["tag"] = tag

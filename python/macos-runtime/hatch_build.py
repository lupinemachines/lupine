"""Package a converted dylib, and the licenses of its contents, for ARM64 macOS.

``LUPINE_MACOS_RUNTIME_DIR`` holds the dylibs and ``licenses`` as
native-clients.yml builds them. Both wheels install into
``lupine_macos_runtime``.
"""

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class MacOSHook(BuildHookInterface):
    def initialize(self, version, build_data):
        library = self.config["library"]
        runtime = Path(os.environ["LUPINE_MACOS_RUNTIME_DIR"]).resolve()
        for source, name in (
            (runtime / library, library),
            (runtime / "licenses", f"licenses/{self.metadata.name}"),
        ):
            if not source.exists():
                raise ValueError(f"the macOS runtime is missing {source}")
            build_data["force_include"][str(source)] = f"lupine_macos_runtime/{name}"
        build_data["pure_python"] = False
        build_data["tag"] = "py3-none-macosx_26_0_arm64"

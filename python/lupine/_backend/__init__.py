"""PyTorch's GPU operators on a Mac.

macOS PyTorch has no CUDA build, so ``liblupine_aten.dylib`` packages the
operators of the ARM64 Linux one, converted to run here and to reach the GPU
through the Lupine driver client. ``csrc`` gives this process's PyTorch a device
whose operators run in those, and ``device.py`` is its ``torch.lupine``.
"""

from __future__ import annotations

import atexit
from typing import Any

_started: dict[str, Any] = {}


def _extension() -> Any:
    from . import ext

    return ext.load()


def is_started() -> bool:
    return bool(_started)


def start() -> None:
    if _started:
        return
    from . import operators

    loaded = operators.load()
    extension = _extension()
    import torch

    extension.register(1, loaded.entry_points())
    # Tensors outlive the interpreter's last statement, and the library may not.
    atexit.register(extension.unregister)
    _started["operators"] = loaded
    from . import device

    torch.utils.rename_privateuse1_backend("lupine")
    torch._register_device_module("lupine", device)
    torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)
    # Inference with a padding mask would use nested tensors, which stay on the
    # operators' side.
    torch.backends.mha.set_fastpath_enabled(False)

"""torch.lupine, as torch.cuda is for CUDA: one GPU, on its default stream."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from . import _extension, _started, is_started


def _operators():
    if not is_started():
        raise RuntimeError("Lupine is not connected")
    return _started["operators"]


def _index(device: Any) -> int:
    if device is None:
        return current_device()
    if not isinstance(device, int):
        device = torch.device(device)
        if device.type != "lupine":
            raise ValueError(f"expected a lupine device, got {device}")
        device = current_device() if device.index is None else device.index
    if device != 0:
        raise ValueError("Lupine supports device 0")
    return device


def is_available():
    return is_started()


is_initialized = is_available


def init():
    _operators()


_lazy_init = init


def _is_in_bad_fork():
    return False


def device_count():
    return _extension().device_count() if is_started() else 0


def current_device():
    return _extension().current_device()


def set_device(device):
    _extension().set_device(_index(device))


def _exchange_device(index):
    return _extension().exchange_device(index)


_maybe_exchange_device = _exchange_device


class device:
    def __init__(self, value):
        self.index = _index(value)

    def __enter__(self):
        self.previous = _exchange_device(self.index)
        return self

    def __exit__(self, *args):
        _exchange_device(self.previous)


class _DeviceProperties(NamedTuple):
    name: str
    major: int
    minor: int
    multi_processor_count: int
    total_memory: int


def get_device_properties(device=None):
    _index(device)
    return _DeviceProperties(*_operators().device)


def get_device_name(device=None):
    return get_device_properties(device).name


def get_device_capability(device=None):
    properties = get_device_properties(device)
    return properties.major, properties.minor


def mem_get_info(device=None):
    return _operators().free_memory(), get_device_properties(device).total_memory


def _memory(device):
    _index(device)
    return _operators().memory()


def memory_allocated(device=None):
    return _memory(device)[0]


def max_memory_allocated(device=None):
    return _memory(device)[1]


def memory_reserved(device=None):
    return _memory(device)[2]


def max_memory_reserved(device=None):
    return _memory(device)[3]


def reset_peak_memory_stats(device=None):
    _index(device)
    _operators().reset_peak_memory()


def empty_cache():
    _operators().empty_cache()


def synchronize(device=None):
    _index(device)
    _operators().synchronize()


def get_amp_supported_dtype():
    return [torch.float16, torch.bfloat16]


def is_bf16_supported():
    return True


def _generator(device=None):
    return torch._C._accelerator_getDefaultGenerator(_index(device))


def manual_seed(seed):
    _generator().manual_seed(int(seed))


manual_seed_all = manual_seed


def initial_seed():
    return _generator().initial_seed()


def get_rng_state(device="lupine"):
    return _generator(device).get_state()


def set_rng_state(new_state, device="lupine"):
    _generator(device).set_state(new_state)


class Stream:
    def __init__(self, device=None, priority=0, **kwargs):
        index = _index(device)
        if priority != 0 or kwargs:
            raise NotImplementedError("Lupine uses one default stream")
        self.device = torch.device("lupine", index)
        self.device_index = index
        self.device_type = torch._C._get_privateuse1_backend_name()
        self.stream_id = 0
        self.cuda_stream = 0

    def synchronize(self):
        synchronize(self.device)

    def query(self):
        self.synchronize()
        return True

    def wait_stream(self, stream):
        stream.synchronize()

    def wait_event(self, event):
        event.synchronize()


current_stream = default_stream = Stream

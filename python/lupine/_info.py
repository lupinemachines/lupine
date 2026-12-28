"""Native C ABI bindings and immutable dataclasses for LUPINE session topology."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

SESSION_INFO_ABI_VERSION_1 = 1

# Mirrors enum lupine_session_info_flags_v1 in client_api.h.
SESSION_INFO_DEFAULT = 0
SESSION_INFO_NO_CONNECT = 1 << 0

# Mirrors enum lupine_capability_flags_v1 in client_api.h.
CAP_TLS = 1 << 0
CAP_ZSTD = 1 << 1
CAP_IDENTITY_ENCODING = 1 << 2
CAP_VA_ARENA = 1 << 3
CAP_CONCURRENT_MANAGED_ACCESS = 1 << 4
CAP_SHM_LANES = 1 << 5
CAP_SHARED_HOST_MEMORY = 1 << 6
CAP_BULK_LANES = 1 << 7
CAP_RAW_BULK = 1 << 8
CAP_TUNNELED_BULK = 1 << 9
CAP_CHECKPOINT_HANDOFF = 1 << 10

_LOCALITY_NAMES: dict[int, str] = {
    0: "unknown",
    1: "local",
    2: "same_host",
    3: "remote",
}

_HEALTH_NAMES: dict[int, str] = {
    0: "unknown",
    1: "healthy",
    2: "degraded",
    3: "draining",
    4: "disconnected",
}

_DRAIN_NAMES: dict[int, str] = {
    0: "none",
    1: "draining",
    2: "closed",
}


class _ServerInfoV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("label", ctypes.c_char_p),
        ("host", ctypes.c_char_p),
        ("port", ctypes.c_uint16),
        ("connected", ctypes.c_uint8),
        ("tls_enabled", ctypes.c_uint8),
        ("locality", ctypes.c_uint32),
        ("tls_version", ctypes.c_char_p),
        ("protocol", ctypes.c_char_p),
        ("content_encoding", ctypes.c_char_p),
        ("backend_version", ctypes.c_char_p),
        ("driver_version", ctypes.c_int32),
        ("http_status", ctypes.c_int32),
        ("health", ctypes.c_uint32),
        ("drain_state", ctypes.c_uint32),
        ("device_count", ctypes.c_uint32),
        ("bulk_lane_count", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint64),
        ("va_arena_bytes", ctypes.c_uint64),
    ]


class _DeviceInfoV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("virtual_index", ctypes.c_uint32),
        ("server_index", ctypes.c_int32),
        ("backend_device_index", ctypes.c_int32),
        ("locality", ctypes.c_uint32),
        ("compute_capability_major", ctypes.c_int32),
        ("compute_capability_minor", ctypes.c_int32),
        ("reserved0", ctypes.c_uint32),
        ("total_memory_bytes", ctypes.c_uint64),
        ("name", ctypes.c_char_p),
        ("uuid", ctypes.c_char_p),
        ("pci_bus_id", ctypes.c_char_p),
        ("server_label", ctypes.c_char_p),
    ]


class _SessionInfoV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("captured_at_unix_ms", ctypes.c_int64),
        ("health", ctypes.c_uint32),
        ("local_cuda_available", ctypes.c_uint8),
        ("visible_devices_filtered", ctypes.c_uint8),
        ("devices_span_routes", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("snapshot_semantics", ctypes.c_char_p),
        ("server_count", ctypes.c_uint32),
        ("device_count", ctypes.c_uint32),
        ("servers", ctypes.POINTER(_ServerInfoV1)),
        ("devices", ctypes.POINTER(_DeviceInfoV1)),
    ]


@dataclass(frozen=True)
class NegotiatedCapabilities:
    """Negotiated protocol capabilities for a single LUPINE server connection."""

    tls: bool = False
    zstd: bool = False
    identity_encoding: bool = False
    va_arena: bool = False
    concurrent_managed_access: bool = False
    shm_lanes: bool = False
    shared_host_memory: bool = False
    bulk_lanes: bool = False
    raw_bulk: bool = False
    tunneled_bulk: bool = False
    checkpoint_handoff: bool = False
    flags: int = 0

    @classmethod
    def from_flags(cls, flags: int) -> NegotiatedCapabilities:
        return cls(
            tls=bool(flags & CAP_TLS),
            zstd=bool(flags & CAP_ZSTD),
            identity_encoding=bool(flags & CAP_IDENTITY_ENCODING),
            va_arena=bool(flags & CAP_VA_ARENA),
            concurrent_managed_access=bool(flags & CAP_CONCURRENT_MANAGED_ACCESS),
            shm_lanes=bool(flags & CAP_SHM_LANES),
            shared_host_memory=bool(flags & CAP_SHARED_HOST_MEMORY),
            bulk_lanes=bool(flags & CAP_BULK_LANES),
            raw_bulk=bool(flags & CAP_RAW_BULK),
            tunneled_bulk=bool(flags & CAP_TUNNELED_BULK),
            checkpoint_handoff=bool(flags & CAP_CHECKPOINT_HANDOFF),
            flags=int(flags),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tls": self.tls,
            "zstd": self.zstd,
            "identity_encoding": self.identity_encoding,
            "va_arena": self.va_arena,
            "concurrent_managed_access": self.concurrent_managed_access,
            "shm_lanes": self.shm_lanes,
            "shared_host_memory": self.shared_host_memory,
            "bulk_lanes": self.bulk_lanes,
            "raw_bulk": self.raw_bulk,
            "tunneled_bulk": self.tunneled_bulk,
            "checkpoint_handoff": self.checkpoint_handoff,
            "flags": self.flags,
        }


@dataclass(frozen=True)
class ServerInfo:
    """Sanitized identity, negotiated capabilities, and health for one server."""

    index: int
    label: str
    host: str
    port: int
    connected: bool
    tls_enabled: bool
    tls_version: str | None
    protocol: str
    content_encoding: str
    backend_version: str | None
    driver_version: int | None
    http_status: int | None
    locality: str
    health: str
    drain_state: str
    device_count: int
    bulk_lane_count: int
    va_arena_bytes: int
    capabilities: NegotiatedCapabilities

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "host": self.host,
            "port": self.port,
            "connected": self.connected,
            "tls_enabled": self.tls_enabled,
            "tls_version": self.tls_version,
            "protocol": self.protocol,
            "content_encoding": self.content_encoding,
            "backend_version": self.backend_version,
            "driver_version": self.driver_version,
            "http_status": self.http_status,
            "locality": self.locality,
            "health": self.health,
            "drain_state": self.drain_state,
            "device_count": self.device_count,
            "bulk_lane_count": self.bulk_lane_count,
            "va_arena_bytes": self.va_arena_bytes,
            "capabilities": self.capabilities.to_dict(),
        }


@dataclass(frozen=True)
class DeviceInfo:
    """Virtual GPU entry matching CUDA and NVML device enumeration."""

    virtual_index: int
    server_index: int | None
    backend_device_index: int
    locality: str
    name: str
    uuid: str
    pci_bus_id: str | None
    total_memory_bytes: int
    compute_capability: tuple[int, int] | None
    server_label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "virtual_index": self.virtual_index,
            "server_index": self.server_index,
            "backend_device_index": self.backend_device_index,
            "locality": self.locality,
            "name": self.name,
            "uuid": self.uuid,
            "pci_bus_id": self.pci_bus_id,
            "total_memory_bytes": self.total_memory_bytes,
            "compute_capability": (
                list(self.compute_capability)
                if self.compute_capability is not None
                else None
            ),
            "server_label": self.server_label,
        }


@dataclass(frozen=True)
class SessionInfo:
    """Point-in-time snapshot of LUPINE session topology, capabilities, and health.

    Each call to :meth:`lupine.Session.info` or :func:`lupine.info` captures a
    fresh, immutable snapshot. Call ``info()`` again after a reconnect, drain,
    or topology change and compare :attr:`generation` to observe updates.
    """

    abi_version: int
    generation: int
    captured_at_unix_ms: int
    snapshot_semantics: str
    health: str
    local_cuda_available: bool
    visible_devices_filtered: bool
    devices_span_routes: bool
    servers: tuple[ServerInfo, ...]
    devices: tuple[DeviceInfo, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "abi_version": self.abi_version,
            "generation": self.generation,
            "captured_at_unix_ms": self.captured_at_unix_ms,
            "snapshot_semantics": self.snapshot_semantics,
            "health": self.health,
            "local_cuda_available": self.local_cuda_available,
            "visible_devices_filtered": self.visible_devices_filtered,
            "devices_span_routes": self.devices_span_routes,
            "servers": [server.to_dict() for server in self.servers],
            "devices": [device.to_dict() for device in self.devices],
        }


def _decode(raw: bytes | None) -> str:
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def _decode_opt(raw: bytes | None) -> str | None:
    text = _decode(raw)
    return text or None


def _parse_server(raw: _ServerInfoV1) -> ServerInfo:
    return ServerInfo(
        index=int(raw.index),
        label=_decode(raw.label),
        host=_decode(raw.host),
        port=int(raw.port),
        connected=bool(raw.connected),
        tls_enabled=bool(raw.tls_enabled),
        tls_version=_decode_opt(raw.tls_version),
        protocol=_decode(raw.protocol),
        content_encoding=_decode(raw.content_encoding),
        backend_version=_decode_opt(raw.backend_version),
        driver_version=int(raw.driver_version) if raw.driver_version > 0 else None,
        http_status=int(raw.http_status) if raw.http_status > 0 else None,
        locality=_LOCALITY_NAMES.get(int(raw.locality), "unknown"),
        health=_HEALTH_NAMES.get(int(raw.health), "unknown"),
        drain_state=_DRAIN_NAMES.get(int(raw.drain_state), "none"),
        device_count=int(raw.device_count),
        bulk_lane_count=int(raw.bulk_lane_count),
        va_arena_bytes=int(raw.va_arena_bytes),
        capabilities=NegotiatedCapabilities.from_flags(int(raw.capabilities)),
    )


def _parse_device(raw: _DeviceInfoV1) -> DeviceInfo:
    major = int(raw.compute_capability_major)
    minor = int(raw.compute_capability_minor)
    cc = (major, minor) if major > 0 else None
    return DeviceInfo(
        virtual_index=int(raw.virtual_index),
        server_index=None if int(raw.server_index) < 0 else int(raw.server_index),
        backend_device_index=int(raw.backend_device_index),
        locality=_LOCALITY_NAMES.get(int(raw.locality), "unknown"),
        name=_decode(raw.name),
        uuid=_decode(raw.uuid),
        pci_bus_id=_decode_opt(raw.pci_bus_id),
        total_memory_bytes=int(raw.total_memory_bytes),
        compute_capability=cc,
        server_label=_decode(raw.server_label),
    )


def _iter_struct_array(ptr: Any, count: int, struct_type: type[ctypes.Structure], label: str) -> list[Any]:
    from . import LupineError

    if not count or not ptr:
        return []
    base = ctypes.cast(ptr, ctypes.c_void_p).value
    if not base:
        return []
    min_size = ctypes.sizeof(struct_type)
    first = struct_type.from_address(base)
    stride = int(first.struct_size)
    if stride < min_size:
        raise LupineError(f"Native {label} struct too small ({stride} bytes)")
    entries = []
    for i in range(int(count)):
        entry = struct_type.from_address(base + i * stride)
        if int(entry.struct_size) != stride:
            raise LupineError(
                f"Inconsistent native {label} struct stride ({entry.struct_size} != {stride})"
            )
        entries.append(entry)
    return entries


def _parse_session(raw: _SessionInfoV1) -> SessionInfo:
    from . import LupineError

    if int(raw.abi_version) != SESSION_INFO_ABI_VERSION_1:
        raise LupineError(
            f"Unsupported native session info ABI version: {raw.abi_version}"
        )
    if int(raw.struct_size) < ctypes.sizeof(_SessionInfoV1):
        raise LupineError(
            f"Native session info struct too small ({raw.struct_size} bytes)"
        )

    servers = [
        _parse_server(entry)
        for entry in _iter_struct_array(
            raw.servers, int(raw.server_count), _ServerInfoV1, "server info"
        )
    ]
    devices = [
        _parse_device(entry)
        for entry in _iter_struct_array(
            raw.devices, int(raw.device_count), _DeviceInfoV1, "device info"
        )
    ]

    return SessionInfo(
        abi_version=int(raw.abi_version),
        generation=int(raw.generation),
        captured_at_unix_ms=int(raw.captured_at_unix_ms),
        snapshot_semantics=_decode(raw.snapshot_semantics) or "point_in_time_snapshot",
        health=_HEALTH_NAMES.get(int(raw.health), "unknown"),
        local_cuda_available=bool(raw.local_cuda_available),
        visible_devices_filtered=bool(raw.visible_devices_filtered),
        devices_span_routes=bool(raw.devices_span_routes),
        servers=tuple(servers),
        devices=tuple(devices),
    )


def _bind_api(handle: Any) -> tuple[Any, Any]:
    from . import LupineError

    capture_fn = getattr(handle, "lupine_session_info_capture_v1", None)
    free_fn = getattr(handle, "lupine_session_info_free_v1", None)
    if capture_fn is None or free_fn is None:
        raise LupineError(
            "Loaded LUPINE native client does not export "
            "lupine_session_info_capture_v1 / lupine_session_info_free_v1."
        )
    capture_fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.POINTER(_SessionInfoV1))]
    capture_fn.restype = ctypes.c_int
    free_fn.argtypes = [ctypes.POINTER(_SessionInfoV1)]
    free_fn.restype = None
    return capture_fn, free_fn


def capture(*, connect: bool = True, handle: Any | None = None) -> SessionInfo:
    """Capture a point-in-time session info snapshot from the native client."""

    from . import LupineError, _native

    driver = handle if handle is not None else _native.driver_handle()
    if driver is None:
        raise LupineError(
            "LUPINE native CUDA client is not loaded; call lupine.connect(...) "
            "or lupine.load_native() first."
        )
    capture_fn, free_fn = _bind_api(driver)
    flags = SESSION_INFO_DEFAULT if connect else SESSION_INFO_NO_CONNECT
    out_ptr = ctypes.POINTER(_SessionInfoV1)()
    rc = int(capture_fn(flags, ctypes.byref(out_ptr)))
    if rc != 0 or not out_ptr:
        raise LupineError(f"lupine_session_info_capture_v1 failed with error {rc}")
    try:
        return _parse_session(out_ptr.contents)
    finally:
        free_fn(out_ptr)

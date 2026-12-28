"""Mocked unit tests for Session.info(), lupine.info(), and the C ABI bridge."""

from __future__ import annotations

import builtins
import ctypes
from dataclasses import FrozenInstanceError
import json

import pytest

from lupine import (
    DeviceInfo,
    LupineError,
    NegotiatedCapabilities,
    ServerInfo,
    Session,
    SessionInfo,
    _info,
    _native,
    connect,
    info as lupine_info,
)


class _FakeNativeClient:
    """In-memory mock exporting lupine_session_info_capture_v1 / free_v1."""

    def __init__(self, snapshots: list[_info._SessionInfoV1], *, rc: int = 0):
        self._snapshots = list(snapshots)
        self._index = 0
        self._rc = rc
        self.capture_flags: list[int] = []
        self.freed_pointers: list[int] = []

        @ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_info._SessionInfoV1)),
        )
        def _capture(flags: int, out_ptr: ctypes.POINTER(ctypes.POINTER(_info._SessionInfoV1))) -> int:
            self.capture_flags.append(int(flags))
            if self._rc != 0:
                return self._rc
            idx = min(self._index, len(self._snapshots) - 1)
            self._index += 1
            out_ptr[0] = ctypes.pointer(self._snapshots[idx])
            return 0

        @ctypes.CFUNCTYPE(None, ctypes.POINTER(_info._SessionInfoV1))
        def _free(ptr: ctypes.POINTER(_info._SessionInfoV1)) -> None:
            self.freed_pointers.append(ctypes.addressof(ptr.contents))

        # Keep callback references alive.
        self._capture_cb = _capture
        self._free_cb = _free
        self.lupine_session_info_capture_v1 = _capture
        self.lupine_session_info_free_v1 = _free


def _build_snapshot(
    *,
    abi_version: int = _info.SESSION_INFO_ABI_VERSION_1,
    struct_size: int | None = None,
    generation: int = 7,
    captured_at_unix_ms: int = 1766900000123,
    health: int = 1,
    local_cuda_available: bool = False,
    visible_devices_filtered: bool = False,
    devices_span_routes: bool = True,
    servers: list[_info._ServerInfoV1] | None = None,
    devices: list[_info._DeviceInfoV1] | None = None,
) -> tuple[_info._SessionInfoV1, list[object]]:
    """Allocate a _SessionInfoV1 backed by live ctypes arrays (returned for GC retention)."""
    keepalive: list[object] = []
    srv_list = servers or []
    dev_list = devices or []

    srv_arr = (_info._ServerInfoV1 * len(srv_list))(*srv_list) if srv_list else None
    dev_arr = (_info._DeviceInfoV1 * len(dev_list))(*dev_list) if dev_list else None
    if srv_arr is not None:
        keepalive.append(srv_arr)
    if dev_arr is not None:
        keepalive.append(dev_arr)

    snap = _info._SessionInfoV1(
        struct_size=(
            ctypes.sizeof(_info._SessionInfoV1) if struct_size is None else struct_size
        ),
        abi_version=abi_version,
        generation=generation,
        captured_at_unix_ms=captured_at_unix_ms,
        health=health,
        local_cuda_available=1 if local_cuda_available else 0,
        visible_devices_filtered=1 if visible_devices_filtered else 0,
        devices_span_routes=1 if devices_span_routes else 0,
        reserved0=0,
        snapshot_semantics=b"point_in_time_snapshot",
        server_count=len(srv_list),
        device_count=len(dev_list),
        servers=srv_arr,
        devices=dev_arr,
    )
    keepalive.append(snap)
    return snap, keepalive


def _make_server(
    *,
    index: int,
    label: bytes,
    host: bytes,
    port: int,
    connected: bool = True,
    tls_enabled: bool = False,
    tls_version: bytes = b"",
    protocol: bytes = b"http2",
    content_encoding: bytes = b"zstd",
    backend_version: bytes = b"13.0",
    driver_version: int = 13000,
    http_status: int = 200,
    locality: int = 3,
    health: int = 1,
    drain_state: int = 0,
    device_count: int = 1,
    bulk_lane_count: int = 0,
    capabilities: int = _info.CAP_ZSTD | _info.CAP_CHECKPOINT_HANDOFF,
    va_arena_bytes: int = 0,
) -> _info._ServerInfoV1:
    return _info._ServerInfoV1(
        struct_size=ctypes.sizeof(_info._ServerInfoV1),
        index=index,
        label=label,
        host=host,
        port=port,
        connected=1 if connected else 0,
        tls_enabled=1 if tls_enabled else 0,
        locality=locality,
        tls_version=tls_version,
        protocol=protocol,
        content_encoding=content_encoding,
        backend_version=backend_version,
        driver_version=driver_version,
        http_status=http_status,
        health=health,
        drain_state=drain_state,
        device_count=device_count,
        bulk_lane_count=bulk_lane_count,
        capabilities=capabilities,
        va_arena_bytes=va_arena_bytes,
    )


def _make_device(
    *,
    virtual_index: int,
    server_index: int,
    backend_device_index: int,
    locality: int,
    name: bytes,
    uuid: bytes,
    pci_bus_id: bytes,
    total_memory_bytes: int,
    cc_major: int,
    cc_minor: int,
    server_label: bytes,
) -> _info._DeviceInfoV1:
    return _info._DeviceInfoV1(
        struct_size=ctypes.sizeof(_info._DeviceInfoV1),
        virtual_index=virtual_index,
        server_index=server_index,
        backend_device_index=backend_device_index,
        locality=locality,
        compute_capability_major=cc_major,
        compute_capability_minor=cc_minor,
        reserved0=0,
        total_memory_bytes=total_memory_bytes,
        name=name,
        uuid=uuid,
        pci_bus_id=pci_bus_id,
        server_label=server_label,
    )


def test_session_info_multi_server_model_and_no_torch_dependency(monkeypatch):
    srv0 = _make_server(
        index=0,
        label=b"gpu-a:15400",
        host=b"gpu-a",
        port=15400,
        tls_enabled=True,
        tls_version=b"TLSv1.3",
        protocol=b"http2",
        content_encoding=b"zstd",
        backend_version=b"13.0",
        driver_version=13000,
        locality=3,
        health=1,
        drain_state=0,
        device_count=1,
        bulk_lane_count=4,
        capabilities=(
            _info.CAP_TLS
            | _info.CAP_ZSTD
            | _info.CAP_VA_ARENA
            | _info.CAP_BULK_LANES
            | _info.CAP_TUNNELED_BULK
            | _info.CAP_CHECKPOINT_HANDOFF
        ),
        va_arena_bytes=1 << 40,
    )
    srv1 = _make_server(
        index=1,
        label=b"127.0.0.1:15401",
        host=b"127.0.0.1",
        port=15401,
        tls_enabled=False,
        protocol=b"shm+http2",
        content_encoding=b"identity",
        backend_version=b"12.8",
        driver_version=12080,
        locality=2,
        health=1,
        drain_state=0,
        device_count=1,
        bulk_lane_count=16,
        capabilities=(
            _info.CAP_IDENTITY_ENCODING
            | _info.CAP_SHM_LANES
            | _info.CAP_SHARED_HOST_MEMORY
            | _info.CAP_BULK_LANES
            | _info.CAP_RAW_BULK
            | _info.CAP_CHECKPOINT_HANDOFF
        ),
    )
    dev0 = _make_device(
        virtual_index=0,
        server_index=-1,
        backend_device_index=0,
        locality=1,
        name=b"NVIDIA Local GPU",
        uuid=b"GPU-00000000-1111-2222-3333-444444444444",
        pci_bus_id=b"0000:00:01.0",
        total_memory_bytes=12 * 1024**3,
        cc_major=8,
        cc_minor=6,
        server_label=b"local",
    )
    dev1 = _make_device(
        virtual_index=1,
        server_index=0,
        backend_device_index=0,
        locality=3,
        name=b"NVIDIA GeForce RTX 2070 SUPER",
        uuid=b"GPU-74bdd3d3-3f40-9c98-0019-a36a16f7243d",
        pci_bus_id=b"0000:01:00.0",
        total_memory_bytes=8 * 1024**3,
        cc_major=7,
        cc_minor=5,
        server_label=b"gpu-a:15400",
    )
    dev2 = _make_device(
        virtual_index=2,
        server_index=1,
        backend_device_index=0,
        locality=2,
        name=b"NVIDIA GeForce RTX 4090",
        uuid=b"GPU-14ab7d48-3479-e25f-fdac-25ca1ce330ff",
        pci_bus_id=b"0000:02:00.0",
        total_memory_bytes=24 * 1024**3,
        cc_major=8,
        cc_minor=9,
        server_label=b"127.0.0.1:15401",
    )
    snap_raw, _keep = _build_snapshot(
        generation=42,
        local_cuda_available=True,
        devices_span_routes=True,
        servers=[srv0, srv1],
        devices=[dev0, dev1, dev2],
    )
    fake = _FakeNativeClient([snap_raw])

    # Prove Session.info() never imports torch.
    real_import = builtins.__import__

    def _forbid_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("Session.info() must not import torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_torch)
    monkeypatch.delenv("LUPINE_SERVER", raising=False)
    monkeypatch.setattr(_native, "load", lambda missing_ok=True: {"libcuda.so.1": "mock"})
    monkeypatch.setattr(_native, "driver_handle", lambda: fake)

    with connect(host=["gpu-a:15400", "127.0.0.1:15401"]) as session:
        result = session.info()

    assert isinstance(result, SessionInfo)
    assert result.abi_version == 1
    assert result.generation == 42
    assert result.snapshot_semantics == "point_in_time_snapshot"
    assert result.health == "healthy"
    assert result.local_cuda_available is True
    assert result.devices_span_routes is True
    assert fake.capture_flags == [_info.SESSION_INFO_DEFAULT]
    assert len(fake.freed_pointers) == 1

    assert len(result.servers) == 2
    s0, s1 = result.servers
    assert isinstance(s0, ServerInfo)
    assert s0.label == "gpu-a:15400"
    assert s0.tls_enabled is True
    assert s0.tls_version == "TLSv1.3"
    assert s0.locality == "remote"
    assert s0.capabilities == NegotiatedCapabilities(
        tls=True,
        zstd=True,
        va_arena=True,
        bulk_lanes=True,
        tunneled_bulk=True,
        checkpoint_handoff=True,
        flags=s0.capabilities.flags,
    )
    assert s0.va_arena_bytes == 1 << 40
    assert s1.protocol == "shm+http2"
    assert s1.content_encoding == "identity"
    assert s1.locality == "same_host"
    assert s1.capabilities.shm_lanes is True
    assert s1.capabilities.shared_host_memory is True
    assert s1.capabilities.raw_bulk is True

    assert len(result.devices) == 3
    d0, d1, d2 = result.devices
    assert isinstance(d0, DeviceInfo)
    assert d0.server_index is None and d0.locality == "local"
    assert d1.virtual_index == 1 and d1.server_index == 0 and d1.backend_device_index == 0
    assert d1.uuid == "GPU-74bdd3d3-3f40-9c98-0019-a36a16f7243d"
    assert d1.compute_capability == (7, 5)
    assert d2.virtual_index == 2 and d2.server_index == 1 and d2.locality == "same_host"
    assert d2.compute_capability == (8, 9)

    # JSON-serializable dict representation with no secret fields.
    payload = result.to_dict()
    encoded = json.dumps(payload)
    for forbidden in ("bulk_token", "bulk_tunnel", "shared_host_path", "workload_id", "va_base"):
        assert forbidden not in encoded


def test_snapshot_immutability_and_reconnect_updates(monkeypatch):
    s_healthy = _make_server(index=0, label=b"gpu:15400", host=b"gpu", port=15400, health=1, drain_state=0)
    s_draining = _make_server(index=0, label=b"gpu:15400", host=b"gpu", port=15400, health=3, drain_state=1)
    s_disconnected = _make_server(
        index=0,
        label=b"gpu:15400",
        host=b"gpu",
        port=15400,
        connected=False,
        health=4,
        drain_state=2,
    )
    snap1, k1 = _build_snapshot(generation=1, health=1, servers=[s_healthy])
    snap2, k2 = _build_snapshot(generation=2, health=3, servers=[s_draining])
    snap3, k3 = _build_snapshot(generation=3, health=4, servers=[s_disconnected])
    _ = (k1, k2, k3)

    fake = _FakeNativeClient([snap1, snap2, snap3])
    monkeypatch.setattr(_native, "driver_handle", lambda: fake)

    first = lupine_info()
    second = lupine_info(connect=False)
    third = lupine_info(connect=False)

    assert fake.capture_flags == [
        _info.SESSION_INFO_DEFAULT,
        _info.SESSION_INFO_NO_CONNECT,
        _info.SESSION_INFO_NO_CONNECT,
    ]
    assert len(fake.freed_pointers) == 3

    assert (first.generation, first.health, first.servers[0].drain_state) == (1, "healthy", "none")
    assert (second.generation, second.health, second.servers[0].drain_state) == (2, "draining", "draining")
    assert (third.generation, third.health, third.servers[0].connected, third.servers[0].drain_state) == (
        3,
        "disconnected",
        False,
        "closed",
    )

    with pytest.raises(FrozenInstanceError):
        first.health = "draining"  # type: ignore[misc]


def test_session_info_requires_active_session(monkeypatch):
    monkeypatch.setattr(_native, "_loaded", {})
    monkeypatch.setattr(_native, "_handles", {})
    inactive = Session(servers=("gpu:14833",))
    with pytest.raises(LupineError, match="not active"):
        inactive.info()


def test_info_errors_and_cleanup_on_abi_mismatch(monkeypatch):
    bad_snap, _keep = _build_snapshot(abi_version=99)
    fake = _FakeNativeClient([bad_snap])
    monkeypatch.setattr(_native, "driver_handle", lambda: fake)

    with pytest.raises(LupineError, match="Unsupported native session info ABI version"):
        lupine_info()
    # Native snapshot must still be freed when parsing fails.
    assert len(fake.freed_pointers) == 1

    failing = _FakeNativeClient([], rc=-22)
    monkeypatch.setattr(_native, "driver_handle", lambda: failing)
    with pytest.raises(LupineError, match="failed with error -22"):
        lupine_info()

    monkeypatch.setattr(_native, "driver_handle", lambda: None)
    monkeypatch.setattr(_native, "load", lambda missing_ok=True: {})
    with pytest.raises(LupineError, match="not loaded"):
        lupine_info()


def test_missing_symbols_raise_clear_error(monkeypatch):
    monkeypatch.setattr(_native, "driver_handle", object)
    with pytest.raises(LupineError, match="does not export"):
        lupine_info()


def test_stride_aware_array_parsing(monkeypatch):
    """Forward-compatible structs larger than v1 advance by struct_size."""

    class _PaddedServerV1(ctypes.Structure):
        _fields_ = [*_info._ServerInfoV1._fields_, ("future_u64", ctypes.c_uint64)]

    padded_size = ctypes.sizeof(_PaddedServerV1)
    assert padded_size > ctypes.sizeof(_info._ServerInfoV1)

    arr = (_PaddedServerV1 * 2)(
        _PaddedServerV1(
            struct_size=padded_size,
            index=0,
            label=b"srv-a:15400",
            host=b"srv-a",
            port=15400,
            connected=1,
            locality=3,
            protocol=b"http2",
            content_encoding=b"zstd",
            health=1,
            future_u64=0xDEADBEEF,
        ),
        _PaddedServerV1(
            struct_size=padded_size,
            index=1,
            label=b"srv-b:15401",
            host=b"srv-b",
            port=15401,
            connected=1,
            locality=3,
            protocol=b"http2",
            content_encoding=b"zstd",
            health=1,
            future_u64=0xCAFEBABE,
        ),
    )
    snap = _info._SessionInfoV1(
        struct_size=ctypes.sizeof(_info._SessionInfoV1),
        abi_version=_info.SESSION_INFO_ABI_VERSION_1,
        generation=5,
        captured_at_unix_ms=1766900000000,
        health=1,
        snapshot_semantics=b"point_in_time_snapshot",
        server_count=2,
        device_count=0,
        servers=ctypes.cast(arr, ctypes.POINTER(_info._ServerInfoV1)),
        devices=None,
    )
    fake = _FakeNativeClient([snap])
    monkeypatch.setattr(_native, "driver_handle", lambda: fake)

    parsed = lupine_info(connect=False)
    assert [s.label for s in parsed.servers] == ["srv-a:15400", "srv-b:15401"]
    assert [s.port for s in parsed.servers] == [15400, 15401]

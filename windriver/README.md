# Lupine Windows System-Wide CUDA Driver (`windriver/`)

`windriver/` implements the installed, system-wide CUDA-only Windows client for
Lupine (`#744`, `#909`, `#911`, `#915`). Unmodified Windows CUDA applications
(Driver API, Runtime API, and Python CUDA workloads) load Lupine's `nvcuda.dll`
(and optional `nvml.dll`) directly from `System32`, discover remote GPUs on a
Linux Lupine server, and execute CUDA kernels without a launcher or per-app DLL
copying.

> **Scope:** CUDA compute only. WDDM/DXGI/DirectX/display acceleration is out of scope.

## Architecture

1. **System-Wide CUDA Client & Persistent Config (`#909`)**
   - Ships statically linked `nvcuda.dll` and `nvml.dll` with PE `VS_VERSION_INFO`
     metadata (`CompanyName = "Lupine Machines"`, `ProductName = "Lupine Virtual CUDA Driver"`).
   - Reads persistent Windows Registry configuration (`HKLM\SOFTWARE\Lupine\WinDriver`
     / `HKCU\SOFTWARE\Lupine\WinDriver`) lazily outside `DllMain` loader lock
     during `cuInit` / `nvmlInit` / transport open (`transport.cpp`).
   - Synthesizes a stable UUID-derived LUID in `cuDeviceGetLuid` on Windows only
     when the remote Linux server returns `CUDA_ERROR_NOT_SUPPORTED` (enabling
     stock `cudart64_12.dll` initialization).
   - Package manifests (`manifest.json`) are SHA-256 verified during staging and
     activation with strict fixed role-to-filename allowlists (per PR `#1187`,
     clients ship directly in versioned packages rather than server-served bundles).

2. **Windows Compute-Device Integration (`#911`)**
   - Uses Microsoft's user-mode **Software Device API (`SwDeviceCreate` /
     `CfgMgr32`)** hosted by `lupine-windriver-svc.exe` (`LupineWinDriverSvc`)
     under Windows' built-in `ComputeAccelerator` class — **no kernel driver
     (`.sys`) required**.
   - Exposes deterministic instance IDs (`SWD\LupineCompute\LupineRemoteCuda_<hash>`),
     bounded cancellable reachability probes, and distinct `AdminEnabled` vs
     `PnpDisabled` state synchronized to `#909`'s connection policy.

3. **Installer, Transactional Upgrade/Rollback & Uninstall (`#915`)**
   - Native CLI (`lupine-windriver.exe`), PowerShell installer
     (`windriver/installer/Install-LupineWinDriver.ps1`), and packager
     (`windriver/installer/Build-WinDriverPackage.ps1`).
   - Stores staging, backups, transaction journals, and SHA-256 ownership
     records in admin-owned `%ProgramFiles%\Lupine\WinDriver\state` with
     fail-closed protected ACLs and reparse-point checks.
   - Verifies exact placed SHA-256 hashes before mutating or removing any shared
     system DLL on upgrade, rollback, or uninstall — never overwriting or
     deleting a subsequently installed NVIDIA or third-party `nvcuda.dll`.

## Supported Matrix

| Component | Baseline | Notes |
| --- | --- | --- |
| Windows OS | Windows 10 1809+ (build >= 17763), Windows 11, Server 2019/2022/2025 | Required for `ComputeAccelerator` and `SwDeviceCreate` |
| Architecture | x64 (`x86_64`), ARM64 (`arm64`) | Must match manifest |
| Server | Linux `lupine_driver_server` | Backwards-compatible wire protocol (PR `#1187`) |
| Workloads | Driver API (`nvcuda.dll`), Runtime API (`cudart64_11*/12*.dll`), Python (`ctypes`, `cuda-python`, PyTorch/CuPy) | Apps bring their own `cudart`/math DLLs |
| Local NVIDIA GPU | Refused by default (`refuse`); supported with `--coexistence side-by-side` | Never overwrites local NVIDIA `nvcuda.dll` |

## Configuration Precedence & Policy

Authoritative config store on Windows is the Registry:
- Machine: `HKLM\SOFTWARE\Lupine\WinDriver` (Admin write, Users read)
- Compute-device policy: `HKLM\SOFTWARE\Lupine\WinDriver\DeviceState` (`AdminEnabled`, `PnpDisabled`)
- User override (optional): `HKCU\SOFTWARE\Lupine\WinDriver` (honored only when machine `Enabled != 0`, device enabled, and `AllowUserOverride != 0`)

Precedence (highest to lowest):
1. Explicit `servers` argument
2. `LUPINE_SERVER` process environment variable (including `LUPINE_SERVER=""` opt-out)
3. User Registry (`HKCU\SOFTWARE\Lupine\WinDriver`)
4. Machine Registry (`HKLM\SOFTWARE\Lupine\WinDriver`)

## Build & Usage (Windows x64)

```powershell
cmake -S . -B build/windriver -G "Visual Studio 17 2022" -A x64 `
  -DLUPINE_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
cmake --build build/windriver --config Release --parallel `
  --target lupine_cuda_client lupine_nvml lupine_windriver lupine_windriver_svc test_runtime_api

.\windriver\installer\Build-WinDriverPackage.ps1 -BuildDir build\windriver -OutputDir dist -Version 2.3.8 -Arch x86_64 -CreateZip
.\dist\lupine-windriver-2.3.8-windows-x86_64\Install-LupineWinDriver.ps1 -Server 10.0.0.5:14833
```

Day-2 CLI commands:
```powershell
lupine-windriver configure --server 10.0.0.6:14833
lupine-windriver status
lupine-windriver validate
lupine-windriver device disable | enable | remove
lupine-windriver upgrade --package .\lupine-windriver-2.3.9-windows-x86_64
lupine-windriver rollback
lupine-windriver repair --package .\lupine-windriver-2.3.9-windows-x86_64
lupine-windriver uninstall --purge-config
lupine-windriver diagnostics --out diagnostics.json
```

## Signing

User-mode binaries and scripts (`nvcuda.dll`, `nvml.dll`, `lupine-windriver.exe`,
`lupine-windriver-svc.exe`, `Install-LupineWinDriver.ps1`) use standard
Authenticode SHA-256 signing (`Build-WinDriverPackage.ps1 -SignThumbprint`).
Because `SwDeviceCreate` requires no `.sys` kernel driver, the software device
runs on stock Secure Boot Windows without test-signing mode.

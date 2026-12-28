# Lupine Windows Driver Troubleshooting

Run `lupine-windriver diagnostics --out lupine-diag.json` and check:
1. `installation.shared_system_files` (`lupine-owned`, `nvidia-driver`, `third-party-unknown`, `absent`)
2. `resolved_config` (`decision`, `source`, `server`)
3. `server_probe` (`reachable`, `timed_out`, `elapsed_ms`, `error`)
4. `device` (`admin_enabled`, `pnp_disabled`, `status`, `device_instance_id`, `service_state`)

## Common Issues

- **Coexistence conflict:** A local NVIDIA driver (`nvlddmkm` or NVIDIA `nvcuda.dll`)
  or unknown third-party `nvcuda.dll` is present. Re-run with `-Coexistence side-by-side`
  to install under `%ProgramFiles%\Lupine\WinDriver\bin` without touching `System32`.
- **`cuInit` returns `CUDA_ERROR_NO_DEVICE` (100):** Either no server is configured
  (`lupine-windriver configure --server <host:port>`) or the machine/device policy
  is disabled (`lupine-windriver device enable` or re-enable in Device Manager).
- **`cuInit` returns `CUDA_ERROR_DEVICE_UNAVAILABLE` (46):** The Linux server is
  unreachable or blocked by firewall. Test with `lupine-windriver validate --server <host:port>`.
- **Upgrade reports restart/reboot required:** A running process had `nvcuda.dll`
  mapped. Lupine renamed the old binary aside (`*.lupine.old.<txid>`), scheduled
  `MOVEFILE_DELAY_UNTIL_REBOOT`, and activated the new DLL for new processes.
  Restart listed CUDA apps and reboot when convenient.
- **Uninstall or rollback preserved `System32\nvcuda.dll`:** Another installer
  replaced `nvcuda.dll` after Lupine placed it; Lupine verifies exact SHA-256
  ownership and refuses to delete or overwrite another vendor's DLL.
- **Interrupted install:** Run `lupine-windriver repair --package <dir>` or
  `lupine-windriver rollback` to recover from `%ProgramFiles%\Lupine\WinDriver\state\transaction.json`.

## Known Limits

- CUDA compute only (no WDDM, DirectX, Vulkan, OpenGL, or display output).
- Applications supply their own `cudart64_*.dll` and math libraries (`cublas`, `cudnn`, etc.).
- Mid-session network drops surface transport/device errors without silent kernel replay.
- Multi-process GPU quotas are enforced on the Linux server (`#299`).

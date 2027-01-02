<#
.SYNOPSIS
    Runs end-to-end validation of the Lupine Windows CUDA driver installer,
    coexistence/ownership rules, upgrade/rollback, and real remote CUDA Driver
    API, Runtime API, and Python workloads.

.DESCRIPTION
    Uses an isolated sandbox root under $env:TEMP by default so the host
    machine's real C:\Windows\System32 and any NVIDIA driver are NEVER touched.
    Pass -SystemWide ONLY on a disposable CPU-only test VM.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$BuildDir,
    [Parameter(Mandatory = $true)]
    [string]$Server,
    [string]$PythonExe = "python",
    [string]$CudartDll = "",
    [switch]$SystemWide
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$workRoot = Join-Path $env:TEMP ("lupine-windriver-e2e-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $workRoot | Out-Null

try {
    Write-Host "=== 1. Packaging verified windriver bundles ==="
    $pkgOut = Join-Path $workRoot 'packages'
    & (Join-Path $repoRoot 'windriver\installer\Build-WinDriverPackage.ps1') `
        -BuildDir $BuildDir -OutputDir $pkgOut -Version '2.3.8' -Arch 'x86_64'
    $pkgV1 = Join-Path $pkgOut 'lupine-windriver-2.3.8-windows-x86_64'

    & (Join-Path $repoRoot 'windriver\installer\Build-WinDriverPackage.ps1') `
        -BuildDir $BuildDir -OutputDir $pkgOut -Version '2.3.9' -Arch 'x86_64'
    $pkgV2 = Join-Path $pkgOut 'lupine-windriver-2.3.9-windows-x86_64'

    $cli = Join-Path $pkgV1 'lupine-windriver.exe'

    # Unknown CLI flags must be rejected.
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $cli status --nonexistent-flag *> $null
    $badFlagRc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($badFlagRc -eq 0) { throw "Expected unknown CLI flag to fail" }

    if ($SystemWide) {
        Write-Host "=== 2. Running system-wide install on disposable VM ==="
        & (Join-Path $pkgV1 'Install-LupineWinDriver.ps1') -PackageDir $pkgV1 -Server $Server
        if ($LASTEXITCODE -ne 0) { throw "System-wide install failed" }
        $dllDir = $null
    } else {
        Write-Host "=== 2. Running isolated lifecycle (dry-run, install, upgrade, rollback) ==="
        $sysDir = Join-Path $workRoot 'fake_system32'
        $instDir = Join-Path $workRoot 'fake_programfiles'
        $stateDir = Join-Path $instDir 'state'
        $common = @('--system-dir', $sysDir, '--install-dir', $instDir, '--state-dir', $stateDir)

        # Dry-run must not mutate filesystem.
        & $cli install --package $pkgV1 --server $Server @common --dry-run --skip-device
        if ($LASTEXITCODE -ne 0) { throw "Dry-run install failed" }
        if (Test-Path $stateDir) { throw "Dry-run unexpectedly created state dir" }

        # Install v1, upgrade to v2, rollback to v1.
        & $cli install --package $pkgV1 --server $Server @common --skip-device
        if ($LASTEXITCODE -ne 0) { throw "Isolated install v1 failed" }

        & $cli upgrade --package $pkgV2 @common --skip-device
        if ($LASTEXITCODE -ne 0) { throw "Upgrade to v2 failed" }

        & $cli rollback @common
        if ($LASTEXITCODE -ne 0) { throw "Rollback to v1 failed" }

        $statusJson = (& $cli status @common) | ConvertFrom-Json
        if ($statusJson.installation.package_version -ne '2.3.8') {
            throw "Expected rollback to restore 2.3.8, got $($statusJson.installation.package_version)"
        }
        $dllDir = $sysDir
    }

    Write-Host "=== 3. Validating Driver API (lupine-windriver validate) ==="
    $valArgs = @('validate', '--server', $Server, '--json')
    if ($dllDir) { $valArgs += @('--dll-dir', $dllDir) }
    & $cli @valArgs
    if ($LASTEXITCODE -ne 0) { throw "Driver API validation failed" }

    Write-Host "=== 4. Validating Python CUDA (HKCU Registry, concurrency, policy, NVML) ==="
    $pyArgs = @((Join-Path $repoRoot 'windriver\e2e\test_python_cuda.py'), '--server', $Server)
    if ($dllDir) { $pyArgs += @('--dll-dir', $dllDir) }
    & $PythonExe @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "Python CUDA validation failed" }

    if ($CudartDll -ne "" -and (Test-Path $CudartDll)) {
        $rtExe = Join-Path $BuildDir 'windriver\Release\test_runtime_api.exe'
        if (-not (Test-Path $rtExe)) { $rtExe = Join-Path $BuildDir 'Release\test_runtime_api.exe' }
        if (Test-Path $rtExe) {
            Write-Host "=== 5. Validating CUDA Runtime API (cudart) ==="
            $rtArgs = @('--cudart', $CudartDll)
            if ($dllDir) { $rtArgs += @('--dll-dir', $dllDir) }
            $env:LUPINE_SERVER = $Server
            & $rtExe @rtArgs
            if ($LASTEXITCODE -ne 0) { throw "Runtime API validation failed" }
        }
    }

    if (-not $SystemWide) {
        Write-Host "=== 6. Validating ownership-aware uninstall ==="
        $sysDir = Join-Path $workRoot 'fake_system32'
        $instDir = Join-Path $workRoot 'fake_programfiles'
        $stateDir = Join-Path $instDir 'state'
        $common = @('--system-dir', $sysDir, '--install-dir', $instDir, '--state-dir', $stateDir)
        & $cli uninstall --purge-config @common
        if ($LASTEXITCODE -ne 0) { throw "Isolated uninstall failed" }
        if (Test-Path (Join-Path $sysDir 'nvcuda.dll')) {
            throw "Expected Lupine-owned nvcuda.dll to be removed on clean uninstall"
        }
    }

    Write-Host "=== E2E VALIDATION PASSED ==="
} finally {
    if (Test-Path $workRoot) {
        Remove-Item -Recurse -Force $workRoot -ErrorAction SilentlyContinue
    }
}

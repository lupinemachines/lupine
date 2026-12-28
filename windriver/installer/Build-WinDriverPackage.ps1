<#
.SYNOPSIS
    Stages and packages a SHA-256 manifest-verified Lupine Windows CUDA Driver
    bundle (directory + optional .zip), with optional Authenticode signing.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$BuildDir,
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [string]$Version = "2.3.8",
    [ValidateSet("x86_64", "arm64")]
    [string]$Arch = "x86_64",
    [string]$CudaHeaderVersion = "12.5",
    [string]$NvmlHeaderVersion = "12.5",
    [string]$SignThumbprint = "",
    [string]$TimestampUrl = "http://timestamp.digicert.com",
    [switch]$CreateZip
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$stageName = "lupine-windriver-$Version-windows-$Arch"
$stageDir = Join-Path $OutputDir $stageName

if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

function Find-Artifact([string[]]$Candidates) {
    foreach ($c in $Candidates) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

$nvcuda = Find-Artifact @((Join-Path $BuildDir 'Release\nvcuda.dll'), (Join-Path $BuildDir 'nvcuda.dll'))
$nvml = Find-Artifact @((Join-Path $BuildDir 'Release\nvml.dll'), (Join-Path $BuildDir 'nvml.dll'))
$cli = Find-Artifact @((Join-Path $BuildDir 'windriver\Release\lupine-windriver.exe'), (Join-Path $BuildDir 'Release\lupine-windriver.exe'))
$svc = Find-Artifact @((Join-Path $BuildDir 'windriver\Release\lupine-windriver-svc.exe'), (Join-Path $BuildDir 'Release\lupine-windriver-svc.exe'))

if (-not $nvcuda) { throw "nvcuda.dll not found under $BuildDir" }
if (-not $cli) { throw "lupine-windriver.exe not found under $BuildDir" }

Copy-Item $nvcuda (Join-Path $stageDir 'nvcuda.dll') -Force
if ($nvml) { Copy-Item $nvml (Join-Path $stageDir 'nvml.dll') -Force }
Copy-Item $cli (Join-Path $stageDir 'lupine-windriver.exe') -Force
if ($svc) { Copy-Item $svc (Join-Path $stageDir 'lupine-windriver-svc.exe') -Force }
Copy-Item (Join-Path $repoRoot 'windriver\installer\Install-LupineWinDriver.ps1') (Join-Path $stageDir 'Install-LupineWinDriver.ps1') -Force

if ($SignThumbprint -ne "") {
    $signtool = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if (-not $signtool) { throw "signtool.exe not found in PATH" }
    # Include requires a wildcard path ("\*") in Windows PowerShell.
    $signTargets = @(Get-ChildItem -Path (Join-Path $stageDir '*') -Include '*.dll', '*.exe', '*.ps1' -File)
    if ($signTargets.Count -eq 0) {
        throw "No signable files matched under '$stageDir'"
    }
    foreach ($file in $signTargets) {
        & $signtool.Source sign /sha1 $SignThumbprint /fd SHA256 /tr $TimestampUrl /td SHA256 $file.FullName
        if ($LASTEXITCODE -ne 0) { throw "Authenticode signing failed for $($file.Name)" }
    }
}

& (Join-Path $stageDir 'lupine-windriver.exe') manifest `
    --dir $stageDir `
    --out (Join-Path $stageDir 'manifest.json') `
    --version $Version `
    --arch $Arch `
    --cuda-version $CudaHeaderVersion `
    --nvml-version $NvmlHeaderVersion
if ($LASTEXITCODE -ne 0) { throw "Failed to generate manifest.json" }

if ($CreateZip) {
    $zipPath = Join-Path $OutputDir "$stageName.zip"
    if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
    Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $zipPath -Force
    Write-Host "Created package archive: $zipPath"
} else {
    Write-Host "Staged package directory: $stageDir"
}

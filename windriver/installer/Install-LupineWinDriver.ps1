<#
.SYNOPSIS
    Installs, configures, upgrades, repairs, rolls back, or uninstalls the
    Lupine Windows CUDA Driver (windriver).
#>
[CmdletBinding()]
param(
    [string]$PackageDir = $PSScriptRoot,
    [string]$Server = "",
    [ValidateSet("refuse", "side-by-side")]
    [string]$Coexistence = "refuse",
    [int]$ConnectTimeoutMs = 5000,
    [int]$MaxRetries = 2,
    [int]$ProbeTimeoutMs = 2000,
    [string]$SystemDir = "",
    [string]$StateDir = "",
    [string]$InstallDir = "",
    [switch]$Upgrade,
    [switch]$Repair,
    [switch]$Rollback,
    [switch]$Uninstall,
    [switch]$PurgeConfig,
    [switch]$SkipDevice,
    [switch]$SkipValidate,
    [switch]$DryRun,
    [switch]$Json
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Test-IsAdministrator {
    $principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

$customPaths = ($SystemDir -ne "") -or ($StateDir -ne "") -or ($InstallDir -ne "")
if (-not $DryRun -and -not $customPaths -and -not (Test-IsAdministrator)) {
    throw "System-wide installation requires Administrator privileges. Pass -DryRun or custom -SystemDir/-StateDir/-InstallDir for non-admin testing."
}

$build = [int](Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion').CurrentBuildNumber
if ($build -lt 17763) {
    throw "Unsupported Windows build $build (Windows 10 1809 / build 17763+ required)."
}

$cli = Join-Path $PackageDir 'lupine-windriver.exe'
if (-not (Test-Path $cli)) { $cli = Join-Path $PackageDir 'bin\lupine-windriver.exe' }
if (-not (Test-Path $cli)) { throw "lupine-windriver.exe not found under '$PackageDir'." }

$argsList = New-Object System.Collections.Generic.List[string]
if ($Uninstall) {
    $argsList.Add('uninstall')
    if ($PurgeConfig) { $argsList.Add('--purge-config') }
} elseif ($Rollback) {
    $argsList.Add('rollback')
} elseif ($Repair) {
    $argsList.Add('repair'); $argsList.Add('--package'); $argsList.Add($PackageDir)
} elseif ($Upgrade) {
    $argsList.Add('upgrade'); $argsList.Add('--package'); $argsList.Add($PackageDir)
} else {
    $argsList.Add('install'); $argsList.Add('--package'); $argsList.Add($PackageDir)
    $argsList.Add('--coexistence'); $argsList.Add($Coexistence)
}

if (-not $Uninstall -and -not $Rollback) {
    if ($Server -ne "") { $argsList.Add('--server'); $argsList.Add($Server) }
    if ($PSBoundParameters.ContainsKey('Coexistence') -and ($Upgrade -or $Repair)) {
        $argsList.Add('--coexistence'); $argsList.Add($Coexistence)
    }
    if ($PSBoundParameters.ContainsKey('ConnectTimeoutMs')) { $argsList.Add('--connect-timeout-ms'); $argsList.Add([string]$ConnectTimeoutMs) }
    if ($PSBoundParameters.ContainsKey('MaxRetries')) { $argsList.Add('--max-retries'); $argsList.Add([string]$MaxRetries) }
    if ($PSBoundParameters.ContainsKey('ProbeTimeoutMs')) { $argsList.Add('--probe-timeout-ms'); $argsList.Add([string]$ProbeTimeoutMs) }
    if ($SkipDevice) { $argsList.Add('--skip-device') }
}

if ($SystemDir -ne "") { $argsList.Add('--system-dir'); $argsList.Add($SystemDir) }
if ($StateDir -ne "") { $argsList.Add('--state-dir'); $argsList.Add($StateDir) }
if ($InstallDir -ne "") { $argsList.Add('--install-dir'); $argsList.Add($InstallDir) }
if ($DryRun) { $argsList.Add('--dry-run') }
if ($Json) { $argsList.Add('--json') }

& $cli @argsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $Uninstall -and -not $Rollback -and -not $DryRun -and -not $SkipValidate -and $Server -ne "") {
    $valArgs = @('validate', '--server', $Server)
    if ($Coexistence -eq 'side-by-side' -or $customPaths) {
        $dllDir = if ($InstallDir -ne "") { Join-Path $InstallDir 'bin' } else { Join-Path $env:ProgramFiles 'Lupine\WinDriver\bin' }
        $valArgs += @('--dll-dir', $dllDir)
    }
    & $cli @valArgs
    exit $LASTEXITCODE
}

<#
.SYNOPSIS
    Launches the native Blood server (basalt-blood.exe) with zero Python and direct basalt_capi.dll FFI.
.EXAMPLE
    .\run-blood-server.ps1
    .\run-blood-server.ps1 -Abliterated
    .\run-blood-server.ps1 -Port 8084 -Model ..\Basalt-Ada\models\Qwen4-35B-A3B-NVFP4.basalt
    .\run-blood-server.ps1 -Sim
#>
[CmdletBinding()]
param(
    [int]$Port = 8084,
    [string]$BindHost = "127.0.0.1",
    [string]$Model = (Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada\models\Qwen4-35B-A3B-NVFP4.basalt"),
    [string]$CapiDll = (Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada-capi\bin\basalt_capi.dll"),
    [string]$WebDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada-capi\serve\web"),
    [int]$MaxContext = 32768,
    [string]$Kv = "int8",
    [string]$PleIo = "direct",
    [int]$ExpertCache = 0,
    [int]$VramReserveMib = 700,
    [int]$Spec = 0,
    # Replies decoded at once (1 to 8); the next requests wait in line.
    [int]$MaxRunning = 1,
    [string]$Gpu = "",
    [string]$GpuMode = "",
    [string]$GpuShare = "",
    [int]$PeerReserveMib = 0,
    [string]$Ablate = "",
    [switch]$NoResidentExperts,
    [switch]$Abliterated,
    [switch]$Sim
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $scriptDir "basalt-blood.exe"

if ($Abliterated -and -not $PSBoundParameters.ContainsKey("Model")) {
    $Model = Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada\models\Qwen4-35B-A3B-abliterated-NVFP4.basalt"
}

if (-not (Test-Path $exe)) {
    throw "basalt-blood.exe not found at $exe. Build with: blood build basalt_blood.main --opt 3 --lto thin -o basalt-blood.exe"
}

$argsList = @("--port", "$Port", "--host", $BindHost)
if ($WebDir -and (Test-Path $WebDir)) {
    $argsList += @("--web-dir", $WebDir)
}

if ($Sim) {
    $argsList += "--sim"
} else {
    if (-not (Test-Path $CapiDll)) {
        throw "basalt_capi.dll not found at $CapiDll"
    }
    if (-not (Test-Path $Model)) {
        throw "Model pack not found at $Model"
    }
    $capiDir = Split-Path -Parent $CapiDll
    $parentDir = Split-Path -Parent $PSScriptRoot
    $basaltBin = Join-Path $parentDir "Basalt-Ada\bin"
    $env:PATH = "$capiDir;$basaltBin;$env:PATH"
    $argsList += @(
        "--model", $Model,
        "--capi-dll", $CapiDll,
        "--max-context", "$MaxContext",
        "--kv", $Kv,
        "--ple-io", $PleIo,
        "--expert-cache", "$ExpertCache",
        "--vram-reserve-mib", "$VramReserveMib",
        "--spec", "$Spec",
        "--max-running", "$MaxRunning"
    )
    if ($NoResidentExperts) {
        $argsList += "--no-resident-experts"
    } else {
        $argsList += "--resident-experts"
    }
    if ($Ablate) {
        $argsList += @("--ablate", $Ablate)
    }
    if ($Gpu) {
        $argsList += @("--gpu", $Gpu)
    }
    if ($GpuMode) {
        $argsList += @("--gpu-mode", $GpuMode)
    }
    if ($GpuShare) {
        $argsList += @("--gpu-share", $GpuShare)
    }
    if ($PeerReserveMib -gt 0) {
        $argsList += @("--peer-reserve-mib", "$PeerReserveMib")
    }
}

Write-Host "Starting basalt-blood.exe $($argsList -join ' ')"
& $exe @argsList
exit $LASTEXITCODE

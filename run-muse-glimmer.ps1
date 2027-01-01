<#
.SYNOPSIS
    Launches Muse Glimmer 1.5 30B STQ (16 GiB all-in VRAM + DFlash 2) on the native Blood server (zero Python).
    Defaults to STQ-3.00bpw-Attn3.50 with 128K int8 KV + DFlash 2 (--spec 16) + runtime abliteration + anti-loop sampling defaults.
.EXAMPLE
    .\run-muse-glimmer.ps1                                                                        # 3.00bpw, 128K int8, DFlash 2, 1 slot, abliterated
    .\run-muse-glimmer.ps1 -Pack 3.00 -MaxContext 131072 -Kv nvfp4 -MaxRunning 4                  # 3.00bpw, 128K nvfp4, DFlash 2, 4 parallel slots
    .\run-muse-glimmer.ps1 -Pack 2.50 -MaxContext 163840 -Kv int8 -Spec 16 -MaxRunning 4          # 2.50bpw, 160K int8, DFlash 2, 4 parallel slots
    .\run-muse-glimmer.ps1 -Pack 2.50 -MaxContext 262144 -Kv nvfp4 -Spec 16                       # 2.50bpw, 256K nvfp4, DFlash 2
    .\run-muse-glimmer.ps1 -NoAblate                                                              # base Muse Glimmer 1.5 without abliteration
#>
[CmdletBinding()]
param(
    [int]$Port = 8084,
    [string]$BindHost = "127.0.0.1",
    [ValidateSet("2.50", "3.00")]
    [string]$Pack = "3.00",
    [string]$Model = "",
    [string]$AblateFile = (Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada\models\muse-glimmer-1.5-abliteration\abliteration_edit.safetensors"),
    [string]$CapiDll = (Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada-capi\bin\basalt_capi.dll"),
    [string]$WebDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "Basalt-Ada\serve\web"),
    [int]$MaxContext = 131072,
    [string]$Kv = "int8",
    [int]$VramReserveMib = 300,
    [int]$Spec = 16,
    [ValidateRange(1, 8)]
    [int]$MaxRunning = 1,
    [double]$Temperature = 0.8,
    [double]$TopP = 0.95,
    [int]$TopK = 40,
    [double]$MinP = 0.0,
    [double]$PresencePenalty = 0.25,
    [double]$RepeatPenalty = 1.0,
    [int]$PenaltyLastN = 1024,
    [switch]$NoAblate
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$parentDir = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $scriptDir "basalt-blood.exe"
$nextExe = Join-Path $scriptDir "basalt-blood-next.exe"

# Prefer basalt-blood-next.exe automatically if it is newer than basalt-blood.exe (until swapped)
if ((Test-Path $nextExe) -and ((-not (Test-Path $exe)) -or ((Get-Item $nextExe).LastWriteTimeUtc -gt (Get-Item $exe).LastWriteTimeUtc))) {
    $exe = $nextExe
}

if (-not $Model) {
    $packFile = if ($Pack -eq "3.00") {
        "Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt"
    } else {
        "Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt"
    }
    $Model = Join-Path $parentDir "Basalt-Ada\models\$packFile"
}

if (-not (Test-Path $exe)) {
    throw "basalt-blood.exe not found in $scriptDir"
}
if (-not (Test-Path $CapiDll)) {
    throw "basalt_capi.dll not found at $CapiDll"
}
if (-not (Test-Path $Model)) {
    throw "Model pack not found at $Model"
}

$capiDir = Split-Path -Parent $CapiDll
$basaltBin = Join-Path $parentDir "Basalt-Ada\bin"
$env:PATH = "$capiDir;$basaltBin;$env:PATH"

$argsList = @(
    "--port", "$Port",
    "--host", $BindHost,
    "--model", $Model,
    "--capi-dll", $CapiDll,
    "--max-context", "$MaxContext",
    "--kv", $Kv,
    "--vram-reserve-mib", "$VramReserveMib",
    "--spec", "$Spec",
    "--max-running", "$MaxRunning",
    "--temperature", "$Temperature",
    "--top-p", "$TopP",
    "--top-k", "$TopK",
    "--min-p", "$MinP",
    "--presence-penalty", "$PresencePenalty",
    "--repeat-penalty", "$RepeatPenalty",
    "--penalty-last-n", "$PenaltyLastN",
    "--no-resident-experts"
)
if ($WebDir -and (Test-Path $WebDir)) {
    $argsList += @("--web-dir", $WebDir)
}
if (-not $NoAblate) {
    if (-not (Test-Path $AblateFile)) {
        throw "Abliteration file not found at $AblateFile (pass -NoAblate to run base Muse Glimmer)"
    }
    $argsList += @("--ablate", $AblateFile)
}

Write-Host "Starting $(Split-Path -Leaf $exe) (Muse Glimmer 1.5 STQ ${Pack}bpw$(if (-not $NoAblate) {' + abliterated'}), ctx=${MaxContext}, kv=${Kv}, spec=${Spec}, slots=${MaxRunning}, temp=${Temperature}, min_p=${MinP}, pres=${PresencePenalty}/${PenaltyLastN}) on http://${BindHost}:${Port}"
& $exe @argsList
exit $LASTEXITCODE

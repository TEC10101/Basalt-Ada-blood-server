<#
.SYNOPSIS
    Builds the staged server (basalt-blood-next.exe) and runs the CPU-only gate against it.
.DESCRIPTION
    Never touches basalt-blood.exe, basalt_capi.dll, port 8084, or the GPU: the live engine path runs on
    tools/mock/mock_capi.c, on port 8089. The baseline binary is only copied.
.EXAMPLE
    .\tools\build-next.ps1
    .\tools\build-next.ps1 -Rounds 20
#>
[CmdletBinding()]
param(
    [string]$CapiInclude = "",
    # The binary to compare with (default: basalt-blood.exe).
    [string]$Baseline = "",
    [int]$Rounds = 10
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $CapiInclude) { $CapiInclude = Join-Path (Split-Path -Parent $repo) "Basalt-Ada-capi/include" }
$ext = if ($env:OS -eq "Windows_NT") { ".exe" } else { "" }
$next = Join-Path $repo "basalt-blood-next$ext"
$prod = if ($Baseline) { $Baseline } else { Join-Path $repo "basalt-blood$ext" }
$base = Join-Path $repo "basalt-blood-base$ext"
$mock = Join-Path ([IO.Path]::GetTempPath()) ("mock_capi" + $(if ($ext) { ".dll" } else { ".so" }))

# Where Blood itself looks: BLOOD_CC, PATH, then the standard LLVM and Visual Studio folders.
function Find-Clang {
    if ($env:BLOOD_CC) { return $env:BLOOD_CC }
    $cmd = Get-Command clang -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($root in @($env:ProgramFiles, ${env:ProgramFiles(x86)}) | Where-Object { $_ }) {
        foreach ($rel in "LLVM/bin/clang.exe", "Microsoft Visual Studio/*/*/VC/Tools/Llvm/x64/bin/clang.exe") {
            $hit = Get-Item (Join-Path $root $rel) -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($hit) { return $hit.FullName }
        }
    }
    throw "clang not found: set BLOOD_CC to its path"
}

function Invoke-Step([string]$Name, [scriptblock]$Body) {
    Write-Host "== $Name"
    & $Body
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
}

Push-Location $repo
try {
    Invoke-Step "check" { blood check --all-errors }
    Invoke-Step "test" { blood test }
    Invoke-Step "lint" { blood lint }
    Invoke-Step "build" { blood build basalt_blood.main --opt 3 --lto full -o $next }
    Invoke-Step "mock engine" {
        $cc = Find-Clang
        [string[]]$pic = if ($ext) { @() } else { @("-fPIC") }
        & $cc -O2 -shared @pic -DBASALT_CAPI_BUILDING -I $CapiInclude (Join-Path $repo "tools/mock/mock_capi.c") -o $mock
    }
    $check = @((Join-Path $repo "tools/mock/check_live.py"), "--exe", $next, "--capi", $mock)
    if (Test-Path $prod) {
        Copy-Item $prod $base -Force
        $check += @("--base", $base)
    }
    $python = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { "python3" }
    Invoke-Step "live path on the mock engine (port 8089)" { & $python @check }
    Invoke-Step "bench" { blood bench }

    if (Test-Path $base) {
        Write-Host "== loopback, ABBA x $Rounds"
        $runs = @{ $base = @(); $next = @() }
        for ($i = 0; $i -lt $Rounds; $i++) {
            foreach ($exe in @($base, $next, $next, $base)) {
                $line = & $exe --bench-loopback
                if ($line -notmatch "openai_sse_ns_per_tok=([\d.]+) anthropic_sse_ns_per_tok=([\d.]+) steady_heap_allocs=(\d+) rss_kib=(\d+)") { throw "no result: $line" }
                $runs[$exe] += , @([double]$Matches[1], [double]$Matches[2], [double]$Matches[3], [double]$Matches[4])
            }
        }
        foreach ($exe in @($base, $next)) {
            $mid = foreach ($c in 0..3) { ($runs[$exe] | ForEach-Object { $_[$c] } | Sort-Object)[[int]($runs[$exe].Count / 2)] }
            "{0,-24} openai {1} ns/tok  anthropic {2} ns/tok  steady allocs {3}  rss {4} KiB  {5:N0} bytes" -f (Split-Path -Leaf $exe), $mid[0], $mid[1], $mid[2], $mid[3], (Get-Item $exe).Length
        }
    }
    Write-Host "gate passed: $next"
}
finally {
    Remove-Item $base, $mock -ErrorAction SilentlyContinue
    Pop-Location
}

param(
    [string]$OutputRoot = ('runs/phase04_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')),
    [switch]$WithExternal,
    [switch]$Cuda
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $options = @()
    if ($WithExternal) { $options += '--with-external' }
    if ($Cuda) { $options += '--cuda' }
    & .\.venv\Scripts\python.exe -X utf8 scripts/benchmark_phase04.py --output $OutputRoot @options
    if ($LASTEXITCODE -ne 0) { throw "Phase 04 verification failed ($LASTEXITCODE)." }
} finally {
    Pop-Location
}

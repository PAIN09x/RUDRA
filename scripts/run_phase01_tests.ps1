<#
.SYNOPSIS
    Runs the full Phase 01 automated QA suite (Ruff + Pytest) via .venv.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing .venv at $VenvPython."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "[TEAM HIND / RUDRA] Checking pip dependencies..."
    & $VenvPython -m pip check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[TEAM HIND / RUDRA] Running Ruff lint..."
    & $VenvPython -m ruff check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[TEAM HIND / RUDRA] Running Pytest suite..."
    & $VenvPython -m pytest -v
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}

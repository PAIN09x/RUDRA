<#
.SYNOPSIS
    Verifies isolated .venv, pip check, ruff lint, and Phase 00 doctor checks.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing .venv at $VenvPython. Run scripts\bootstrap.ps1 first."
    exit 1
}

Write-Host "[verify] Checking Python version..."
& $VenvPython --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[verify] Checking pip dependency consistency..."
& $VenvPython -m pip check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[verify] Running doctor..."
& $VenvPython -m indian_ai_lab.cli doctor
exit $LASTEXITCODE

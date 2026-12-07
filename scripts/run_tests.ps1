<#
.SYNOPSIS
    Runs pytest and ruff quality checks using the isolated .venv interpreter.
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
    Write-Host "[tests] Running ruff check..."
    & $VenvPython -m ruff check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[tests] Running pytest..."
    & $VenvPython -m pytest -v
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}

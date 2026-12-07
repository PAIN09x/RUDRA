<#
.SYNOPSIS
    Idempotent Phase 00 Python environment bootstrap for INDIAN AI LAB.
.DESCRIPTION
    Creates .venv using Python 3.12 if missing and installs verified dependencies
    only when required packages are missing. Does not modify global PowerShell policies.
#>
[CmdletBinding()]
param(
    [string]$PythonPath = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    if ($PythonPath -eq "") {
        $py312 = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $py312) {
            throw "Python 3.12 executable not found on PATH. Pass -PythonPath explicitly."
        }
        $PythonPath = $py312.Source
    }
    Write-Host "[bootstrap] Creating virtual environment at $VenvDir using $PythonPath ..."
    & $PythonPath -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
} else {
    Write-Host "[bootstrap] Reusing existing virtual environment at $VenvDir"
}

$checkImports = & $VenvPython -c "import torch, numpy, psutil, safetensors, matplotlib, pytest, ruff, indian_ai_lab; print('OK')" 2>$null
if ($LASTEXITCODE -eq 0 -and $checkImports -eq "OK") {
    Write-Host "[bootstrap] All core and dev packages already present. Running pip check..."
    & $VenvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "pip check failed." }
    exit 0
}

Write-Host "[bootstrap] Installing requirements-dev.txt and editable package..."
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements-dev.txt")
if ($LASTEXITCODE -ne 0) { throw "requirements-dev.txt installation failed." }

& $VenvPython -m pip install --no-deps -e $RepoRoot
if ($LASTEXITCODE -ne 0) { throw "Editable package installation failed." }

& $VenvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check failed after installation." }

Write-Host "[bootstrap] Bootstrap completed successfully."
exit 0

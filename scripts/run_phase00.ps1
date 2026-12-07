<#
.SYNOPSIS
    End-to-end Phase 00 launcher for INDIAN AI LAB.
.DESCRIPTION
    Executes prerequisite check, hardware detection, bounded benchmarks,
    scratch MLP smoke training, checkpoint verification, automated tests,
    and summary report generation without hiding failures.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing .venv at $VenvPython. Run scripts\bootstrap.ps1 first."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "=== [1/7] Environment Verification ==="
    & $VenvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "pip check failed." }

    Write-Host "=== [2/7] Hardware Detection ==="
    & $VenvPython -m indian_ai_lab.cli hardware --save
    if ($LASTEXITCODE -ne 0) { throw "Hardware detection failed." }

    Write-Host "=== [3/7] Doctor (CPU & CUDA Smoke Checks) ==="
    & $VenvPython -m indian_ai_lab.cli doctor
    if ($LASTEXITCODE -ne 0) { throw "Doctor check failed." }

    Write-Host "=== [4/7] Bounded Hardware Benchmarks (auto) ==="
    & $VenvPython -m indian_ai_lab.cli benchmark --device auto
    if ($LASTEXITCODE -ne 0) { throw "Benchmark run failed." }

    Write-Host "=== [5/7] Scratch MLP Training Smoke Test ==="
    & $VenvPython -m indian_ai_lab.cli train-smoke --device auto
    if ($LASTEXITCODE -ne 0) { throw "Smoke training failed." }

    Write-Host "=== [6/7] Verify Saved SafeTensors Checkpoint ==="
    & $VenvPython -m indian_ai_lab.cli verify-checkpoint
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint verification failed." }

    Write-Host "=== [7/7] Automated QA (Ruff + Pytest) & Phase 00 Summary ==="
    & $VenvPython -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw "Ruff lint failed." }

    & $VenvPython -m pytest -v
    if ($LASTEXITCODE -ne 0) { throw "Automated pytest suite failed." }

    & $VenvPython -m indian_ai_lab.cli phase00-report
    if ($LASTEXITCODE -ne 0) { throw "Summary report generation failed." }

    Write-Host "=== PHASE 00 LAUNCHER COMPLETED SUCCESSFULLY ==="
    exit 0
}
catch {
    Write-Error "PHASE 00 LAUNCHER FAILED: $_"
    exit 1
}
finally {
    Pop-Location
}

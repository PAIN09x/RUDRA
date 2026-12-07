<#
.SYNOPSIS
    Founder launcher for RUDRA Phase 01 local training engine demo and verification.
#>
param(
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RudraExe = Join-Path $RepoRoot ".venv\Scripts\rudra.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Missing .venv at $VenvPython. Run scripts\bootstrap.ps1 first."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "========================================================================"
    Write-Host "TEAM HIND — RUDRA Phase 01 Local Training Engine"
    Write-Host "Built in India. Powered by its people."
    Write-Host "========================================================================"

    & $VenvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "pip check failed." }

    & $RudraExe doctor
    if ($LASTEXITCODE -ne 0) { throw "rudra doctor failed." }

    $stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd_HHmmss")
    $runId = "rudra_launcher_$stamp"
    Write-Host "[RUDRA] Starting bounded training run: $runId (device=$Device)..."
    & $RudraExe train --config configs/training_phase01.json --device $Device --run-id $runId
    if ($LASTEXITCODE -ne 0) { throw "rudra train failed." }

    & $RudraExe verify-checkpoint --run-id $runId
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint verification failed." }

    & $RudraExe report --run-id $runId
    if ($LASTEXITCODE -ne 0) { throw "Offline HTML report generation failed." }

    Write-Host "[RUDRA] Completed cleanly. Offline HTML report:"
    Write-Host "  C:\INDIAN_AI_LAB\reports\phase01\RUDRA_TRAINING_REPORT.html"
    exit 0
}
catch {
    Write-Error "RUDRA PHASE 01 LAUNCHER FAILED: $_"
    exit 1
}
finally {
    Pop-Location
}

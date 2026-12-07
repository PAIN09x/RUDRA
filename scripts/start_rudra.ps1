<#
.SYNOPSIS
    Quick interactive entry wrapper for RUDRA (delegates to run_phase01.ps1).
#>
param(
    [string]$Device = "auto"
)
& (Join-Path $PSScriptRoot "run_phase01.ps1") -Device $Device
exit $LASTEXITCODE

param([string]$OutputRoot = "runs/phase03_1_founder_demo")

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $project
try {
    & (Join-Path $project ".venv/Scripts/rudra.exe") cluster demo --output $OutputRoot
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

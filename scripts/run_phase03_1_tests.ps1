$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $project
try {
    $python = Join-Path $project ".venv/Scripts/python.exe"
    & $python -m pytest
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python -m ruff check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python -m pip check
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $qaRoot = Join-Path $root ('runs/phase05_qa_' + [guid]::NewGuid().ToString('N').Substring(0, 12))
    & $python -m pytest --basetemp $qaRoot
    if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed.' }
    & $python -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff failed.' }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency verification failed.' }
    node --check 'src/indian_ai_lab/web/assets/app.js'
    if ($LASTEXITCODE -ne 0) { throw 'Frontend syntax verification failed.' }
} finally {
    Pop-Location
}

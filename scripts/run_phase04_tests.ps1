$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$priorTemp = $env:TEMP
$priorTmp = $env:TMP
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $testRoot = Join-Path $root ('runs/phase04_qa_' + [guid]::NewGuid().ToString('N').Substring(0, 12))
    New-Item -ItemType Directory -Path $testRoot | Out-Null
    $env:TEMP = $testRoot
    $env:TMP = $testRoot
    & $python -m pytest
    if ($LASTEXITCODE -ne 0) { throw 'Pytest failed.' }
    & $python -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff failed.' }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
} finally {
    $env:TEMP = $priorTemp
    $env:TMP = $priorTmp
    Pop-Location
}

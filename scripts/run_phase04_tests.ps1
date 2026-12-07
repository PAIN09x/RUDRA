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
    # The fresh CUDA subprocess needs headroom beyond a pytest process that has used CUDA.
    $cudaResume = 'tests/integration/test_phase04_model.py::test_decoder_cli_fresh_process_resume[cuda]'
    & $python -m pytest $cudaResume
    if ($LASTEXITCODE -ne 0) { throw 'The isolated CUDA resume check failed.' }
    & $python -m pytest "--deselect=$cudaResume"
    if ($LASTEXITCODE -ne 0) { throw 'The remaining pytest suite failed.' }
    & $python -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'Ruff failed.' }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
} finally {
    $env:TEMP = $priorTemp
    $env:TMP = $priorTmp
    Pop-Location
}

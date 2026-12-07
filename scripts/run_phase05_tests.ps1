$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $qaRoot = Join-Path $root ('runs/phase05_qa_' + [guid]::NewGuid().ToString('N').Substring(0, 12))
    $cudaCases = @(
        'tests/integration/test_phase01_1_transactions.py::test_fresh_process_cuda_dropout',
        'tests/integration/test_phase04_model.py::test_decoder_cli_fresh_process_resume[cuda]'
    )
    foreach ($test in $cudaCases) {
        & $python -m pytest -o "cache_dir=$qaRoot/cache" $test
        if ($LASTEXITCODE -ne 0) { throw "Isolated CUDA check failed for $test" }
    }
    $deselect = $cudaCases | ForEach-Object { "--deselect=$_" }
    & $python -m pytest -o "cache_dir=$qaRoot/cache" @deselect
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

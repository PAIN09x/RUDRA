param(
    [ValidateSet('cpu', 'cuda', 'auto')][string]$Device = 'cpu',
    [int]$Steps = 20,
    [string]$OutputRoot = ('runs/foundation_demo_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')),
    [switch]$WithExternal,
    [switch]$NonInteractive
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if ($Steps -lt 2 -or $Steps -gt 500) { throw 'Choose 2 to 500 optimizer steps.' }
    $python = Join-Path $root '.venv/Scripts/python.exe'
    function Invoke-Model {
        & $python -X utf8 -m indian_ai_lab.cli model @args
        if ($LASTEXITCODE -ne 0) { throw "RUDRA model command failed ($LASTEXITCODE)." }
    }
    $options = @()
    if ($WithExternal) { $options += '--with-external' }
    Invoke-Model init --output $OutputRoot --device $Device --steps $Steps @options | Out-Null
    $config = Join-Path $OutputRoot 'config.json'
    $run = 'foundation_demo_' + [guid]::NewGuid().ToString('N').Substring(0, 12)
    Invoke-Model inspect --config $config
    Invoke-Model train --config $config --run-id $run --stop-after-steps ([math]::Floor($Steps / 2))
    Invoke-Model resume --run-id $run
    $runCheckpoints = Join-Path $root "checkpoints/phase01/$run"
    $latest = Get-Content -Raw -LiteralPath (Join-Path $runCheckpoints 'latest.json') | ConvertFrom-Json
    $checkpoint = Join-Path $runCheckpoints $latest.latest_generation
    $tokenizer = Join-Path $OutputRoot 'tokenizer.json'
    $promptText = 'The village library'
    if (!$NonInteractive) { $promptText = Read-Host 'Prompt' }
    Invoke-Model generate --checkpoint $checkpoint --tokenizer $tokenizer "--prompt=$promptText" --max-new-tokens 24 --temperature 0.7 --top-k 12 --seed 23 --text
} finally {
    Pop-Location
}

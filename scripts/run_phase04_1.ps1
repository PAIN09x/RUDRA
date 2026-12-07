param(
    [string]$OutputRoot,
    [ValidateSet('debug', 'initial')][string]$Preset = 'debug',
    [switch]$SkipMigration
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not $OutputRoot) {
        $OutputRoot = Join-Path $root ('runs/phase04_1_' + [guid]::NewGuid().ToString('N').Substring(0, 12))
    }
    $python = Join-Path $root '.venv/Scripts/python.exe'
    $inputs = Join-Path $OutputRoot 'inputs'
    & $python -m indian_ai_lab.cli model init --output $inputs --preset $Preset --device cpu --steps 3
    if ($LASTEXITCODE -ne 0) { throw 'Decoder input preparation failed.' }
    $options = @()
    if (-not $SkipMigration) { $options += '--migration' }
    & $python -m indian_ai_lab.distributed.decoder_verification --config (Join-Path $inputs 'config.json') --output $OutputRoot @options
    if ($LASTEXITCODE -ne 0) { throw 'Distributed decoder verification failed.' }
} finally {
    Pop-Location
}

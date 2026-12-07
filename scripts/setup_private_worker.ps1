param(
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][ValidateSet('worker_a', 'worker_b')][string]$Node,
    [ValidateRange(256, 32768)][int]$FreeRamMiB = 256,
    [switch]$Enroll,
    [switch]$Preflight,
    [switch]$OptIn
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
if (-not $OptIn -and -not $Preflight) { throw 'Use -OptIn when you want to donate CPU time to the pilot.' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Install Python 3.12 and prepare the worker virtual environment first.' }
$options = @()
if ($Enroll) { $options += '--enroll' }
if ($Preflight) { $options += '--preflight' }
if ($OptIn) { $options += '--opt-in' }
$priorPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $root 'src'
    & $python -m indian_ai_lab.distributed.private_pilot worker --config $Config --node $Node --free-ram-mib $FreeRamMiB @options
    if ($LASTEXITCODE -ne 0) { throw 'Worker exited with an error.' }
} finally {
    $env:PYTHONPATH = $priorPath
}

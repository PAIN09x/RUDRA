param(
    [Parameter(Mandatory)][ValidateSet('serve', 'invite', 'revoke', 'status', 'stop')][string]$Mode,
    [Parameter(Mandatory)][string]$RunRoot,
    [string]$Config,
    [ValidateSet('worker_a', 'worker_b')][string]$Node,
    [string]$Peer,
    [ValidateRange(1, 1000)][int]$Rounds = 5
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$options = @()
switch ($Mode) {
    'serve' {
        if (-not $Config) { throw 'Provide the local TLS coordinator configuration.' }
        $options = @('--config', $Config, '--rounds', $Rounds)
    }
    'invite' {
        if (-not $Node -or -not $Peer) { throw 'Provide an approved worker and overlay address.' }
        $options = @('--node', $Node, '--peer', $Peer)
    }
    'revoke' {
        if (-not $Node) { throw 'Provide the worker to revoke.' }
        $options = @('--node', $Node)
    }
}
& $python -m indian_ai_lab.distributed.private_pilot $Mode --root $RunRoot @options
if ($LASTEXITCODE -ne 0) { throw 'Private pilot command failed.' }

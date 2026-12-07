param(
    [ValidateSet('Web', 'Studio', 'Original', 'Math', 'Migration', 'Faults', 'Package', 'TLS')][string]$Mode = 'Web',
    [string]$Config,
    [string]$OutputRoot,
    [string]$Baseline,
    [string]$OpenSsl,
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
Push-Location $root
try {
    if (-not $OutputRoot) {
        $OutputRoot = Join-Path $root ('runs/phase05_1_' + [guid]::NewGuid().ToString('N').Substring(0, 12))
    }
    if ($Mode -in @('Original', 'Math', 'Migration', 'Faults') -and -not $Config) {
        throw 'Provide the approved Phase 04 CPU decoder config via -Config.'
    }
    switch ($Mode) {
        Web { & .\scripts\start_arjun_web.ps1 -Port $Port }
        Studio { & .\scripts\start_arjun_web.ps1 -Port $Port -Studio }
        Original { & $python -m indian_ai_lab.distributed.decoder_verification --config $Config --output $OutputRoot }
        Math {
            $options = @('--seeds', '101', '202', '303', '--rounds', '8')
            if ($Baseline) { $options = @('--persistent', $Baseline) }
            & $python scripts/investigate_decoder_rounds.py --config $Config --output (Join-Path $OutputRoot 'diagnostics.json') @options
        }
        Migration {
            $options = @()
            if ($Baseline) { $options = @('--baseline', $Baseline) }
            & $python -m indian_ai_lab.distributed.decoder_verification --config $Config --output $OutputRoot --migration @options
        }
        Faults { & $python scripts/verify_decoder_failures.py --config $Config --output $OutputRoot }
        Package { & $python scripts/package_private_worker.py (Join-Path $OutputRoot 'rudra_private_worker_win64_v1.1.zip') }
        TLS {
            if (-not $OpenSsl) { throw 'Provide the installed OpenSSL executable via -OpenSsl.' }
            & $python scripts/verify_private_loopback.py --openssl $OpenSsl --output $OutputRoot
        }
    }
    if ($LASTEXITCODE -ne 0) { throw "Phase 05.1 $Mode exited with an error." }
} finally {
    Pop-Location
}

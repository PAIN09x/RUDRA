param(
    [string]$Config = 'configs/dataset_phase02.json',
    [string]$DatasetId = 'python_pilot_v001',
    [string]$Store = 'datasets/processed'
)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'run_phase02.ps1') -Config $Config -DatasetId $DatasetId -Store $Store
exit $LASTEXITCODE

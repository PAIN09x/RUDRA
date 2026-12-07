param(
    [string]$Config = 'configs/dataset_phase02.json',
    [string]$DatasetId = 'python_pilot_v001',
    [string]$Store = 'datasets/processed'
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = '.venv\Scripts\python.exe'
$arguments = @('-m', 'indian_ai_lab.cli', 'dataset', 'build', '--config', $Config, '--store', $Store)
$privateReferences = 'datasets/evaluation_private/phase02/solutions'
if (Test-Path -LiteralPath $privateReferences -PathType Container) {
    $arguments += @('--private-reference-dir', $privateReferences)
}
& $python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m indian_ai_lab.cli dataset verify --dataset-id $DatasetId --store $Store
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m indian_ai_lab.cli dataset report --dataset-id $DatasetId --store $Store
exit $LASTEXITCODE

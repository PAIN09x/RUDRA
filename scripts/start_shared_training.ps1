param(
    [ValidateSet("start", "status", "workers", "transfer-host", "stop")]
    [string]$Mode = "start",
    [string]$RunDir = "runs/phase03_1_shared",
    [ValidateSet("linear_fp64", "torch_mlp_fp32")]
    [string]$Task = "linear_fp64",
    [ValidateRange(1, 1000)]
    [int]$Rounds = 30,
    [ValidateSet("host_a", "host_b")]
    [string]$Target = "host_b"
)

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $project
try {
    $cli = Join-Path $project ".venv/Scripts/rudra.exe"
    $options = if ($Mode -eq "start") {
        @("--output", $RunDir, "--task", $Task, "--rounds", $Rounds)
    } elseif ($Mode -eq "transfer-host") {
        @("--run-dir", $RunDir, "--target", $Target)
    } else {
        @("--run-dir", $RunDir)
    }
    & $cli cluster $Mode @options
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

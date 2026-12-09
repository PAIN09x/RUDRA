param(
    [string]$Run = "own_network_pilot",
    [string]$Peer,
    [string]$Gateway,
    [string]$Inviter = "TEAM HIND",
    [int]$StudioPort = 8765,
    [int]$WorkerPort = 18766,
    [ValidateRange(1,120)][int]$Rounds = 5,
    [switch]$BrowserOnly,
    [switch]$FixedSlots,
    [switch]$InternetPilot,
    [switch]$DebugTransformer
)

$ErrorActionPreference = "Stop"
if ($InternetPilot -and -not $PSBoundParameters.ContainsKey("Run")) {
    $Run = if ($DebugTransformer) { "debug_transformer_pilot" } else { "first_internet_pilot" }
}
if ($DebugTransformer -and -not $PSBoundParameters.ContainsKey("Run")) {
    $Run = "debug_transformer_pilot"
}
$Project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Project ".venv\Scripts\python.exe"
$Arguments = @("-m", "indian_ai_lab.web.server", "--project-root", $Project, "--studio", "--open-browser",
    "--port", $StudioPort, "--connect-run", $Run, "--connect-port", $WorkerPort, "--connect-inviter", $Inviter,
    "--connect-rounds", $Rounds)

if ($Peer) {
    $Arguments += @("--connect-peer", $Peer)
}
if ($Gateway) {
    $Arguments += @("--connect-gateway", $Gateway)
}
if ($InternetPilot) {
    if ($Peer -or $Gateway) { throw "Internet Pilot uses its own temporary gateway route." }
    $BrowserOnly = $true
    $Arguments += "--connect-internet-pilot"
}
if (-not $FixedSlots) {
    $Arguments += "--connect-dynamic"
}
if ($DebugTransformer) {
    $BrowserOnly = $true
    $Arguments += "--connect-debug-transformer"
}

if (-not $BrowserOnly) {
    $Build = Join-Path $Project "runs\connect_windows_worker_05_3"
    New-Item -ItemType Directory -Path $Build -Force | Out-Null
    $Launcher = Join-Path $Build "RUDRA-Connect.exe"
    if (-not (Test-Path -LiteralPath $Launcher)) {
        $Runtime = Join-Path $Build "python-3.13.17-embed-amd64.zip"
        $Cached = Join-Path $Project "runs\p052-native-build\python-3.13.17-embed-amd64.zip"
        if (-not (Test-Path -LiteralPath $Runtime) -and (Test-Path -LiteralPath $Cached)) {
            $Runtime = $Cached
        }
        if (-not (Test-Path -LiteralPath $Runtime)) {
            $Download = Join-Path $Build ("python-download-" + [guid]::NewGuid().ToString("N") + ".tmp")
            $Url = "https://www.python.org/ftp/python/3.13.17/python-3.13.17-embed-amd64.zip"
            $Expected = "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38"
            Invoke-WebRequest $Url -UseBasicParsing -OutFile $Download
            if ((Get-FileHash -LiteralPath $Download -Algorithm SHA256).Hash -ne $Expected) {
                throw "The Windows runtime did not match the official pinned SHA-256."
            }
            Move-Item -LiteralPath $Download -Destination $Runtime
        }
        & $Python (Join-Path $PSScriptRoot "package_rudra_connect.py") $Runtime $Launcher
        if ($LASTEXITCODE -ne 0) { throw "RUDRA Connect packaging failed." }
    }
    $Arguments += @("--connect-package", $Launcher)
}

& $Python @Arguments
exit $LASTEXITCODE

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$control = Join-Path $root 'runs/arjun_web/control.secret'
if (-not (Test-Path -LiteralPath $control)) {
    Write-Output 'The ARJUN web service has no active control file.'
    return
}
$state = Get-Content -LiteralPath $control -Raw | ConvertFrom-Json
if ($state.url -notmatch '^http://127\.0\.0\.1:[0-9]{1,5}$' -or $state.token -notmatch '^[A-Za-z0-9_-]{32}$') {
    throw 'The local control file is invalid.'
}
Invoke-RestMethod -Method Post -Uri ($state.url + '/control/shutdown') -Headers @{ Authorization = ('Bearer ' + $state.token) }

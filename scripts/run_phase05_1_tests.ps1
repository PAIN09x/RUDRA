$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'run_phase05_tests.ps1')
node --check (Join-Path $PSScriptRoot 'qa_arjun_browser.mjs')
if ($LASTEXITCODE -ne 0) { throw 'Browser verification script syntax check failed.' }

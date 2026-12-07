param([int]$Port = 0, [switch]$NoBrowser, [switch]$Studio, [string]$StateRoot)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$options = @()
if (-not $NoBrowser) { $options += '--open-browser' }
if ($Studio) { $options += '--studio' }
if ($StateRoot) { $options += @('--state-root', $StateRoot) }
& $python -m indian_ai_lab.web.server --project-root $root --port $Port @options
if ($LASTEXITCODE -ne 0) { throw 'The ARJUN web service exited with an error.' }

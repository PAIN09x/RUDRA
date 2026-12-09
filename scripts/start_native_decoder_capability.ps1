param(
    [Parameter(Mandatory)][string]$RuntimePython,
    [ValidateSet('cpu', 'cuda')][string]$Device = 'cpu',
    [ValidateRange(10, 100)][int]$Duty = 50,
    [ValidateRange(10, 1800)][int]$Seconds = 60,
    [switch]$Preflight,
    [switch]$OptIn
)
$ErrorActionPreference = 'Stop'
if (-not $Preflight -and -not $OptIn) { throw 'Run -Preflight first. Use -OptIn to open interactive pairing and compute consent.' }
$runtime = Get-Item -LiteralPath $RuntimePython
if ($runtime.PSIsContainer -or $runtime.Name -ne 'python.exe' -or $runtime.LinkType) { throw 'Select an installed Windows python.exe.' }
$record = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'manifest.json') | ConvertFrom-Json
if ($record.schema_version -ne 1 -or $record.scope -ne 'local_loopback') { throw 'Unsupported capability manifest.' }
$verify = @'
import hashlib
import importlib.util
import struct
import sys
from pathlib import Path
module = importlib.util.find_spec('indian_ai_lab.connect.native_decoder')
if sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8 or module is None or not module.origin:
    raise SystemExit('Use the approved 64-bit Python 3.12 RUDRA runtime.')
if hashlib.sha256(Path(module.origin).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != sys.argv[1]:
    raise SystemExit('The installed native decoder module differs from the approved capability manifest.')
'@
& $runtime.FullName -I -c $verify $record.native_decoder_sha256
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$launchArguments = @('-I', '-m', 'indian_ai_lab.connect.native_decoder', '--device', $Device,
    '--duty', $Duty, '--seconds', $Seconds)
if ($Preflight) { $launchArguments += '--preflight' }
& $runtime.FullName @launchArguments
exit $LASTEXITCODE

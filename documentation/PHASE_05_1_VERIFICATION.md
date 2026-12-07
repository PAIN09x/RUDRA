# Phase 05.1 verification and founder setup

## ARJUN and Studio

```powershell
.\scripts\start_arjun_web.ps1 -Port 8765
.\scripts\start_arjun_web.ps1 -Port 8765 -Studio
.\.venv\Scripts\python.exe -m indian_ai_lab.web.server --port 8765 --open-browser
```

Launch either browser view in a foreground Windows terminal. Select **Approve in launcher**, type the six digits shown in the browser into the launcher and press Enter. The code correlates browser and terminal. Redemption also requires the initiating browser's HttpOnly cookie and expires after 90 seconds. Manual sign-in remains available with the temporary key printed at startup. Use **Sign out** to end the session. Ctrl+C requests a stop at the next committed training step.

Base completion sends the current prompt to the approved local checkpoint. **Include recent turns** adds whole prior turns from the current conversation while reserving the requested output budget. Each turn uses its most recent generated response. Regeneration excludes the prompt being regenerated and its prior responses from the history prefix. The count includes BOS and any turn formatting. This is an experimental base model with limited instruction-following ability.

Studio reads the existing run metrics, NVIDIA sensors where available and the configured SQLite authority. Client resource charts retain 48 samples. Historical loss charts use bounded tails of recorded run metrics. Use `runs/arjun_web/cluster.json` to select the managed run as described in the [Phase 05 setup](PHASE_05_PRIVATE_WEB.md). Use a separate foreground launcher to run a cluster. In local mode, pause scheduling at a committed boundary, confirm the target, round and epoch in Host management, then use the authorized local launcher to activate the target. Private mode leaves physical transfer disabled.

## Numerical experiment and tests

Prepare or reuse the approved Phase 04 corpus and fitted 512-token vocabulary. Exact historical reproduction requires the dataset and tokenizer fingerprints recorded in the report, and the historical preset, seed 101 and three-step schedule. Keep the corpus and checkpoint generations local.

```powershell
.\.venv\Scripts\python.exe -m indian_ai_lab.cli model init --artifacts $ApprovedInputs --output runs/phase05_1_inputs --preset initial --device cpu --steps 3
$Config = 'runs/phase05_1_inputs/config.json'
.\scripts\run_phase05_1.ps1 -Mode Original -Config $Config -OutputRoot runs/phase05_1_original
.\scripts\run_phase05_1.ps1 -Mode Math -Config $Config -Baseline runs/phase05_1_original/uninterrupted -OutputRoot runs/phase05_1_audit
.\scripts\run_phase05_1.ps1 -Mode Math -Config $Config -OutputRoot runs/phase05_1_multi_seed
.\scripts\run_phase05_1.ps1 -Mode Migration -Config $Config -Baseline runs/phase05_1_original/uninterrupted -OutputRoot runs/phase05_1_migration
.\scripts\run_phase05_1.ps1 -Mode Faults -Config $Config -OutputRoot runs/phase05_1_faults
.\scripts\run_phase05_1_tests.ps1
```

## Friend-PC pilot

Both participants approve compute and overlay access. Begin with the lightweight CPU workload. Use the existing approved overlay or follow the current official Windows installation and connectivity instructions after approval. Restrict coordinator ingress to the approved peer addresses and one TCP port on the overlay. Confirm `tailscale ping` path category for both machines. [Windows installation](https://tailscale.com/docs/install/windows) · [Device connectivity](https://tailscale.com/docs/how-to/connect-to-devices) · [Tailscale CLI](https://tailscale.com/docs/reference/tailscale-cli#ping)

For a personal, non-commercial pilot, Tailscale Personal provides a free tailnet for both participants. The founder creates a dedicated tailnet and invites the friend as a member. Each person installs the official Windows client and signs in with their own account. Each person runs `tailscale ip -4` or reads the device's IPv4 address from the Machines page. Share only those addresses with the founder. The CLI is also available at `C:\Program Files\Tailscale\tailscale.exe` for the standard Windows install. [Personal plan](https://tailscale.com/docs/account/manage-plans/free-plans-discounts) · [Invite a user](https://tailscale.com/docs/features/sharing/how-to/invite-any-user) · [IPv4 lookup](https://tailscale.com/docs/reference/tailscale-cli#ip)

In the dedicated tailnet, replace the default allow-all access rule with a grant whose `src` is the friend's verified overlay IPv4, `dst` is the founder's verified overlay IPv4, and `ip` is `["tcp:18765"]`. Preserve any policy rules intentionally used for other services and check for broad rules that also permit access. Keep both firewalls enabled. If inbound Windows Firewall is blocking the pilot, authorize a rule limited to TCP port 18765 on the founder's Tailscale interface and the friend's verified remote overlay IP. The coordinator binds solely to its overlay IP. [Grant syntax](https://tailscale.com/docs/reference/syntax/grants)

1. Provision the coordinator TLS certificate with its approved overlay IPv4 in the IP SAN. Keep the server key and coordinator JSON on the coordinator. Provisioning creates a fresh CA and a 14-day server certificate. It restricts access to the new coordinator directory before writing keys. The CA signing key is transient, so generate and exchange a fresh CA set at renewal. Exchange the public CA file hash through a trusted channel.
2. Build the v1.1 worker ZIP and give the friend the ZIP, its SHA-256 via a separate trusted channel, `peer.json` and the public CA. The ZIP contains a file manifest and hashed Windows x64 dependency. Set the `address`, `port` and `ca_certificate` fields as documented in the [Phase 05 setup](PHASE_05_PRIVATE_WEB.md).
3. On the founder PC, start `run_phase05.ps1` in `serve` mode with the approved listener JSON. Issue expiring, peer-bound invitations for the two approved slots using `invite` mode. Each participant runs their own slot.
4. On the friend PC, compare `Get-FileHash -Algorithm SHA256` with the trusted hash before extracting. Create the environment and run the TLS and capability preflight. Enrollment requires explicit `-OptIn`. At the hidden prompt enter the invitation, then store the returned scoped key privately. Ctrl+C disconnects anytime. Omit `-Enroll` and enter that key to reconnect.

```powershell
$Tailscale = 'C:\Program Files\Tailscale\tailscale.exe'
$FounderOverlay = (& $Tailscale ip -4).Trim()
$FriendOverlay = Read-Host 'Paste the IPv4 shown by tailscale ip -4 on the friend PC'
& $Tailscale ping $FriendOverlay
$TlsRoot = 'runs/private_tls_01'
.\.venv\Scripts\python.exe scripts/provision_private_tls.py --founder-overlay $FounderOverlay --friend-overlay $FriendOverlay --port 18765 --openssl 'C:\Program Files\Git\usr\bin\openssl.exe' --output $TlsRoot
$CoordinatorConfig = Join-Path $TlsRoot 'coordinator/coordinator.json'
.\scripts\run_phase05_1.ps1 -Mode Package -OutputRoot runs/phase05_1_worker
.\scripts\run_phase05.ps1 -Mode serve -RunRoot runs/private_pilot_01 -Config $CoordinatorConfig -Rounds 5
```

In a separate founder terminal, load the addresses again and use the following to enroll each worker close to its start time. The `worker_a` enrollment is local to the founder. Share the `worker_b` invitation privately with the friend.

```powershell
$FounderOverlay = (& 'C:\Program Files\Tailscale\tailscale.exe' ip -4).Trim()
$FriendOverlay = Read-Host 'Paste the friend overlay IPv4'
.\scripts\run_phase05.ps1 -Mode invite -RunRoot runs/private_pilot_01 -Node worker_a -Peer $FounderOverlay
.\scripts\run_phase05.ps1 -Mode invite -RunRoot runs/private_pilot_01 -Node worker_b -Peer $FriendOverlay
.\scripts\setup_private_worker.ps1 -Config .\runs\private_tls_01\worker\peer.json -Node worker_a -OptIn -Enroll
```

Send the two files in `$TlsRoot/worker` with the verified worker ZIP. On the friend PC, put `peer.json` and `ca.pem` in the extracted ZIP folder. Verify the received CA file with `Get-FileHash -LiteralPath .\ca.pem -Algorithm SHA256` against the trusted value. Open PowerShell there and run the following.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes --only-binary=:all: -r requirements-worker.txt
.\scripts\setup_private_worker.ps1 -Config .\peer.json -Node worker_b -Preflight
.\scripts\setup_private_worker.ps1 -Config .\peer.json -Node worker_b -OptIn -Enroll
```

If PowerShell policy blocks the checked scripts, use the app module directly after setting `$env:PYTHONPATH = (Resolve-Path .\src).Path` in the extracted directory. The equivalent preflight is `.\.venv\Scripts\python.exe -m indian_ai_lab.distributed.private_pilot worker --config .\peer.json --node worker_b --preflight`. For enrollment replace `--preflight` with `--opt-in --enroll`. On the coordinator, the equivalent modules are `private_pilot serve --root runs/private_pilot_01 --config $CoordinatorConfig --rounds 5`, `private_pilot invite --root runs/private_pilot_01 --node worker_b --peer $FriendOverlay`, and `private_pilot status --root runs/private_pilot_01`, each invoked with `.\.venv\Scripts\python.exe -m indian_ai_lab.distributed.private_pilot` followed by the subcommand and arguments.

Use `run_phase05.ps1 -Mode status -RunRoot runs/private_pilot_01` to confirm round and checkpoint continuity. Stop with `-Mode stop` for an intentional cluster shutdown. The first pilot should use a fresh run directory. The founder and friend can reconnect with their existing scoped keys while scheduling remains active.

Record sanitized runtime, TLS and resource preflight, approved path category, coordinator and worker machine labels, registered node slots, accepted ledger, valid counts, traffic and final verified checkpoint. The preflight measures connection plus TLS handshake latency. Worker timers are comparable within a worker process. Physical computation overlap needs a shared or calibrated time base. Test reconnect during the run and revocation after completion. The v1.1 package implements the lightweight task. Physical Transformer training requires a verified private tensor path and model-specific numerical approval.

## Physical authority boundary

The current launcher binds a coordinator role to one local SQLite authority and localhost artifact directories. The local administrator key authorizes planning. Coordinator activation verifies a ticket and generation against that same database, advances the epoch transactionally and fences by epoch and process instance. Worker leases bind to the same epoch and checkpoint reference. These properties extend across independent processes accessing the same durable authority.

A physical handoff needs a persistent node identity separate from the founder administrator, worker slot and currently assigned role. An eligible standby must have an independently provisioned authenticated identity and an explicit founder grant. The design must durably disallow restart from a stale authority database. A local relinquishment design would require an anti-rollback authority journal outside the transferable database, authenticated target-bound grants, and a registration path that checks that journal before activation. A valid grant would bind run identity, current committed generation and ledger hashes, source, target, membership version and next epoch. Any failure before sealing leaves the source eligible. After sealing, recovery must retry the same grant or resume on the verified target. Return transfer requires a new grant and an increased epoch. Recovery when the source cannot establish whether its journal survived must pause. A design that tolerates rollback of the journal itself needs an independent durable witness or hardware trust anchor.

Physical handoff and node removal tests require a second PC and a deployed authority design. With two machines and ambiguous connectivity loss, the correct behavior is to pause at the last verified checkpoint. The private pilot has no automatic coordinator promotion. Keep the founder laptop as the active coordinator for pilot runs until the physical authority gates pass.

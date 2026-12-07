# ARJUN Chat, RUDRA Studio and the private worker pilot

## Local browser launch

~~~powershell
cd C:\INDIAN_AI_LAB
.\scripts\start_arjun_web.ps1
~~~

The foreground service prints a loopback URL and a temporary sign-in key. Studio is in the same application. Ctrl+C stops the service and waits for an in-progress training step to commit. The stop_arjun_web.ps1 script requests the same shutdown from a second terminal. When the current PowerShell execution policy blocks scripts, use the module directly.

~~~powershell
.\.venv\Scripts\python.exe -m indian_ai_lab.web.server --open-browser
~~~

The default registry points to the Phase 04 CPU and CUDA checkpoints at step 24. The CPU inference runtime loads one model at a time and verifies the checkpoint and tokenizer. To change the allowlist, create runs/arjun_web/registry.json with entries of the form {"approved_id":{"run":"approved_run","generation":"step_000024"}}. Checkpoints and configs stay in the existing registry locations.

The optional runs/arjun_web/appearance.json file accepts model_display_name, dark_accent and light_accent. Use hexadecimal #RRGGBB accents and check text contrast when changing them.

ARJUN is the temporary display name for an experimental scratch base model. Only the current prompt goes into generation. Conversation history is stored locally for viewing and search. The server streams token IDs and UTF-8-safe text from the actual decoder. Model info lists unsupported multimodal and external capabilities.

Studio trains with an allowlisted model configuration and its verified dataset/tokenizer pair. The step target is an absolute optimizer step. Resume restores the original device and training parameters. Studio serializes its own inference and training, checks available RAM and reuses the engine's CUDA and CPU limits. When low RAM prevents training after inference, restart the foreground service to release PyTorch's resident runtime and start training first.

Connect Studio to a managed cluster with runs/arjun_web/cluster.json containing {"run":"path_relative_to_runs","mode":"local"} or mode private for the approved lightweight pilot. Local planned transfer requires a launcher that starts the authorized target. Pause scheduling before confirming the displayed round and epoch to prevent progress from invalidating the confirmation. Private mode supports invitation, revocation, pausing and stopping.

## Private two-computer setup

1. Both device owners opt in. Use an existing approved overlay if suitable. For a new Tailscale network, install the official Windows client and sign in. Restrict the network policy to both approved nodes and the RUDRA TCP port. Use tailscale ping to verify connectivity and record whether the route is direct or relayed. [Windows installation](https://tailscale.com/docs/install/windows) · [Access policy examples](https://tailscale.com/docs/reference/examples/acls) · [CLI reference](https://tailscale.com/docs/reference/tailscale-cli#ping)
2. Provision a TLS 1.3 server certificate with the coordinator overlay IPv4 in its IP Subject Alternative Name. Verify the public CA fingerprint with the founder through a separate trusted channel. Keep the private key on the coordinator. RUDRA enforces the TLS certificate and address on the client.
3. Create a coordinator JSON file with bind, port, peers, certificate and private_key. Set bind to the coordinator overlay IPv4, choose a fixed unprivileged port, list the two approved overlay addresses in peers, and supply absolute certificate and key paths. Keep the firewall enabled and restrict any authorized inbound rule to the overlay interface and the approved peers.
4. Create peer.json on each worker with address, port and ca_certificate. Supply the approved coordinator overlay address and port and the public CA path.
5. Create the portable package for Windows x64 and verify the ZIP's SHA-256 at each end. The package includes a pinned, hashed psutil dependency and setup instructions. [Published Windows x64 wheel hash](https://pypi.org/project/psutil/7.2.2/#psutil-7.2.2-cp37-abi3-win_amd64.whl)

~~~powershell
.\.venv\Scripts\python.exe scripts/package_private_worker.py runs/rudra_private_worker_win64.zip
Get-FileHash runs/rudra_private_worker_win64.zip -Algorithm SHA256
~~~

Start the coordinator, then use a second terminal to issue one expiring invitation per approved slot. Each participant runs the worker for their own slot. Enter the invitation at the hidden prompt and store the issued key privately for reconnecting.

~~~powershell
.\scripts\run_phase05.ps1 -Mode serve -RunRoot runs/private_pilot_01 -Config $CoordinatorConfig -Rounds 5
.\scripts\run_phase05.ps1 -Mode invite -RunRoot runs/private_pilot_01 -Node worker_a -Peer $FounderOverlay
.\scripts\run_phase05.ps1 -Mode invite -RunRoot runs/private_pilot_01 -Node worker_b -Peer $FriendOverlay
.\scripts\setup_private_worker.ps1 -Config .\peer.json -Node worker_b -OptIn -Enroll
.\scripts\run_phase05.ps1 -Mode status -RunRoot runs/private_pilot_01
~~~

Ctrl+C disconnects the worker. To reconnect, omit -Enroll and enter the issued key. The founder can revoke the slot with -Mode revoke -Node worker_b. Capture the node runtimes, observed path category, committed rounds, accepted updates and checkpoint state. Verify clock comparability before reporting physical compute overlap.

The local harness independently verifies TLS 1.3, one-time enrollment, reconnect, revocation and deterministic lightweight training over loopback with a disposable certificate.

~~~powershell
.\.venv\Scripts\python.exe scripts/verify_private_loopback.py --openssl $OpenSsl --output runs/private_tls_qa
~~~

## Physical coordinator authority

The planned design uses durable source relinquishment for a single explicitly approved target. Pause assignments at a committed round and stage the full generation and ledger on the target. Bind the transfer grant to the target identity, committed round, new epoch, checkpoint hash and ledger digest. The source could publish the grant only after durably sealing its own authority against coordinator restarts. The target would verify the grant and staged state before serving worker leases. A return transfer would need a new grant and the next epoch.

An interruption before sealing would leave the source eligible to resume. After sealing, recovery would rely on replaying the same durable grant or resuming on the promoted target. Restoring an earlier source database would violate the design's failure assumptions. A partition would pause progress if the current authority could not be established.

The private pilot currently serves from the initial coordinator. The existing local transfer uses one SQLite authority and verifies artifact copies in separate local directories. Physical transfer stays disabled until durable relinquishment actually exists. Physical connectivity and training require a participating friend PC.

## Browser QA

The harness uses Chromium with a fresh profile and an isolated web state database. The optional training check requests a committed-boundary stop and resumes one step.

~~~powershell
node scripts/qa_arjun_browser.mjs $ChromeExe runs/arjun_browser_qa --training
~~~

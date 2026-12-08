# RUDRA Connect pilot

RUDRA Studio creates an expiring invitation for a worker slot, a compute mode, a workload, and a resource policy. The participant requests access from the worker page. The founder approves the device in Studio. The participant then consents to a bounded compute session. Five rounds use the existing FP64 linear workload and the two-slot synchronous ledger.

## Launch on the founder computer

```powershell
.\scripts\start_rudra_connect.ps1 -Run connect_pilot
.\scripts\start_rudra_connect.ps1 -Run connect_browser -BrowserOnly
```

The first native-enabled launch downloads the pinned official Windows x64 embeddable CPython archive and builds the unsigned launcher with Windows .NET Framework tooling. It verifies the download before packaging and tests the compiled executable. The Python environment on the founder PC remains the existing project `.venv`. The isolated worker interpreter is supplied to the participant inside the launcher. Use a fresh run name to start another five-round experiment. Reuse a run name to continue its existing ledger. [Official CPython embeddable runtime](https://docs.python.org/3.13/using/windows.html#the-embeddable-package)

Open **Connect** in the local Studio, choose the device label, slot, mode and policy, and create the invitation. Copy its one-time link and send it privately. After the participant clicks **Request access**, refresh the device list and approve the pending enrollment. The device list shows connection status, the committed round, epoch and training JSON byte count. Revocation prevents further access while preserving already accepted ledger entries.

## Enable private HTTPS once

The initial private deployment requires the existing Tailscale client and an authorized account on each computer. Verify the founder and friend devices with `tailscale status`, then verify a live path with `tailscale ping <approved-peer>`. In the Tailscale access policy, grant the friend device's validated overlay address access to TCP 443 on the founder's validated overlay address. Review every matching grant or ACL for that destination and port because permissions are additive. Keep unrelated rules intact. [Tailscale grants](https://tailscale.com/docs/reference/syntax/grants)

After the founder authorizes the exposure and verifies the policy, start the approved Serve route in a founder console. Studio stays on loopback and the worker listener stays on a separate loopback port. TCP 443 terminates HTTPS on the overlay. No LAN or WAN firewall rule is required for the worker listener.

```powershell
tailscale serve --https=443 http://127.0.0.1:18766
tailscale serve status --json
.\scripts\start_rudra_connect.ps1 -Run connect_physical_01 -Peer '<approved device name>'
```

Keep the Serve command running in its own console. If asked, the tailnet owner enables MagicDNS and HTTPS certificates in Tailscale. Issuing a certificate publishes the DNS name in public certificate transparency logs. Serve provisions a publicly trusted certificate for the verified MagicDNS name and handles renewal. Connect checks the exact Serve route before offering the remote link. The worker listener checks the proxy's HTTPS indicator, forwarded overlay source and authenticated tailnet login. An unauthorized source must be denied. Verify that the friend sees the inviter on the worker page and that `/api/connect` and `/control/shutdown` are unavailable through this route. [Serve and identity headers](https://tailscale.com/docs/features/tailscale-serve) · [MagicDNS HTTPS and certificate transparency](https://tailscale.com/docs/how-to/set-up-https-certificates)

The browser and Windows launcher use platform trust and hostname validation. The Phase 05.1 OpenSSL provisioner supplies the CA and identity fixtures used to verify native TLS validation. The established raw TLS pilot retains its existing private CA workflow. Connect's Serve path uses the public CA in the platform trust store so neither participant has to import a CA file. [Phase 05.1 setup](PHASE_05_1_VERIFICATION.md)

## Join as a participant

- **Browser** — Open the link in Chromium, request access, wait for approval, set the scheduling target and duration, select the consent checkbox and click **Connect**. **Pause** stops the local worker. **Resume** requires an explicit click. Hiding or closing the page stops compute. A dropped connection expires at the coordinator after 15 seconds.
- **Windows native** — Open the link, request access and wait for approval. Select **Verify and download**, open `RUDRA-Connect.exe`, then copy a pairing code from the worker page and paste it into the launcher. Review the coordinator address, select contribution settings and approve compute. Use **P** to pause or **Q** to disconnect. The launcher extracts its own pinned payload in a temporary directory for the current session. The pilot launcher is unsigned and subject to the participant's Windows execution policy.
- **WebGPU comparison** — Select **Run WebGPU comparison** where an adapter is available. This runs the registered FP32 shader on a small fixture and compares its gradients and loss with the deterministic FP64 CPU path. CPU shared training remains available when adapter creation or GPU execution fails. The experiment reports allocated buffer bytes and elapsed upload, execution queue and readback times. GPU timestamp timing is used when the adapter supports it and returns a nonzero interval.

The scheduling target controls the time spent waiting between assignments. Actual hardware utilization depends on the device and OS. Windows compute is single threaded and pauses under 256 MiB available RAM. Browser training runs in one Web Worker, with a maximum assignment of 16,384 generated samples. Session duration is 30 to 240 seconds and can be narrowed by the invitation. Each request has a four to five second client timeout, with a separate 15-second heartbeat deadline. No service worker starts or carries computation across a page close.

## Physical acceptance run

Use fresh run names for the native, browser CPU, and mixed runs. Keep the founder's worker on the local route, and assign the approved peer the remote route. Create distinct invitations for the two slots and obtain both participants' consent. For browser WebGPU, run the comparison on the peer before or after training and record the adapter, capability limits and output it reports.

For each training run, record the two participating device labels, five committed rounds, sample counts, accepted update identities, checkpoint hash, and measured payload bytes. Pause a live worker, check that scheduling stops for that device, and resume the same approved enrollment. Verify the final parameters and each accepted update using the Python reference. The local ledger verification script can read the completed run using `.\.venv\Scripts\python.exe scripts/verify_rudra_connect.py ledger runs/<pilot-run>`. Share the resulting evidence with personal device and network information removed.

## Protocol and authority

| Boundary | Version 1 |
| --- | --- |
| Admission | 256-bit one-time fragment invitation, POST redemption, hashed secrets, founder approval, origin and route binding, one-hour device enrollment. Native pairing uses a separate two-minute one-time code. The participant's browser clears the fragment during initialization. |
| Participant transport | Same-origin JSON request/response under `/api/v1/`, bounded to 32 KiB. Worker access uses limited bearer credentials. The separately approved executable download uses a package manifest and a 24 MiB server cap. |
| Compute | Training schema 1 and `linear_fp64`. Clients validate the lease, deterministic batch range, checkpoint digest, model identity and version before computing. Browser uses compensated accumulation in Float64 arithmetic. Windows uses the existing Python reference compute. |
| Lifecycle | Explicit session nonce and consent. Claims keep a session alive and apply resource scheduling. Disconnect releases unaccepted work. Accepted updates can be replayed for the original receipt. Conflicting updates and stale epoch, version or attempt values are rejected. |
| Authority | One SQLite ledger, existing credentials and process fencing, two leased slots and sample-weighted aggregation at commit. The worker service intermediates ledger operations. Participant credentials carry no Studio or coordinator authority. |

The overlay provider supplies ingress identity and route checks. Another provider can implement that interface without changing sample assignment, optimization or checkpoints. Endpoint origin is separate from the durable model and run identity. A future coordinator change still requires a durable authority grant, current checkpoint and ledger, and an increased leadership epoch. Physical host transfer remains gated.

## Transport research

HTTPS with one bounded active assignment per worker uses the existing overlay and requires no separate signaling service. Streaming, WebSockets and WebAssembly are unnecessary for the current message sizes and the measured CPU workload. WebGPU uses shipped WGSL and local API discovery. Browser hardware names, processor counts and RAM estimates are displayed only as the relevant APIs report them. [WebGPU API](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API)

An authenticated future WebRTC channel would exchange bounded SDP offers, answers and ICE candidates over an approved HTTPS signaling path. Bind the signaling exchange and DTLS fingerprint to the authorized worker, run and epoch. ICE can select direct candidates or a relay. STUN can discover a public mapping. Symmetric NAT, restrictive firewalls and some carrier networks can require TURN. Provision a relay with bounded allocations, short-lived credentials and approved costs. Use `min(32 KiB, negotiated maximum)` for version-1 messages and pause sends above a fixed `bufferedAmount` threshold. Recovery should use an ICE restart or fall back to authenticated HTTPS while replaying the original update identifier. WebRTC supplies DTLS encryption. The direct browser-to-coordinator route remains blocked pending a supported coordinator peer, signaling deployment and relay authorization where required. [Data channel encryption, limits and buffering](https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API/Using_data_channels) · [WebRTC connectivity](https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API/Connectivity)

For an overlay-free participant, an approved reachable HTTPS rendezvous would first give them an identity-bound consent and enrollment screen. The coordinator would register a verified current route and leadership epoch. The participant would receive a scoped, expiring route grant only after founder approval. Tailscale device provisioning could use consent-driven one-off enrollment with an explicitly scoped server-side integration. That path requires founder-approved infrastructure and separate validation. [Tailscale one-time device provisioning](https://tailscale.com/docs/features/oauth-apps/device-provisioning)

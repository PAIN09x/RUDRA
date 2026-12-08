# TEAM HIND · RUDRA Connect Phase 05.2

- **Review date** — 2026-12-08
- **Scope** — The lightweight FP64 linear training pilot
- **Review state** — Local implementation verified. Private HTTPS and the two-PC pilot are blocked.

RUDRA Studio can create, approve, and revoke a browser or Windows native invitation. A separate worker listener exposes the onboarding page and the scoped compute protocol. An invited participant can contribute after approval and explicit consent. The worker listener uses the existing SQLite leases, fencing, immutable checkpoints, and sample-weighted aggregation.

## Acceptance

| Capability | Result | Evidence |
| --- | --- | --- |
| Studio invitation, expiry, one-time redemption and revocation | PASS | Local unit coverage and actual Chromium device approval |
| Desktop and mobile onboarding | PASS | Chromium 158.0.8127.108 at 1280 × 820 and a 390 × 844 mobile viewport, with no horizontal overflow |
| Admin isolation and input bounds | PASS | Worker listener rejected Studio routes, unsafe origin and oversized content. Unit tests checked the approved source and Serve mapping. |
| Windows launcher and integrity | PASS | Compiled and ran the isolated CPython 3.13.17 self-test. Chromium downloaded the verified 11,460,096-byte executable. Windows may require consent for the unsigned publisher. |
| Private HTTPS deployment | BLOCKED | Verified current overlay addresses and an overly broad effective tailnet permit. The peer was offline, an active ping timed out, and there was no Serve mapping. |
| TLS certificate identity | PASS | Local native TLS test used the Phase 05.1 provisioner. It rejected an untrusted signer and a mismatched hostname. Remote MagicDNS certificate issuance remains pending. |
| Browser FP64 gradient compute | PASS | Real Chromium Web Worker. Four batch fixtures covered equal and unequal partitions. Every committed browser update matched the per-batch Python reference. |
| Persistent mixed-backend run | PASS | Browser and native runtime over loopback on one computer. Five committed rounds, ten accepted updates and 76,801 samples. |
| Duplicate and stale update handling | PASS | Tests checked identical replay, conflicting duplicates, stale epoch and stale model version. |
| Consent, resource policy and worker lifecycle | PASS | Real Chromium pause, resume, cancelled fetch and active tab closure. Unit coverage for time cap, heartbeat expiry and reconnect fencing. |
| WebGPU experiment and device loss | PASS | Real Intel Gen12LP adapter, FP32 WGSL compared with FP64 CPU. Explicit device destruction exercised the loss handler. |
| Physical native, browser CPU, WebGPU and mixed runs | BLOCKED | Requires the approved private route and the participating second Windows PC. Physical contributions and physical traffic remain unverified. |
| Direct WebRTC and overlay-free bootstrap | BLOCKED | Protocol design documented. There is no approved coordinator RTC endpoint, public signaling service or relay. |
| Physical host transfer and 705K Transformer | SKIPPED | Existing authority and numerical gates still apply. |
| Private source CPU CI | PASS | 155 passed and 4 CUDA tests deselected in 66.32 s. Dependency and lint checks passed. [GitHub Actions run](https://github.com/PAIN09x/RUDRA/actions/runs/48062794232) |
| Local Connect tests | PASS | All 10 targeted cases passed. Ruff and pip check passed. |
| Local full regression at default deadlines | FAIL | The first Windows run collected 149 baseline cases, with 146 passes and three fresh-process timeouts. The isolated Phase 01 CUDA test passed on retry. The Phase 04 CUDA test timed out again at its 60-second subprocess deadline. |
| Local Phase 04 diagnostic replay | PASS | Both CPU and CUDA resume tests passed in 318.57 s when rerun with a 180-second subprocess deadline. The diagnostic changed the deadline in memory for that run. |

## Measured local results

Chromium and the native worker runtime ran on one Windows computer. Native protocol work used the same Python worker module shipped in the launcher and the development interpreter during this run. The compiled launcher separately passed its embedded runtime self-test. The tests exercised the installed Chromium browser and the browser Web Worker, along with local HTTP and a separately provisioned TLS fixture.

| Metric | Measurement |
| --- | ---: |
| Browser enrollment from invitation creation to approved controls | 3.74 s in the automated browser run |
| Native compute session, from worker start to completion | 8.84 s |
| Native QA process resident memory at completion | 19,816,448 bytes |
| Browser compute wall time per committed assignment | 0.20 to 6.20 ms |
| Per-batch gradient and loss maximum absolute error against Python | 0 |
| Maximum pooled-reference aggregate gradient error | 2.78 × 10⁻¹⁷ |
| Final parameter maximum absolute difference | 0 |
| Successful training JSON request and response bytes | 7,376 in and 13,412 out |

The ledger includes the durable checkpoint hash and every accepted sample count. JSON byte totals cover application payloads handled by the training route. Browser and native timings reflect one workstation and include timer and scheduling variability.

### WebGPU

An 8,192-row fixture ran the packaged gradient and loss kernel on a non-fallback Intel adapter. Maximum absolute error was 5.26 × 10⁻⁵ and the smallest lane tolerance was 1.28 × 10⁻³. The tolerance was `2e-6 × max(1, abs(reference))` for each measured sum, accounting for FP32 input, intermediate rounding and fused operations. The captured dispatch measured 0.0655 ms with a GPU timestamp, 1.5 ms wall-clock queue time, 34.2 ms upload and 34.3 ms readback. Explicitly allocated GPU buffers totaled 262,196 bytes. Driver-level memory and an independent speedup estimate were unavailable. The comparison leaves the FP64 shared training contract in place.

## Manual workflow

With a private route already running, the default browser participant flow has four actions. Open the link, request access, check compute consent, and connect. The founder selects the workload, slot and policy, creates the invitation, copies and sends the link, and approves the enrollment. The current Studio approval view also has a refresh button.

The default native participant flow includes 11 actions when counting confirmation prompts. Open the link, request access, verify and download, open the launcher, generate and copy the pairing code, paste it, confirm the coordinator, accept the two contribution fields, and confirm compute. This is one downloaded executable with an application-local runtime. User input or Windows execution policy may add steps. Native end-to-end onboarding duration on the friend's PC remains unmeasured.

For the current overlay, both participants need their existing authorized Tailscale accounts and clients. The founder performs one-time least-privilege policy setup and approves private Serve on TCP 443. Local Studio remains loopback-only. An initial founder launch builds the pinned Windows package, and the private HTTPS endpoint provisions its browser-trusted certificate automatically once authorized. No physical onboarding duration has been measured.

## Evidence

- [Architecture, protocol, and setup](../../documentation/PHASE_05_2_RUDRA_CONNECT.md)
- [Chromium, gradient, resource, and ledger measurements](chromium-evidence.json)
- [Native executable and runtime manifest](native_package_manifest.json)
- [Studio invitation form](screenshots/studio-connect.png) · [Pending approval](screenshots/browser-pending.png) · [Native onboarding](screenshots/native-onboarding.png)
- [Mobile browser consent](screenshots/browser-mobile.png) · [Completed browser session](screenshots/browser-completed.png) · [WebGPU comparison](screenshots/browser-webgpu.png)
- [Machine-readable acceptance summary](phase05_2_summary.json)

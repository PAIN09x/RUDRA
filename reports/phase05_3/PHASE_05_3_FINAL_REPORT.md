# TEAM HIND — RUDRA Phase 05.3

**December 8, 2026 · Ready for founder review of the local implementation.** A remote invitation and two-PC training are blocked on a founder-approved reachable HTTPS gateway and a consenting second computer.

## Launch

```powershell
.\scripts\start_rudra_connect.ps1 -Run own_network_pilot -BrowserOnly
```

Open **Connect** in RUDRA Studio to create, copy and approve an invitation. The participant enters a display name and consents before starting compute. Omit `-BrowserOnly` to enable the unsigned Windows launcher. Tailscale is unnecessary for this route.

The founder and workers dial the same approved HTTPS origin. RUDRA Gateway forwards bounded worker requests and Studio remains on loopback. The coordinator owns the ledger, optimizer and checkpoints. The checked-in Caddy configuration passed validation and a loopback HTTPS smoke test with trusted fixture TLS. [Gateway setup](../../documentation/PHASE_05_3_RUDRA_OWN_NETWORK.md)

## Verified contribution

Real Chromium and the Windows native worker runtime used one workstation and two separate enrollments through the HTTPS gateway. They committed **5 rounds, 10 gradient updates and 76,801 sample exposures**. The executable downloaded through the same route matched the built package SHA-256. Its embedded Python self-test passed, and Windows reported `NotSigned`. The automated native contribution used the same worker runtime in a standalone process.

| Test enrollment | Generated device ID | Committed samples | Committed updates |
| --- | --- | ---: | ---: |
| Browser QA device | `bf078e9fcf0739f7b8c386e3` | 29,697 | 5 |
| Native research worker | `a4deb5e35be4757396188e47` | 47,104 | 5 |

Final parameter difference from the Python reference was **0.0**. Maximum absolute aggregate gradient difference was `2.78e-17`. The coordinator recorded **22,060 JSON payload bytes**. Browser checks covered interrupted work, pause and resume, a closed tab, reattachment to the same enrollment, alias changes, and gateway stop and start. The optional WebGPU FP32 comparison passed with a maximum absolute error of `5.26e-5`.

The scheduler test separately verified a solo round, an approved join at the next round, reassignment after disconnect, a duplicate receipt, stable device identity after restart, and exact final model continuity. Studio counts sample contribution using verified committed ledger entries. Health and utilization are device-wide readings when available. The source and scope of worker-reported data are shown in device details.

[Network and Compute](screenshots/network-compute.png) · [Browser onboarding](screenshots/browser-pending.png) · [Browser completion](screenshots/browser-completed.png) · [Native onboarding](screenshots/native-onboarding.png) · [WebGPU comparison](screenshots/browser-webgpu.png)

## Local ARJUN training

The 705,408-parameter ARJUN Transformer ran separately on the founder's GTX 1650. A new Studio run, `studio_6ec72eee1382`, forked the approved CUDA generation `step_000018` and reused its dataset, tokenizer, optimizer, scheduler and cursor. The source generation's file hashes matched before and after the experiment. Studio stopped safely at `step_000019`, then resumed to `step_000022`. The run appears in the default Studio's **Training** history.

| Measurement | Result |
| --- | ---: |
| New optimizer steps | 4 |
| New valid-token exposures | 457 |
| Cumulative valid-token exposures | 2,474 |
| Final training loss | 5.244815 |
| Final validation loss on 121 valid targets | 5.487538 |
| Resumed-segment throughput | 325.71 tokens/s |
| Available system RAM before launch | 861.5 MiB |
| Available VRAM before launch | 3,764.6 MiB |
| Peak process RSS after resume | 1,270.01 MiB |
| Peak CUDA allocation | 77.525 MiB |

[Studio training graphs](screenshots/local-arjun-training.png)

## Network reachability and review

The Wi-Fi network supports outbound IPv4 HTTPS and the LAN router responded to ICMP. The active interface uses private IPv4 and has no routable IPv6. Router WAN addressing, CGNAT, inbound IPv4 and physical LAN participation were unverified. The minimum remaining infrastructure is a founder-approved host reachable by both PCs over TCP 443, a DNS name and browser-trusted certificate for that origin, and a consenting friend PC. Physical Transformer training, durable cross-host handoff and the original failed 705K FP32 pooled-reference gate remain open.

## QA

Protocol coverage includes certificate trust and hostname checking, relay key and run binding, payload limits, one-use invitations and native pairing, contributor revocation, replay and stale-epoch rejection, resource pause and recovery, Studio isolation, and checkpoint continuity. Ruff, dependency and JavaScript syntax checks passed.

The first Windows sweep passed 161 tests. In a later 162-test sweep, five existing integration cases stopped at RAM limits. Four recorded 230.4–253.5 MiB available against a 256 MiB floor. The CUDA decoder case stopped at the corpus floor. All five passed in isolated retries. The prior Windows fresh-process timeout cases all passed at the original 60- and 120-second subprocess limits. [Machine-readable QA evidence](phase05_3_summary.json)

The source is synchronized to the private `feature/phase-05-3-rudra-own-network` branch. Private CPU CI passed 158 tests on implementation commit `f216734`. The initial CPU CI run exposed a test fixture that exceeded the production RSS limit inside pytest. The updated fixture and separate resource-guard test passed with the production limits intact. [Private CPU CI](https://github.com/PAIN09x/RUDRA/actions/runs/48072336981)

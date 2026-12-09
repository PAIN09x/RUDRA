# TEAM HIND · RUDRA Phase 05.4 review

2026-12-09 · Founder review · White Emerald UI and browser Internet Pilot

## Outcome

Studio, ARJUN Chat and the participant page default to the White Emerald palette. Studio has a collapsible sidebar, dedicated device details, live workstation and network graphs, and separate views of shared FP64 and local ARJUN Transformer training. Chrome verified the interface at 1440 × 1000 and 390 × 844 with no horizontal overflow.

The public route worked through a temporary Cloudflare Quick Tunnel and the existing RUDRA Gateway. Chrome opened a real HTTPS invitation, requested consent and founder approval, computed gradients, recovered from an interrupted request and contributed to committed rounds. Both browser workers in that test ran on the founder workstation. A later audit of `physical_two_pc_001` corroborated the founder’s confirmation of physical remote enrollment and measured its contributions. The same run has zero jointly committed rounds. [Physical verification report](PHASE_05_4_PHYSICAL_VERIFICATION.md)

## Launch and invitation

```powershell
.\scripts\start_rudra_connect.ps1 -Run first_internet_pilot -BrowserOnly -Rounds 50 -InternetPilot
```

On **Overview**, select **Start Internet Pilot**, then open **Connect** and wait for public HTTPS readiness. Select **Approved HTTPS gateway**, choose a training slot, then select **Create invitation** and **Copy invitation link**. The participant enters a device display name and selects **Request access**. The founder approves it in Studio. The participant consents and selects **Connect** in Chrome. For the physical test, pause scheduling until the founder's local browser and the peer browser show as connected, then resume. [Launch instructions and gateway architecture](../../documentation/PHASE_05_4_INTERNET_PILOT.md)

## Public HTTPS and shared FP64 experiment

| Browser route on the founder workstation | Accepted updates | Committed samples | Committed rounds with contributions | JSON bytes sent | JSON bytes received |
| --- | ---: | ---: | ---: | ---: | ---: |
| Founder browser over loopback | 6 | 55,296 | 5 | 4,899 | 7,042 |
| Participant browser over public HTTPS | 4 | 21,505 | 4 | 4,124 | 6,267 |

The ledger committed five rounds and ten updates over 76,801 sample exposures. Per-update gradients, losses and final model parameters matched the Python reference exactly. The maximum absolute difference in sample-weighted aggregate gradients was `2.78e-17`. The byte counts measure Connect application JSON and exclude HTTP and TLS overhead. The participant browser kept its device ID after stopping, closing the tab and reconnecting. Renaming it preserved its receipts and committed contributions.

The public participant page, stylesheet and coordinator info returned HTTP 200. The Studio, administration, relay, native package and private file probes returned 404. Invalid Origin and invitation replay returned 403. Malformed JSON and a 33,000-byte request returned 400. The temporary gateway enforced a single configured Host and Origin, bounded input and polling, short-lived scoped credentials, founder approval and revocation. The participant fragment was cleared before subsequent navigation. The public endpoint returned HTTP 530 after the founder stopped the pilot, the peer enrollment was revoked, and the application-local process exited.

Cloudflare terminates public HTTPS. The connector forwards to a dedicated loopback participant listener, which forwards allowed requests via a bounded queue to the coordinator. Studio and the durable ledger run separately on the workstation. The tested executable was Cloudflare 2026.12.0, verified against the vendor SHA-256. The process used 23.73 MiB RSS at readiness. The first tested hostname exceeded its readiness deadline. A later hostname resolved after initially returning Windows resolver error 11001 and NXDOMAIN from Google and Cloudflare DNS. A subsequent Chrome pilot completed the full public verification. Old invitation links retire with their hostname. [Official Cloudflare release](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.0) · [Quick Tunnel limits](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

## Local ARJUN CUDA continuation

Studio forked the approved step 18 CUDA generation, committed step 20, and resumed to step 22 in a separate subprocess using the compatible dataset, tokenizer and optimizer schedule. All four source generation file hashes matched before and after. The 705,408-parameter run processed 457 new valid-token exposures.

| Verified point | Training loss | Validation loss | Last-step throughput | Checkpoint |
| --- | ---: | ---: | ---: | --- |
| Step 20 | 5.649934 | 5.495367 | 368.60 tokens/s | `step_000020` |
| Step 22 | 5.244815 | 5.487538 | 410.34 tokens/s | `step_000022` |

Peak sampled Studio plus training process RSS was 1,323.05 MiB. Training recorded 77.525 MiB peak allocated GPU memory and 422.2 MiB minimum free system RAM at the ends of steps 19–22. Device-wide VRAM usage peaked at 394.2 MiB in the sampled observations. A Chrome-plus-training attempt had 184.7 MiB available and was rejected by the 256 MiB memory floor. The CUDA run succeeded with the browser verification closed. The original 705K FP32 pooled-reference tolerance remains failed. Physical Transformer training and physical host migration remain gated.

## Acceptance

| Gate | Status | Evidence |
| --- | --- | --- |
| UI01 | PASS | Shared White Emerald tokens, light default and optional dark mode |
| UI02 | PASS | Collapsible Studio navigation, dedicated device cards, details and alias control |
| UI03 | PASS | Real local ARJUN generation streamed in Chrome |
| UI04 | PASS | Recorded loss, throughput, device and contribution plots |
| UI05 | PASS | Desktop and mobile Chrome captures verified against the live application |
| NET01 | PASS | Outbound Quick Tunnel and RUDRA Gateway worked independently of Tailscale |
| NET02 | PASS | Public browser-trusted HTTPS reached the isolated participant listener |
| NET03 | PASS | Public administration, relay, local files and native package probes denied |
| NET04 | PASS | A one-time public HTTPS invitation redeemed in Chrome |
| NET05 | PASS | Founder confirmed that the enrolled peer in `physical_two_pc_001` used a separate laptop and internet connection. The ledger records its browser enrollment on the peer route. |
| NET06 | BLOCKED | `physical_two_pc_001` has zero jointly committed rounds. Acceptance requires five rounds with updates from both physical computers. |
| NET07 | PASS | Interrupted public-browser request, pause, tab closure and same-device reconnect tested |
| NET08 | PASS | Duplicate updates did not commit twice and stale updates were rejected locally |
| NET09 | PARTIAL | The founder-confirmed remote laptop contributed 72 committed updates and 503,820 samples. The ledger has no founder-worker enrollment or contribution, so physical attribution for both computers is incomplete. |
| NET10 | PASS | Public endpoint returned HTTP 530 after shutdown and the connector process exited |
| TRAIN01 | PASS | CUDA fork at 18, commit at 20, resume to 22 and unchanged source hashes |
| QA01 | PASS | 164 local Windows tests including CUDA. Ruff and pip checks passed |
| QA02 | PASS | All 15 Connect tests including route isolation and invitation retirement passed |
| QA03 | PASS | Memory floor held under pressure and bounded runs completed separately |
| QA04 | PASS | Private synchronization and source CPU CI with 160 passed and 4 CUDA tests deselected |
| QA05 | PASS | Review ZIP tested and SHA-256 manifest checked |

## Evidence

The screenshots show the separate local Chrome UI run with real loopback contributions and the verified CUDA checkpoint. The public HTTPS measurements above come from the Internet Pilot run.

- [Studio Overview](screenshots/studio-overview.png) · [Connect](screenshots/studio-connect.png) · [Devices](screenshots/studio-devices.png) · [Device details](screenshots/studio-device-detail.png) · [Training](screenshots/studio-training.png)
- [Network](screenshots/studio-network.png) · [ARJUN Chat](screenshots/arjun-chat.png) · [Mobile worker](screenshots/worker-mobile.png) · [Mobile Studio](screenshots/studio-overview-mobile.png) · [Sign-in](screenshots/sign-in.png)
- [Machine-readable summary](phase05_4_summary.json) · [Review ZIP](RUDRA_PHASE_05_4_REVIEW.zip) · [Private CPU CI](https://github.com/PAIN09x/RUDRA/actions/runs/48220983325)

The Phase 05.4 feature branch is based on `30a6019`. Source CI verified `5d2b7ab` on the private `feature/phase-05-4-ui-internet-pilot` branch. The review ZIP includes the code, tests, screenshots, report and machine-readable evidence under a SHA-256 manifest.

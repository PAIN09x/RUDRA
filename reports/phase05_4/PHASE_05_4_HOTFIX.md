# RUDRA Phase 05.4 hotfix

## Internet Pilot

The founder's Studio remained on loopback with its shared run at committed round 46. The failed connector had already exited when inspected. Earlier diagnostics recorded Windows resolver error 11001 and NXDOMAIN from both Cloudflare and Google after connector registration. A fresh live attempt reproduced Windows 11001 while a public resolver returned an address. The evidence shows both an unpublished or negatively cached public hostname and a system resolver discrepancy. The cause within the Windows resolver path remains unknown.

Studio now reports the connector, DNS and HTTPS stages separately. It retries DNS with bounded backoff and replaces an unresolved hostname only after closing the failed connector. Public DNS can supply an address for an application-local readiness probe that retains hostname and certificate verification. Readiness also requires the live FP64 coordinator. The founder can retry from Studio after failure. Public tests returned HTTP 404 for Studio, the relay and local files and HTTP 403 for a foreign Origin or a replayed invitation.

Controlled tests covered temporary DNS failure, recovery, hostname replacement, connector cleanup, and preservation of the committed checkpoint and local worker session. A live Cloudflare run with a system lookup failure injected verified the public DNS fallback over real HTTPS and closed the connector on shutdown. Chrome 158 verified the normal DNS path, public enrollment, session expiry and manual resume, interrupted requests, and shutdown. The verification round ledger recorded 10 updates and 76,801 committed samples across five FP64 rounds, with zero final parameter difference from the reference. The browser on the public route contributed 21,505 samples across four committed assignments. Both browsers and the coordinator ran on one physical computer.

## Worker sessions and White Emerald controls

- The founder can allow browser sessions up to 60 minutes. Participants choose a duration within that limit and explicitly consent to sessions over four minutes. The temporary route keeps its 20-minute limit.
- The worker shows elapsed and remaining time, coordinator status, measured request latency, cumulative ledger totals, and per-round graphs. The UI identifies FP64 CPU training and keeps the experimental FP32 WebGPU comparison separate.
- The shared dropdown component keeps the underlying form values and events. Chrome exercised desktop keyboard interaction, mobile touch selection and the ARJUN dark theme.
- The founder confirmed the round 46 participant used the same physical computer. The coordinator ledger contains the matching committed 8,192-sample update with 0.20 ms of browser-reported CPU compute. That device accounted for 92 committed updates and 646,159 committed samples through round 46. Re-inviting from a copy of the legacy ledger preserved the identity and all 92 assignments. Physical two-PC verification remains open.

## Evidence

Windows pytest passed all 169 tests. Ruff, pip check and JavaScript syntax checks passed. The staged privacy audit covered the source, documentation and captured Chrome screenshots.

- [Verified public HTTPS readiness](screenshots/hotfix-internet-ready.png)
- [Green dropdown and keyboard focus](screenshots/hotfix-green-dropdown.png)
- [Touch dropdown](screenshots/hotfix-worker-mobile-dropdown.png)
- [Participant contribution dashboard](screenshots/hotfix-live-contribution.png)
- [Launch instructions](../../documentation/PHASE_05_4_INTERNET_PILOT.md)

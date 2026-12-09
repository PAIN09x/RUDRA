# Phase 05.4 remote worker monitoring

## Founder run

A read-only check of `physical_two_pc_001` verified 36 of 50 committed rounds and 503,820 committed samples. The participant had 73 accepted updates, of which 72 were committed. The remaining update covered 8,192 samples in round 37. The ledger counts those samples only when the round commits. The existing round 36 checkpoint matched the Python reference exactly.

The worker last stopped at its 120-second session limit. The approved scheduling target was 25%. The ledger records 12 browser-reported logical processors and 13.90 ms of reported compute across accepted updates, including 0.10 ms from the pending update. The last persisted latency was 354 ms. The earlier 170 ms reading, 16 GiB estimate, Intel adapter and point-in-time reachability in the supplied observations could not be verified from this older ledger. The device record identifies a peer route and shows revoked authorization. No worker slots were connected when inspected. The audit left the run and its checkpoint intact. [Sanitized ledger evidence](worker_monitoring_ledger.json)

## Studio and participant behavior

The five Studio device views refresh automatically and distinguish work in progress, accepted updates, and committed contributions. Session controls preserve identity when the founder updates a policy, renews authorization or disconnects the worker. A policy increase takes effect after the participant approves it and starts a session. A reduced limit ends an incompatible session. Resume requires a participant action after a founder pause. The existing Quick Tunnel retains its 20-minute limit and both interfaces warn if a compute session would outlast it.

Founder-only JSON exports include session history, connection events, latency samples, contribution counts, per-round samples, measured traffic and checkpoint identity. Browser hardware telemetry is browser-reported. Utilization, temperature and exact VRAM are unavailable for browser workers. [Setup and operating details](../../documentation/PHASE_05_4_INTERNET_PILOT.md)

## Verification

Chrome enrolled two browser workers on one workstation, one via the real public HTTPS route and one via loopback. Both contributed one update to each of five committed rounds. The public worker supplied 29,697 samples and the loopback worker supplied 47,104, for 76,801 committed samples total. The final parameter difference against the Python reference was zero. When workers enroll while the run is paused, the scheduler now waits for scheduling to resume before choosing the round roster.

The browser checks exercised a 900-second session, authorization renewal, explicit consent for an increase to 60 minutes, both gateway warnings, live refresh, session expiry, pause and manual resume, an interrupted request and reconnect with the same identity, and the founder's device export. The public gateway returned HTTP 404 for the Studio report path. The countdown test advanced the browser clock for expiry. The 60-minute check verified consent and the warning during a brief session. [Browser evidence](worker_monitoring_browser.json)

All 171 Windows regression tests passed on the clean rerun. The first run recorded a Windows loopback connection abort during the gateway rate-limit test. That test passed in isolation before the full rerun. All 32 targeted Connect and web boundary tests passed. Ruff, the dependency check, and JavaScript syntax checks passed.

- [Studio live session](screenshots/studio-remote-session.png)
- [Studio contribution charts](screenshots/studio-remote-contribution.png)
- [Studio connection details](screenshots/studio-remote-connection.png)
- [Mobile worker hardware view](screenshots/studio-remote-mobile.png)
- [Participant gateway warning](screenshots/worker-gateway-warning.png)

This monitoring test used one workstation. The subsequent physical audit records founder-confirmed remote participation in the separate round 36 run and the outstanding joint-round requirement. [Physical verification report](PHASE_05_4_PHYSICAL_VERIFICATION.md)

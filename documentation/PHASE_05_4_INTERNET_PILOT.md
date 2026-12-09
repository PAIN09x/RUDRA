# RUDRA Studio and the Internet Pilot

## Start Studio

From `C:\INDIAN_AI_LAB`, run:

```powershell
.\scripts\start_rudra_connect.ps1 -Run first_internet_pilot -BrowserOnly -Rounds 50 -InternetPilot
```

The launcher opens loopback Studio. Sign in with the key printed in the local terminal, or use launcher approval when offered. The Internet Pilot switch enables Studio's controls. The founder starts the public route explicitly from **Overview** or **Connect**. The existing **ARJUN Chat** navigation opens local inference. The **Training** section runs local ARJUN separately from the shared FP64 pilot.

If the application-local executable is missing, run the approved installer:

```powershell
.\.venv\Scripts\python.exe -m indian_ai_lab.connect.internet --install
```

The installer fetches the pinned Windows x64 executable into the ignored `runs/cloudflared-2026.12.0/` directory and verifies the vendor's published SHA-256. Studio verifies that digest at each launch. [Official software release](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.0)

## Invite and approve

1. On **Overview**, select **Start Internet Pilot**, then open **Connect**. Wait for public HTTPS readiness there.
2. Use **This computer** for the founder's browser invitation and choose **Worker A**. Use **Approved HTTPS gateway** and **Worker B** for Ayush. Give each invitation a device name. Select **Create invitation** and **Copy invitation link**. Send only the peer HTTPS link to Ayush through your chosen private channel.
3. Each participant opens their link, enters a display name and selects **Request access**. Approve both requests on **Connect**. Each participant consents to compute and selects **Connect** with their tab visible. Pause the shared run before starting the founder worker if you want both devices present before the first assignment. Resume the shared run after both are connected.
4. Use **Overview** for workload status, **Devices** for per-device receipts and aliases, and **Network** for actual application bytes and workstation telemetry. Device cards show the FP64 browser backend. Unreported hardware remains unavailable.
5. Select **Stop Internet Pilot** after the test. The process also stops on normal Studio shutdown or when the pilot reaches its 20-minute window. The ledger and checkpoint remain available. Use the same run name and round limit to continue its committed state, and create fresh invitations after the route restarts.

### Connection recovery

Studio reports **Starting**, **Connector registered**, **DNS resolving**, **HTTPS verifying**, and **Ready**. A failed attempt shows **Failed** and offers **Retry Connection**. Windows DNS is retried with delays of 1, 2, 4, 8, and 8 seconds. When available, Cloudflare and Google public DNS help distinguish an unpublished hostname from a problem in the Windows resolver path. If Windows still cannot resolve an address that public DNS returns, Studio uses that address for its readiness probe with the issued HTTPS hostname, standard certificate validation, and the live coordinator response. A participant's own browser still needs a resolver that can reach the issued hostname. [Google Public DNS JSON API](https://developers.google.com/speed/public-dns/docs/doh/json)

Studio can request up to three hostnames per start. It closes the failed connector before requesting a replacement. Remote invitations become available after the public page and coordinator both pass verified HTTPS. Shared training continues under the existing run and checkpoint throughout recovery. When the hostname changes, open **Devices**, choose the previous participant, and select **Re-invite on current route** after readiness. Send the replacement link privately within five minutes. The participant requests access again and the founder approves it. The device keeps its identity and contribution history, and the old link and credentials are retired.

### Participant sessions

**Connect** has separate selectors for **Invitation expires after** and **Maximum compute session**. The invitation window covers enrollment and founder approval. Worker authorization has its own expiry and starts at approval. The participant selects a compute session under that authorization. The browser offers 2, 5, 10, 15, 20, 30 and 60 minutes when permitted, plus shorter options. Fifteen minutes is 900 seconds throughout the protocol. Starting any session requires a deliberate participant action. Sessions above four minutes require a separate confirmation. The Windows launcher keeps its 240-second limit.

Studio and Connect show the time left in the Quick Tunnel’s 20-minute application window. They warn when the configured or selected session extends past the route deadline. The global round limit applies to the run across sessions. The coordinator preserves committed checkpoints and accepted updates awaiting commit when a session or gateway ends.

When the session timer reaches zero, select **Resume** to start another session while authorization is valid. **Pause** stops computation and retains approval. In Studio, open **Devices → View device details → Session** to update the versioned duration and scheduling policy. An increase is offered to the participant and takes effect only after they approve it and start a session. A reduction that exceeds the worker’s current consent limits ends that session and releases unfinished work. **Pause worker** prevents new sessions until the founder selects **Request resume**. The participant still chooses whether to resume. **Disconnect worker** ends the session and preserves approval. **Revoke access** invalidates the credential. **Renew authorization** extends access on the same route and keeps the device record. Renew authorization before a longer session if the current expiry would occur first.

### Remote Worker Live View and exports

**Devices** provides Overview, Hardware, Session, Contribution and Connection Details. The dashboard polls every three seconds while visible and updates countdowns between polls. Hardware and latency readings are marked stale when they age out or the worker disconnects. Browser capabilities are browser-reported. CPU or GPU utilization, device temperatures and exact VRAM measurements are unavailable for the browser. Optional native telemetry is shown separately. Shared training uses the FP64 CPU worker. The optional WebGPU comparison uses its own FP32 fixture.

**Export run JSON** covers the run and **Export device JSON** filters to the selected device. Exports include the current checkpoint, round history, accepted, pending and committed updates, committed samples, reported CPU compute, coordinator-accounted worker JSON traffic, and recent sessions, connection events and latency readings. Studio retains up to 120 entries per device for each of these three histories and records latency at most every five seconds. Exports exclude credentials, invitation links and raw hardware details. Historical runs retain existing contributions. Session and telemetry history begins when the monitoring build first runs against that ledger.

## Gateway and trust boundary

```mermaid
flowchart LR
  A[Participant browser] -->|Verified HTTPS| B[Cloudflare Quick Tunnel edge]
  B -->|Outbound tunnel connection| C[cloudflared on coordinator PC]
  C -->|HTTP on loopback| D[Dedicated RUDRA participant gateway]
  D -->|Bounded in-process queue| E[Local authenticated Connect link]
  E -->|Loopback worker protocol| F[Durable FP64 coordinator ledger]
  G[RUDRA Studio on loopback] -->|Founder session and approval| F
```

Cloudflare terminates public HTTPS and may process relayed traffic. The Quick Tunnel route carries the non-sensitive linear regression fixture, enrollment data and short-lived worker credentials. The HTTPS endpoint uses standard certificate and hostname validation. The short HTTP hop is confined to the local host. The public listener uses the exact hostname issued by the Cloudflare process, checks the exact Origin on writes, and only serves the browser assets and approved participant API paths. The coordinator relay, native download and pairing routes, Studio APIs and local files are unavailable through that listener. Server-side authorization is independent of the hostname. The invitation secret is in a URL fragment that the participant page immediately clears. Link creation requires a reachable participant page and an authenticated coordinator link.

Restoring the same active origin after a short interruption allows the browser to reconnect with its existing enrollment. Browser compute uses bounded requests and polling. Quick Tunnels have no uptime commitment, cap in-flight requests and provide no SSE. A permanent gateway can use the existing provider-independent `-Gateway` option. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

## Physical acceptance

Use two consenting physical computers on separate internet connections. Confirm both contribute to at least five committed rounds, record each device's accepted updates and committed samples, and compare the final model to the Python reference. A browser on the coordinator machine can verify the public path and local compute behavior. Physical Transformer training and physical host migration remain gated.

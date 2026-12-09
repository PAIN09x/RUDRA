# RUDRA Studio and the Internet Pilot

## Start Studio

From `C:\INDIAN_AI_LAB`, run:

```powershell
.\scripts\start_rudra_connect.ps1 -Run first_internet_pilot -BrowserOnly -Rounds 50 -InternetPilot
```

The launcher opens loopback Studio. Sign in with the key printed in the local terminal, or use launcher approval when offered. The Internet Pilot switch enables Studio's controls. The founder starts the public route explicitly from **Overview** or **Connect**. The existing **ARJUN Chat** navigation opens local inference. The **Training** section runs local ARJUN separately from the shared FP64 pilot.

If the application-local executable is missing, obtain founder approval for the download and run:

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

Quick Tunnel restarts can change the origin. Existing peer invitations and credentials are revoked when the route retires. Historical device IDs, aliases, updates and contributions remain in the ledger. Restoring the same active origin after a short interruption allows the browser to reconnect with its existing enrollment. A new origin requires a fresh invitation and approval. Browser compute uses bounded requests and polling. Quick Tunnels have no uptime commitment, cap in-flight requests and provide no SSE. A permanent gateway can use the existing provider-independent `-Gateway` option. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

## Physical acceptance

Use two consenting physical computers on separate internet connections. Confirm both contribute to at least five committed rounds, record each device's accepted updates and committed samples, and compare the final model to the Python reference. A browser on the coordinator machine can verify the public path and local compute behavior. Physical Transformer training and physical host migration remain gated.

# RUDRA own network

RUDRA Studio stays on loopback. The coordinator dials a founder-approved HTTPS gateway, and participants open one invitation link in a browser. The standalone gateway relays a fixed set of Connect requests for one coordinator origin. Only the coordinator stores the run ledger, resolves leases, and commits optimizer steps. RUDRA uses no VPN for this route.

## Founder launch

```powershell
.\scripts\start_rudra_connect.ps1 -Run own_network_pilot -BrowserOnly
```

In Studio, open **Connect**, create an invitation for **This computer**, then open it in another tab. Enter a device display name, request access, and approve the device in Studio. On the participant page, consent and select **Connect**. Keep the participant page visible. Run the worker in a separate visible browser window when watching Studio. The default scheduler lets one consented worker process both batches of a round. A second approved worker can join the next round. If an assignee disconnects, the coordinator expires its unfinished lease and the remaining worker can take the same batch. Accepted gradients remain bound to the original epoch, model version and batch. For a longer pilot that leaves time for workers to join, select a fresh run name and pass `-Rounds 50`. Reuse the original run name and round limit to continue its ledger. Use `-FixedSlots` for the previous fixed-slot ledgers.

## One-time gateway setup

Use an approved reachable host with a dedicated DNS name, a browser-trusted certificate for that name, and approved inbound TCP 443. The host can be a Linux server or another machine with a route reachable by both participants. The backend needs Python 3.12 and the shared `psutil` dependency. Run the two foreground services under the gateway administrator's normal service manager for steady use. Keep environment files and certificate keys readable only by the applicable service account.

1. Copy `src/indian_ai_lab` and `deployment/phase05_3/Caddyfile` from the verified revision to the gateway host. Omit local datasets, Studio state and checkpoints. Generate a random 32-byte secret as 64 hexadecimal characters and provision it privately as `RUDRA_GATEWAY_KEY` on the gateway and founder machine. Set `RUDRA_GATEWAY_ORIGIN` to the approved HTTPS origin on the gateway host. Supply the certificate chain path in `RUDRA_TLS_CERT` and its key path in `RUDRA_TLS_KEY`.
2. Run the Gateway on the host from the source root. Set `RUDRA_GATEWAY_BIND` to the approved ingress interface address before starting Caddy. The supplied configuration defaults to loopback. The Gateway backend listens only on `127.0.0.1:18767`. Install the certificate with its full chain and use the host operator's existing renewal process. [Caddy HTTPS configuration](https://caddyserver.com/docs/caddyfile/directives/tls)

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install 'psutil>=6,<8'
   PYTHONPATH=src .venv/bin/python -m indian_ai_lab.connect.gateway --origin "$RUDRA_GATEWAY_ORIGIN" --run own_network_pilot
   caddy run --config deployment/phase05_3/Caddyfile --adapter caddyfile
   ```

3. On the founder machine, set the same `RUDRA_GATEWAY_KEY` and approved `RUDRA_GATEWAY_ORIGIN` in the launcher process environment. Use the same run name at both ends. Studio shows when the authenticated coordinator link is ready. From an authorized browser on the second network, verify the certificate and worker page before sending the invitation. Choose **Approved HTTPS gateway** as the invitation route. The participant needs an existing browser only.

   ```powershell
   .\scripts\start_rudra_connect.ps1 -Run own_network_pilot -BrowserOnly -Gateway $env:RUDRA_GATEWAY_ORIGIN
   ```

Omit `-BrowserOnly` to offer the unsigned Windows launcher built around the pinned embeddable Python archive. Participants can opt in to sharing device-wide CPU, RAM and supported NVIDIA GPU readings. Sharing the Windows hostname requires separate consent. Windows prompts and platform certificate validation still apply. Browser participants can use the consented FP64 CPU Web Worker. The optional WebGPU comparison runs a small FP32 kernel and does not join Transformer training. [Windows CPU timing](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getsystemtimes) · [NVIDIA GPU telemetry](https://docs.nvidia.com/deploy/nvidia-smi/)

## Roles and controls

- **Gateway** serves Connect assets and forwards enrollment and worker messages through authenticated HTTPS polls. Requests have bounded size, time, queues and concurrency. Coordinator responses are matched to single-use exchange IDs. TLS terminates at the approved gateway, so its operator can see the relayed data. Restrict gateway access and avoid enabling request-body or authorization logging.
- **Coordinator** owns checkpoint and model authority. Each commit still consumes two unchanged batch ranges and the existing sample-weighted aggregation. Both original slot workloads and the dynamic scheduler share the same ledger and workload. If the coordinator becomes unreachable, workers stop or pause. Studio retains its existing leadership epoch and fencing controls. Physical host transfer requires a separate durable authority verification.
- **Enrollment** binds a short-lived single-use invitation to the route, workload, mode and policy for a dedicated run. Approval grants one hour of scoped access. The browser saves its enrollment credential locally and keeps the same generated device ID across reconnects. **Renew access** gives the same enrollment another hour when its slot is available. Revocation invalidates credentials and retains contribution history. Alias changes leave authentication and accounting intact.
- **Measurements** count committed contributions from accepted job records joined to the committed round and its epoch. Throughput uses sample counts and elapsed time between commits. Network charts count Connect JSON bytes at the coordinator, with transfer, TLS and HTTP overhead excluded. Browser thread count and application latency are browser-reported. Native hardware and compute durations are worker-reported. Coordinator CPU, GPU, RAM and VRAM are device-wide readings, with Studio RSS and training process memory labeled separately.
- **Local ARJUN** runs in the separate Studio **Training** tab. Choose the approved model and matching device, enter an earlier compatible generation such as `step_000018`, and choose a later absolute optimizer step within the original schedule. Studio forks the checkpoint into a new run and uses the existing full-state resume path. **Graceful stop** requests a checkpoint at the next step boundary. **Resume verified checkpoint** continues the Studio run. The FP64 experiment has no Transformer tokens or validation split. The original 705K pooled FP32 tolerance remains failed.

The current workstation can initiate outbound IPv4 HTTPS. Its active Wi-Fi interface has a private address and no routable IPv6. Router WAN addressing, carrier NAT, inbound reachability and a physical LAN peer remain unverified. A real remote run still requires an approved externally reachable HTTPS origin and a consenting second computer.

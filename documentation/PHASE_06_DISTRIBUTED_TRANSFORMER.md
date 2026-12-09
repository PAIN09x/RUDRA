# RUDRA Connect debug Transformer

The Connect launcher selects the synchronous 22,624-parameter scratch decoder and its pinned original TEAM HIND corpus and tokenizer. The existing SQLite authority assigns document windows and advances the same RUDRA checkpoint and optimizer engine. The 705K ARJUN workload is gated by the original numerical acceptance result. Local ARJUN Chat and its local training controls remain available through their existing launcher.

## Launch and participate

From the repository root, start a fixed-slot five-round pilot.

```powershell
.\scripts\start_rudra_connect.ps1 -Run debug_wan_review -Rounds 5 -DebugTransformer -FixedSlots -InternetPilot
```

Open **Connect**, pause scheduling, and start **Internet Pilot**. After HTTPS readiness, invite Worker A through **This computer** and Worker B through **Approved HTTPS gateway**. Each participant opens their link, requests approval, selects a session within the approved window and consents to compute. Keep both tabs visible. Resume scheduling after both are connected. Internet Pilot expires after 20 minutes. After completion, export the run from **Devices** and stop Internet Pilot. For solo training and boundary-based enrollment, omit `-FixedSlots`. To continue a run, use the same name, round limit and scheduling mode.

The native capability uses the workspace's installed PyTorch environment. Create a **Local PyTorch worker** invitation for **This computer**, approve it, then generate a pairing code. Paste the complete code at the prompt.

```powershell
.\.venv\Scripts\python.exe -m indian_ai_lab.connect.native_decoder --device cpu --seconds 60 --duty 50
```

Use `--device cuda` for a compatible installed CUDA build. The process checks the existing RAM, disk, VRAM and available temperature measurements. Use Ctrl+C to end the session and release unfinished work. The browser path needs a supported browser with Web Workers and Web Crypto. The native capability is operational with the existing project checkout and runtime. Distribution of that capability to remote Windows workers has a separate packaging and security gate.

In Studio **Training**, **Prepare local browser worker** issues a loopback invitation for a free work slot in the current shared run. Open the local worker link, request access, approve the request in **Connect**, and choose and consent to the session in the worker tab. The Training panel shows **Coordinator plus local compute worker** when the loopback session connects. Manage an existing reservation in **Connect**. A browser session can reopen on its existing local route after approval.

Audit a completed run from the repository root. This command reads a SQLite snapshot and checks gradient artifacts and verified checkpoint generations against independent PyTorch references.

```powershell
.\.venv\Scripts\python.exe scripts/verify_phase06_ledger.py runs/debug_wan_review runs/debug_wan_review_audit.json
```

## Manage invitations and sessions

**Worker slots** shows each slot's current reservation and session state, including approved devices that are disconnected. Unused invitations can be cancelled. Pending requests can be approved or declined. Invitations and approvals free the slot when they expire, and past records appear below the slots.

Choose **Reconnect** to renew an existing credential and let the participant reopen Connect on the original device. Choose **Re-invite** if the participant lost their credential or Internet Pilot issued a new HTTPS route. The five-minute replacement link keeps the same device ID and requires fresh enrollment consent and founder approval. Each compute session still requires participant consent.

**Release slot** requires founder confirmation and ends the device's access to that slot. The device ID, contribution history, accepted updates and checkpoints stay with the run. **Stop All Sessions** disconnects current Connect workers and shuts down the Studio-owned Internet Pilot after confirmation. Local approvals remain available for another session, and temporary HTTPS enrollments need a fresh invitation on the next route. Accepted updates remain in the ledger and can commit when the round has all required updates.

## Connect tensor protocol

The v1 capability advertises `scratch_decoder_v1`, `connect_decoder_v1`, the compute backend and F32 SafeTensors representation. The coordinator sends only the leased token windows, model metadata and verified weight file. The worker uses the checkpoint reference as its model cache key. The coordinator keeps the optimizer and training generation private. All worker operations require the existing enrollment credential and session nonce. The tensor operations also require matching run identity, epoch, model version, checkpoint reference, batch slot and attempt.

Control requests remain under the 32 KiB JSON limit. The sender encodes tensor chunks as a network-order four-byte JSON header length, a bounded UTF-8 header and raw bytes. Each chunk carries its offset and SHA-256. The maximum chunk is 24 KiB and the registered artifact limit is 128 KiB. The upload stages one sequential file per live worker, verifies exact offsets and final SHA-256, then checks names, shapes, FP32 dtype and finiteness before linking the artifact by content. Overlap, repetition, stale leases and unauthorized access fail before the staged file becomes a ledger reference. Retrying a completed submission returns the existing receipt. Ending the session removes staged files. A hard process termination can leave an unreferenced staging directory inside the new run.

The gateway uses its existing fixed routes, queue, peer and origin checks. Binary bodies cross the relay without base64. Internet Pilot keeps coordinator relay, Studio, and remote native enrollment and downloads unavailable. Public HTTPS terminates at the temporary gateway. The Connect debug coordinator pins its non-sensitive fixture and tokenizer identities.

## Compute compatibility

| Backend | Scope | Numerical representation |
| --- | --- | --- |
| PyTorch CPU | Debug worker and coordinator reference | FP32 model, loss and gradient sums |
| PyTorch CUDA | Local debug worker with compatible installed CUDA | FP32 model, loss and gradient sums |
| Browser CPU Web Worker | Debug forward and backward pass with no installation | Float64 arithmetic internally, FP32 weights and named gradient sums on the wire |
| Browser WebGPU | Offline debug decoder QKV projection and RMSNorm forward and backward, and the earlier independent linear fixture | FP32 |

The browser backend implements masked causal attention, RoPE, RMSNorm, SwiGLU, tied embeddings and summed cross-entropy. Ending the session aborts pending transfers and terminates the compute Web Worker. Studio reports committed valid tokens, loss, checkpoint identity, and worker-reported compute, serialization and transfer timing. Application byte counts omit HTTP and TLS framing. Browser hardware utilization stays unavailable.

The offline WebGPU comparison consumes the QKV inputs and upstream gradient generated by the PyTorch reference from a verified debug checkpoint. Set the existing Chrome and Playwright QA paths and run the two verification commands below. Keep the QKV fixture inside the ignored `runs/` directory.

```powershell
.\.venv\Scripts\python.exe scripts/verify_phase06_ledger.py runs/debug_wan_review runs/debug_wan_review_audit.json --qkv-fixture runs/debug_qkv_fixture.json
node scripts/verify_phase06_webgpu.mjs runs/debug_qkv_fixture.json runs/debug_qkv_result.json
```

For RMSNorm, create the bounded PyTorch fixture and run the same Chrome harness with the RMSNorm operation selected.

```powershell
.\.venv\Scripts\python.exe scripts/build_decoder_rmsnorm_fixture.py runs/debug_rmsnorm_fixture.json
node scripts/verify_phase06_webgpu.mjs runs/debug_rmsnorm_fixture.json runs/debug_rmsnorm_result.json rmsnorm
```

# TEAM HIND · RUDRA Phase 05.4 physical verification

2026-12-09 · Final read-only audit of `physical_two_pc_joint_qa`

**Phase 05.4 is closed.** `NET05`, `NET06` and `NET09` passed. The founder confirmed that Worker A used the founder’s laptop and Worker B used a separate remote laptop on a different internet connection. The coordinator ledger records distinct browser enrollments with aliases matching those identifications. The ledger establishes worker attribution and application routes. The physical identities and separate internet connections come from the founder.

## Final fixed-slot run

The ledger records scheduler version 1. In each of rounds 1–5, the accepted-job ledger maps one committed update in batch slot 0 to Worker A’s enrolled device and one in batch slot 1 to Worker B’s enrolled device. All ten updates have distinct receipts and are committed. The sample counts sum to 76,801.

| Role | Worker | Recorded route | Committed updates | Committed samples |
| --- | --- | --- | ---: | ---: |
| Founder laptop | `worker_a` | Local browser over loopback | 5 | 47,104 |
| Remote laptop | `worker_b` | Peer browser through the HTTPS pilot | 5 | 29,697 |

The primary checkpoint and its replica matched byte-for-byte for all five committed rounds. The final checkpoint’s SHA-256 was `6e15b0239d1158b696e9f7b2000952f7836b143a7d8acb3155aa091e7a361124`, matching the round 5 and current-run records. Recomputed individual gradient and loss differences were zero for all ten accepted updates. The maximum absolute aggregate-gradient difference was `2.7755575615628914e-17`. Final parameter difference was zero, and the complete final training state matched the Python reference.

Both runs were inspected using read-only SQLite snapshots. The first file fingerprint comparison detected a change during inspection. A fresh audit verified the same results with stable ledger, WAL, endpoint and checkpoint fingerprints across both runs. [Sanitized joint-run audit](physical_acceptance.json)

## Earlier run at round 36

In `physical_two_pc_001`, the founder confirmed that the round 36 screenshots came from the remote participant’s separate physical laptop on its own internet connection. The coordinator measured that laptop’s contributions. The founder workstation hosted the coordinator, and the ledger contains zero rounds in which both computers contributed compute.

The founder’s confirmation applies to the screenshots showing round 36, 503,820 committed samples, 12 logical processors and a browser memory estimate of 16 GiB. The ledger independently records a browser enrollment on the peer route, an alias matching the founder’s identification, 12 browser-reported logical processors, and all accepted assignments attributed to one stable device. The physical laptop and separate connection come from founder confirmation. The 16 GiB estimate comes from the reported screenshot. The earlier round 46 run remains documented as a separate same-machine experiment. [Round 46 evidence](PHASE_05_4_HOTFIX.md)

| Role | Ledger record and route | Accepted updates | Committed updates | Committed samples | Committed rounds with contributions |
| --- | --- | ---: | ---: | ---: | ---: |
| Founder workstation | Coordinator `host_a`. No enrolled browser, registered worker slot or compute route in this run. | 0 | 0 | 0 | 0 |
| Remote participant | Stable device recorded as browser worker `worker_b` on the peer route through the HTTPS pilot. | 73 | 72 | 503,820 | 36 |

Both batches in each of rounds 1–36 belong to the same peer enrollment. The dynamic scheduler can assign both batch slots to one worker. The intersection of the founder’s and peer’s committed round sets is empty. At inspection, the remote session had expired, its route was retired, and its authorization was revoked.

### Pending update and checkpoint

Round 37 has one accepted update, from `worker_b` in epoch 1, batch slot 1 using zero-based numbering, attempt 1. Its 8,192 samples remain outside committed totals. Recomputing that batch from the verified round 36 checkpoint matched the stored gradient sums and loss sum exactly.

The primary and replica for round 36 matched byte-for-byte and passed checkpoint hash and identity validation. The independent pooled Python reference through round 36 matched the complete saved training state, including model, optimizer, scheduler position and data cursor. The maximum parameter difference was zero. The greatest absolute difference in the recorded aggregate gradients was `2.7755575615628914e-17`.

The audit used a SQLite read-only snapshot with `query_only` enabled. It joined accepted jobs to device assignments by round, epoch, batch slot and attempt, then matched committed rounds by round and epoch. The ledger, WAL presence and endpoint fingerprints were unchanged across the audit. The sanitized export omits personal identifiers, invitations, credentials and network addresses. [Machine-readable audit](physical_verification.json)

## Fixed-slot verification procedure

The separate five-round run used fixed worker slots. The earlier run remains at round 36 with its original checkpoint, device identity and pending receipt.

1. Start Studio using a fresh run name. On **Connect**, pause scheduling. Start Internet Pilot and wait for HTTPS readiness.

   ```powershell
   .\scripts\start_rudra_connect.ps1 -Run physical_two_pc_joint_qa -Rounds 5 -BrowserOnly -FixedSlots -InternetPilot
   ```

2. Invite the founder’s browser as **Worker A → This computer**. Invite the remote laptop as **Worker B → Approved HTTPS gateway**. The founder and the remote participant enroll from their own computers. Approve both in Studio, then have each participant select and consent to a session that fits within the remaining gateway window.
3. Confirm that both browser workers appear connected in **Devices**, then resume scheduling. Keep both participant tabs visible. If a session drops, reconnect with the same enrollment while the gateway and authorization are valid.
4. At completion, export the run JSON in **Devices**. Check that the same five round numbers each have one committed update from Worker A and one from Worker B. Record the routes, per-device samples and checkpoint identity. Verify the checkpoint using the existing ledger verifier on the new run.

   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_rudra_connect.py ledger runs\physical_two_pc_joint_qa
   ```

5. Attach sanitized counts and the reference result to the acceptance review. Keep the receipt for round 37 of the original run pending.

The original 705K FP32 tolerance, physical Transformer training and durable physical host handoff remain separate gates. Phase 06 remains unauthorized. [Phase 05.4 acceptance matrix](PHASE_05_4_FINAL_REPORT.md)

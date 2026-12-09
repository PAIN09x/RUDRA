# TEAM HIND · RUDRA Phase 05.4 physical verification

2026-12-09 · Read-only audit of `physical_two_pc_001` from implementation `f5df866`

**Phase 05.4 cannot close yet.** The founder confirmed that the round 36 screenshots came from the remote participant’s separate physical laptop on its own internet connection. The coordinator measured that laptop’s contributions. The founder workstation hosted the coordinator, and the ledger contains zero rounds in which both computers contributed compute.

## Device attribution

The founder’s confirmation applies to the screenshots showing round 36, 503,820 committed samples, 12 logical processors and a browser memory estimate of 16 GiB. The ledger independently records a browser enrollment on the peer route, an alias matching the founder’s identification, 12 browser-reported logical processors, and all accepted assignments attributed to one stable device. The physical laptop and separate connection come from founder confirmation. The 16 GiB estimate comes from the reported screenshot. The earlier round 46 run remains documented as a separate same-machine experiment. [Round 46 evidence](PHASE_05_4_HOTFIX.md)

| Role | Ledger record and route | Accepted updates | Committed updates | Committed samples | Committed rounds with contributions |
| --- | --- | ---: | ---: | ---: | ---: |
| Founder workstation | Coordinator `host_a`. No enrolled browser, registered worker slot or compute route in this run. | 0 | 0 | 0 | 0 |
| Remote participant | Stable device recorded as browser worker `worker_b` on the peer route through the HTTPS pilot. | 73 | 72 | 503,820 | 36 |

Both batches in each of rounds 1–36 belong to the same peer enrollment. The dynamic scheduler can assign both batch slots to one worker. The intersection of the founder’s and peer’s committed round sets is empty. At inspection, the remote session had expired, its route was retired, and its authorization was revoked.

## Pending update and checkpoint

Round 37 has one accepted update, from `worker_b` in epoch 1, batch slot 1 using zero-based numbering, attempt 1. Its 8,192 samples remain outside committed totals. Recomputing that batch from the verified round 36 checkpoint matched the stored gradient sums and loss sum exactly.

The primary and replica for round 36 matched byte-for-byte and passed checkpoint hash and identity validation. The independent pooled Python reference through round 36 matched the complete saved training state, including model, optimizer, scheduler position and data cursor. The maximum parameter difference was zero. The greatest absolute difference in the recorded aggregate gradients was `2.7755575615628914e-17`.

The audit used a SQLite read-only snapshot with `query_only` enabled. It joined accepted jobs to device assignments by round, epoch, batch slot and attempt, then matched committed rounds by round and epoch. The ledger, WAL presence and endpoint fingerprints were unchanged across the audit. The sanitized export omits personal identifiers, invitations, credentials and network addresses. [Machine-readable audit](physical_verification.json)

## Remaining acceptance and minimal live procedure

**NET05 passes** for physical peer enrollment with founder confirmation and ledger corroboration. **NET06 remains blocked** at zero of five jointly committed rounds. **NET09 is partial** because the ledger can attribute one physical worker’s contributions. The open requirement is one run with both physical computers contributing to the same five committed rounds and a verified final checkpoint.

When both participants are available, use a separate five-round run with fixed worker slots. This keeps `physical_two_pc_001` at round 36 with its original checkpoint, device identity and pending receipt.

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

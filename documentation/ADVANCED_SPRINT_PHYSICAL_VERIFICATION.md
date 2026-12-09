# RUDRA physical acceptance checklist

Use this checklist when participants are available and the applicable founder approvals are recorded. Keep run artifacts under `runs/` and share only sanitized verification output. Each worker must explicitly consent to its compute session.

## Two physical debug Transformer workers

1. On the coordinator workstation, choose a fresh run name. Start the five-round fixed-slot debug pilot from the repository root.

   ```powershell
   .\scripts\start_rudra_connect.ps1 -Run advanced_debug_two_pc -Rounds 5 -DebugTransformer -FixedSlots -InternetPilot
   ```

2. Open **Connect** in RUDRA Studio. Pause scheduling and start **Internet Pilot** when both participants are ready. Wait for the HTTPS readiness indicator. Invite Worker A via **This computer** and Worker B via **Approved HTTPS gateway**. Send the remote invitation privately to the second laptop on its independent internet connection.
3. Approve both requests in Studio. On each laptop, choose the approved session policy, consent to compute and keep the browser tab visible. Verify that both slots show distinct connected devices. Resume scheduling. If an invitation expires, use **Re-invite** for that device when available, or issue a fresh invitation from its free slot.
4. Wait for five committed rounds. In **Devices**, verify one committed update per slot in each round, record that the devices are separate physical laptops, and export the sanitized run report. Stop all sessions and the Internet Pilot once the run is complete.
5. From the repository root, verify the committed ledger and reference comparisons. Review the JSON before sharing and keep the original run directory for replay.

   ```powershell
   .\.venv\Scripts\python.exe scripts/verify_phase06_ledger.py runs/advanced_debug_two_pc runs/advanced_debug_two_pc_audit.json
   ```

## Additional gates

| Physical check | Entry condition and evidence |
| --- | --- |
| 705K Transformer | Wait for a passing original pooled FP32 gate or explicit founder acceptance of a measured replacement, plus a registered workload that implements the accepted contract. Record exact contract, checkpoint and run identities, per-device valid targets, committed rounds and independent reference comparison. |
| Optional remote native CPU or CUDA | Wait for a verified Windows package, its published checksum, and approval of the remote native route. Confirm runtime and backend compatibility before consenting. Record the actual advertised backend, accepted updates, hardware support and package version. The current PyTorch Transformer worker pairs over coordinator loopback. |
| Planned physical handoff | Wait for a verified cross-host authority and founder approval of the target coordinator. At a committed boundary verify the full checkpoint on the target, commit a single epoch transition, reject the old coordinator, reconnect workers and compare the final state with the uninterrupted reference. |
| More than two physical workers | Wait for the registered workload's verified membership and scheduling limits. For each independently confirmed device, capture join and leave round, backend, committed valid targets and the resulting checkpoint identity. Use the committed ledger to verify coverage and duplicate handling. |

See the [Phase 06 operating guide](PHASE_06_DISTRIBUTED_TRANSFORMER.md) for controlled reconnect, slot release and local native pairing.

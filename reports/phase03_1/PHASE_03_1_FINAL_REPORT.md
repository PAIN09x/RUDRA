# TEAM HIND ? RUDRA Phase 03.1

The Phase 03.1 engine trains one shared model with two authenticated, independent workers and a durable SQLite authority. It uses the existing environment and preserves the Phase 03 cluster simulation. The experiments run on one workstation. Phase 04 awaits founder authorization.

## Measured training and transfers

- FP64 uninterrupted and migrated runs each committed 30 rounds, 60 updates and 419,850 samples. In the migrated run, worker_a (PID 19708) and worker_b (PID 12204) served host_a (PID 3564) ? host_b (PID 16920) ? host_a (PID 25272). All workers reconnected under epochs 1, 2 and 3.
- The migrated and uninterrupted runs had bitwise-identical weights, momentum, scheduler state, cursor and aggregate gradients. Against the single-process reference, maximum gradient difference was 2.78e-17 at tolerance 1e-12. Weight, optimizer and next-step differences were 0, 3.47e-18 and 0. Validation loss was 6.521208859e-05.
- The round-10 transfer took 0.594 s for a 604-byte generation. The round-20 return took 0.785 s for a 620-byte generation after a simulated thermal warning. Times cover administrator preparation through the target becoming discoverable.
- The migrated run used 134,257 framed loopback bytes, peaked at 166.76 MiB process-tree RSS and observed at least 590.75 MiB available RAM. 2 of 30 rounds had overlapping measured compute intervals. The HTML and JSON record device-wide VRAM when NVML reports it. Both training workloads used CPU.
- Recovery terminated worker PID 9000, reissued the expired lease and acknowledged the duplicate submission without a second update. Coordinator exits 71 and 72 exercised the two commit boundaries. The recovery run finished two rounds with four applied updates.
- PyTorch CPU. Three rounds, 6 updates and 70 samples with sequential CPU workers. Peak tree RSS 561.48 MiB. Maximum parameter difference 4.32e-09, optimizer difference 1.96e-08 and gradient difference 1.79e-08 at tolerance 2e-07.

## Acceptance gates

| Gate | Check | Status | Evidence |
| --- | --- | --- | --- |
| G01 | Phase 03 baseline | PASS | 105 tests before changes. |
| G02 | Durable SQLite round ledger | PASS | Immutable checkpoint verified before the authoritative commit. |
| G03 | Authenticated loopback communication | PASS | Valid worker traffic and wrong-scope, oversized and stale requests tested. |
| G04 | Independent worker processes | PASS | Two registered interpreter PIDs and overlapping gradient calculations measured in the FP64 experiments. |
| G05 | Equal worker weights | PASS | 8,192 and 8,192 samples per round type. |
| G06 | Unequal and partial work | PASS | 12,288/6,144 and 6,144/1,025 sample partitions. |
| G07 | Mathematical equivalence | PASS | Single-process reference, global gradients, state, validation and next step matched within tolerance. |
| G08 | Real PyTorch shared training | PASS | Three rounds using sequential CPU worker processes. |
| G09 | Host A to B | PASS | Round 10, epoch 2. |
| G10 | Host B to A | PASS | Round 20, epoch 3 after a simulated thermal warning. |
| G11 | Migrated versus uninterrupted | PASS | 30 rounds each with bitwise-equal final state and identical aggregate gradients. |
| G12 | Cross-process fencing | PASS | Old host restart, prior epoch work and a stale commit transaction were rejected. |
| G13 | Update and round idempotency | PASS | Identical receipt replay and two crash boundaries produced no duplicate committed work. |
| G14 | Worker crash and reconnect | PASS | Terminated the assigned worker interpreter, reissued the lease and accepted the retry. |
| G15 | Coordinator crash recovery | PASS | Injected exit before SQLite commit and after commit. Final rounds were 1 and 2. |
| G16 | Corrupt migration data | PASS | Corrupt manifest and partial published checkpoint were rejected. |
| G17 | Unauthorized promotion | PASS | Host B without a transfer ticket and worker-scoped admin operations were rejected. |
| G18 | Authority unavailable | PASS | A held write lock stopped the coordinator and left the committed round at zero. |
| G19 | Limits and graceful shutdown | PASS | Preflight failure, bounded frames and clean normal worker exits checked. |
| G20 | Console and offline HTML | PASS | Live process evidence, terminal captures and an offline report generated. |
| G21 | Regression and dependency checks | PASS | 121 tests passed. Ruff and pip check passed. |
| G22 | Private synchronization and CPU CI | PASS | Implementation CPU CI and private remote verified. The archive pins the final head. |
| G23 | Review archive integrity | PASS | ZIP CRC and SHA-256 verification of each packaged entry. |

## Launchers

From the repository root in PowerShell, use a fresh output directory.

~~~powershell
./scripts/run_phase03_1_tests.ps1
./scripts/run_phase03_1.ps1 -OutputRoot runs/phase03_1_founder_demo
./scripts/start_shared_training.ps1 -Mode start -RunDir runs/phase03_1_manual -Rounds 300
./scripts/start_shared_training.ps1 -Mode status -RunDir runs/phase03_1_manual
./scripts/start_shared_training.ps1 -Mode workers -RunDir runs/phase03_1_manual
./scripts/start_shared_training.ps1 -Mode transfer-host -RunDir runs/phase03_1_manual -Target host_b
./scripts/start_shared_training.ps1 -Mode stop -RunDir runs/phase03_1_manual
~~~

Run the manual control commands from a second terminal with the foreground run active. The branch is `feature/phase-03-1-shared-training`, stacked on `feature/phase-03-universal-foundation` at `befdf81`. The local ZIP includes exact remote CI evidence, sanitized terminal captures and per-file checksums. SQLite and both verified file copies depend on the same workstation. Physical-network training, distributed consensus and cross-hardware parity remain unmeasured. [Protocol and recovery contracts](../../documentation/PHASE_03_1_SHARED_TRAINING.md)

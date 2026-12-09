# RUDRA Continuation II acceptance matrix

Newly passed: M02, M04, M05, E04, S01. Historical passes remain recorded in the matrix.

PASS denotes measured evidence for the stated scope. PARTIAL denotes verified pieces with missing acceptance criteria. BLOCKED requires a stated dependency or authorization. SKIPPED denotes work without a new execution or deliverable. Earlier evidence is identified by phase.

| Gate | Status | Evidence |
| --- | --- | --- |
| M01 Historical numerical evidence | PASS | Reproduced the historical seed-101 pooled FP32 and FP64 differences. Phase 05.1 records remain in Git history. |
| M02 Canonical execution contract | PASS | The schema-2 SQLite authority and loopback workers persist the fixed-window contract and ordered contributions. |
| M03 Original 705K pooled FP32 | FAIL | Seed 101 reached `5.929451435804367e-5` absolute error and `1.939446` times the unchanged tolerance at round 3. |
| M04 Multi-round optimizer correctness | PASS | Three real 705K CPU runs and independent references matched gradients and complete AdamW trajectories exactly. The historical pooled criterion is tracked by M03. |
| M05 Checkpoint and RNG continuity | PASS | The real loopback CPU runs rotated authority before committing a pending accepted round and matched model, optimizer, scheduler, cursor and RNG. |
| C01 Browser CPU full Transformer | PASS | The current Chrome rerun committed five rounds and ten updates for 266 valid targets. The independent PyTorch reference audit passed. |
| C02 WebGPU operations | PASS | Continuation II passed debug RoPE masked attention and Q/K/V backward kernels on Intel WebGPU. The historical QKV and RMSNorm passes remain in scope. |
| C03 Full WebGPU Transformer backward | PARTIAL | Three component experiments now cover QKV, RMSNorm and masked RoPE attention. A complete GPU graph and integration remain open. |
| C04 Native CPU | PASS | The installed PyTorch CPU rerun committed three local debug rounds and passed the reference audit. |
| C05 Native CUDA | PASS | The installed GTX 1650 CUDA rerun committed three local debug rounds and passed the reference audit. The first attempt stopped at the existing resource guard. |
| C06 Native package readiness | PARTIAL | The Windows runtime-reuse kit passed CPU/CUDA preflight and the installed CPU worker passed local enrollment. Scoped remote Transformer enrollment is disabled. |
| O01 Performance baseline | PARTIAL | Controlled two-worker Chrome measurements separate startup, worker compute, serialization, transfer and aggregate coordinator time. Full idle and publication accounting remains open. |
| O02 Tensor transport | PARTIAL | Real controlled serial/concurrent browser comparisons and the verified native weight cache are measured. Lossless compression and broader repeated trials remain open. |
| O03 WAN simulation | PARTIAL | A real five-round Chrome run completed under simulated latency, jitter, bandwidth and one recoverable download interruption. Only one full scenario was measured. |
| O04 Adaptive scheduling | SKIPPED | Throughput- and latency-based assignment remains open. |
| O05 Communication-efficient algorithm research | PARTIAL | A bounded Local SGD simulation measured validation loss, drift and serialized bytes under three cadences. A distinct DiLoCo implementation remains open. |
| H01 Durable authority | PARTIAL | The single durable SQLite authority covers the local canonical contract. A physical cross-host external authority is specified but remains unimplemented. |
| H02 Stale coordinator fencing | PASS | Existing local authority rejects stale leadership in the migration and stale-transaction tests. |
| H03 Planned local handoff | PASS | The canonical regression passed local A to B to A handoff while preserving exact gradients, weights and optimizer state. |
| H04 Crash and partition simulations | PARTIAL | Canonical instance restart and stale fences passed. Existing corruption and before/after-commit tests remain. Cross-host partition verification is open. |
| H05 Physical host handoff | BLOCKED | Requires cross-host authority and physical verification. |
| E01 Solo compute | PASS | Existing Connect debug regression exercises one worker claiming both predefined slots. |
| E02 Dynamic joining | PASS | Existing dynamic debug regression exercises slot assignment across a membership change without resetting training. |
| E03 Dropout recovery | PASS | Existing integration tests exercise reassignment, duplicate protection and full-state resume under the supported two-slot topology. |
| E04 One-to-five logical worker simulation | PASS | Six canonical debug rounds exercised one through five logical workers, late entry, safe dropout and reallocation, and exact state against the reference. |
| E05 Five physical computers | BLOCKED | Requires compatible scheduling and five consenting physical participants. |
| S01 Studio start and resume | PASS | Chrome created, trained, closed and reopened an allowed Studio-managed loopback run at the same checkpoint. Gated workload admission is covered separately. |
| S02 Coordinator plus local worker | PARTIAL | Coordinator-only and the existing consented local browser flow are available. Direct native self-launch remains open. |
| S03 Session and invitation management | PASS | Existing Studio regression coverage includes cancellation, reconnect, re-invite, release and stop controls. |
| S04 Actual contribution telemetry | PASS | Phase 06 browser and native evidence includes committed valid targets, compute and payload counters. |
| S05 Actionable recovery controls | PARTIAL | Shared local close and recovery were verified with browser and regression evidence. Broader compatible artifact selection and native lifecycle remain open. |
| F01 Model registry | PARTIAL | Versioned planning catalog reuses the decoder's exact parameter formula and existing presets. A runtime research registry covering additional architectures remains open. |
| F02 Resource and scaling estimates | PASS | Measured formula validation for existing architectures and explicit FP32 byte estimates for five sizes, including activation components and transport. Larger sizes are planning-only. |
| F03 Dataset factory readiness | PARTIAL | Pinned license evidence and manifests were verified. The bounded cross-split similarity probe flagged zero of 159 eligible pairs. Expanded ingestion and contamination coverage remain open. |
| F04 Multilingual tokenizer evaluation | PASS | The version-2 fixed suite evaluated 28 probes across eight categories against both unchanged tokenizer identities. |
| F05 Reproducible evaluation framework | PARTIAL | Pinned held-out loss, repeatable completion, train-to-test gap, and small coding and arithmetic diagnostics are reproducible. A broader generalization study remains open. |
| P01 Two physical debug Transformer workers | BLOCKED | Participants unavailable. Phase 06 invitations expired before enrollment. |
| P02 Five physical jointly committed Transformer rounds | BLOCKED | Requires P01 and verified per-slot contributions across all five rounds. |
| P03 Physical 705K Transformer | BLOCKED | The original criterion failed. A passing original gate or a founder-approved replacement and registered implementation are required. |
| P04 Remote native CPU or CUDA | BLOCKED | Requires validated native distribution and an approved remote route with consenting physical participants. |
| P05 Physical dynamic host migration | BLOCKED | Requires validated cross-host authority and participating devices. |
| P06 Multi-PC sustained training | BLOCKED | Requires the verified workload, eligible devices and consenting participants. |

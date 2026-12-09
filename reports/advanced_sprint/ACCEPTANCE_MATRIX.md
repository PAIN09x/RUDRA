# RUDRA advanced sprint acceptance matrix

PASS denotes measured evidence for the stated scope. PARTIAL denotes verified pieces with missing acceptance criteria. BLOCKED requires a stated dependency or authorization. SKIPPED denotes work without a new execution or deliverable. Earlier evidence is identified by phase.

| Gate | Status | Evidence |
| --- | --- | --- |
| M01 Historical numerical evidence | PASS | Reproduced the historical seed-101 pooled FP32 and FP64 differences. Phase 05.1 records remain in Git history. |
| M02 Canonical execution contract | PARTIAL | Versioned single-window CPU reference with pinned operation order and token coverage. Worker execution under this contract remains experimental. |
| M03 Original 705K pooled FP32 | FAIL | Seed 101 reached `5.929451435804367e-5` absolute error and `1.939446` times the unchanged tolerance at round 3. |
| M04 Multi-round optimizer correctness | PARTIAL | Measured AdamW moments and effective updates over three rounds for three seeds. The new canonical arm ran in a single CPU process. |
| M05 Checkpoint and RNG continuity | PARTIAL | Earlier Phase 06 debug checkpoint replay was exact. This sprint's new 705K canonical reference did not exercise persistent canonical replay. |
| C01 Browser CPU full Transformer | PASS | The current Chrome rerun committed five rounds and ten updates for 266 valid targets. The independent PyTorch reference audit passed. |
| C02 WebGPU operations | PASS | Intel WebGPU RMSNorm forward, input gradient and weight gradient passed. Phase 06 also verified QKV. |
| C03 Full WebGPU Transformer backward | PARTIAL | QKV and RMSNorm operate on GPU in verified experiments. End-to-end WebGPU training remains incomplete. |
| C04 Native CPU | PASS | The installed PyTorch CPU rerun committed three local debug rounds and passed the reference audit. |
| C05 Native CUDA | PASS | The installed GTX 1650 CUDA rerun committed three local debug rounds and passed the reference audit. The first attempt stopped at the existing resource guard. |
| C06 Native package readiness | PARTIAL | The lightweight Windows package is scoped to the FP64 worker. The Transformer worker uses the installed local runtime, and remote onboarding remains gated. |
| O01 Performance baseline | PARTIAL | Phase 06 measured end-to-end browser, transfer, payload and compute timing. A full per-stage timing decomposition remains open. |
| O02 Tensor transport | PARTIAL | Added two bounded concurrent, individually verified browser chunk reads. Virtual latency scenarios quantify the effect of overlapping request RTT. |
| O03 WAN simulation | PARTIAL | Deterministic download-only tests for four RTT and bandwidth pairs, interruption, corruption, out-of-order chunks and cache reuse. Full worker sessions under network simulation remain open. |
| O04 Adaptive scheduling | SKIPPED | Throughput- and latency-based assignment remains open. |
| O05 Communication-efficient algorithm research | SKIPPED | Local SGD and DiLoCo prototypes and convergence comparisons remain open. |
| H01 Durable authority | PARTIAL | Existing durable SQLite authority covers local processes. Cross-host authority design and verification remain open. |
| H02 Stale coordinator fencing | PASS | Existing local authority rejects stale leadership in the migration and stale-transaction tests. |
| H03 Planned local handoff | PASS | The 180-test Windows rerun passed the existing A → B → A regression and its exact reference comparison. The starting suite reached epoch 3 and timed out at committed round 26. |
| H04 Crash and partition simulations | PARTIAL | Existing local tests cover checkpoint corruption, crashes before and after commit, and stale transactions. New full partition simulations remain open. |
| H05 Physical host handoff | BLOCKED | Requires cross-host authority and physical verification. |
| E01 Solo compute | PASS | Existing Connect debug regression exercises one worker claiming both predefined slots. |
| E02 Dynamic joining | PASS | Existing dynamic debug regression exercises slot assignment across a membership change without resetting training. |
| E03 Dropout recovery | PASS | Existing integration tests exercise reassignment, duplicate protection and full-state resume under the supported two-slot topology. |
| E04 One-to-five logical worker simulation | SKIPPED | The tested implementation covers one or two workers. A three-to-five worker simulation remains open. |
| E05 Five physical computers | BLOCKED | Requires compatible scheduling and five consenting physical participants. |
| S01 Studio start and resume | PARTIAL | Existing local training controls start and resume. Shared run creation still uses the Connect launcher. |
| S02 Coordinator plus local worker | PARTIAL | Chrome verified the Studio action from coordinator-only status through a consented local browser session. Native self-launch and full shared run creation remain open. |
| S03 Session and invitation management | PASS | Existing Studio regression coverage includes cancellation, reconnect, re-invite, release and stop controls. |
| S04 Actual contribution telemetry | PASS | Phase 06 browser and native evidence includes committed valid targets, compute and payload counters. |
| S05 Actionable recovery controls | PARTIAL | Existing invitation recovery plus local slot diagnostics. Full checkpoint, backend and transfer recovery UX remains open. |
| F01 Model registry | PARTIAL | Versioned planning catalog reuses the decoder's exact parameter formula and existing presets. A runtime research registry covering additional architectures remains open. |
| F02 Resource and scaling estimates | PASS | Measured formula validation for existing architectures and explicit FP32 byte estimates for five sizes, including activation components and transport. Larger sizes are planning-only. |
| F03 Dataset factory readiness | PARTIAL | Reused approved existing fixtures and tokenizer identities. No new dataset or contamination study ran. |
| F04 Multilingual tokenizer evaluation | PASS | Two existing tokenizers round-tripped all fixed probes. Reported English, Gujarati, Hindi, code and math fragmentation and single-byte token use. |
| F05 Reproducible evaluation framework | PARTIAL | Existing held-out loss and generation plus a fixed tokenizer diagnostic. Coding, arithmetic, memorization and instruction evaluations remain open. |
| P01 Two physical debug Transformer workers | BLOCKED | Participants unavailable. Phase 06 invitations expired before enrollment. |
| P02 Five physical jointly committed Transformer rounds | BLOCKED | Requires P01 and verified per-slot contributions across all five rounds. |
| P03 Physical 705K Transformer | BLOCKED | The original criterion failed. A passing original gate or a founder-approved replacement and registered implementation are required. |
| P04 Remote native CPU or CUDA | BLOCKED | Requires validated native distribution and an approved remote route with consenting physical participants. |
| P05 Physical dynamic host migration | BLOCKED | Requires validated cross-host authority and participating devices. |
| P06 Multi-PC sustained training | BLOCKED | Requires the verified workload, eligible devices and consenting participants. |

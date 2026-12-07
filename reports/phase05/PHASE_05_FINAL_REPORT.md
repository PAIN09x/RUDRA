# TEAM HIND · Phase 05 founder review

RUDRA committed Transformer rounds and transferred the debug run between independent local coordinator processes. ARJUN Chat and RUDRA Studio ran against the existing scratch model and training engine. The lightweight private pilot passed TLS verification on one workstation. Physical connectivity, two-PC training, and physical coordinator transfer remain open.

## Phase 04.1

| Measurement | Debug decoder | Initial decoder |
| --- | ---: | ---: |
| Trainable parameters | 22,624 | 705,408 |
| Committed CPU rounds | 3 | 3 |
| Valid target exposures | 159 | 172 |
| Maximum pooled-reference gradient delta across rounds | 7.45e-8 | 4.85e-5 |
| Final pooled-reference model delta | 2.52e-7 | 5.93e-5 |
| Final pooled-reference AdamW tensor delta | 7.45e-9 | 8.03e-7 |
| Validation loss | 5.95475 | 6.13183 |
| Full checkpoint size | 316,999 bytes | 8,520,659 bytes |

Two sequential independent workers tabulated valid-token gradient sums from the same model version. The coordinator committed complete AdamW, scheduler and data state. Both pooled-reference gradients passed the combined absolute 3e-5 and relative 1e-3 check. The larger model's final and next-step weights exceeded the separate model-state criterion of absolute 2e-5 and relative 1e-3. Its optimizer tensors and scheduler passed.

Debug Host A → B → A advanced epochs 1 → 2 → 3 at rounds 1 and 2, with the source stopped before each promotion. Compared with uninterrupted execution, model and AdamW tensors matched bit-for-bit. Scheduler, RNG, cursor and optimizer metadata matched. Two prior-epoch tensor submissions were rejected, three identical retries returned their existing acceptance IDs, and the two prior coordinator restarts were fenced. The final run sampled 1,218.02 MiB peak process-tree RSS and 330.71 MiB minimum available RAM.

A separate decoder run recovered from coordinator crashes immediately before and after commit. Interrupted replication and an intentionally corrupted checkpoint both kept authority at epoch 1. A verified retry advanced to epoch 2. The recovered state contained two committed rounds, four accepted updates and scheduler step 2.

## Lightweight private network

The disposable loopback pilot negotiated TLS 1.3 and committed five rounds, ten updates and 76,801 assigned samples. Its state matched the local reference exactly. The framed application exchanged 22,991 bytes. An untrusted CA, a reused invitation and a revoked worker credential were rejected. The test disconnected one worker and reconnected it using its enrolled key.

Two physical computers require the founder's approved overlay, participation from the friend PC, a pinned CA and an invitation per slot. The portable Windows x64 package ships the CPU workload and a pinned, hashed dependency. The private pilot uses a single initial coordinator. Physical transfer remains disabled until RUDRA has durable source relinquishment or independent fencing. Physical Transformer training remains gated.

## Browser and engine

The 705,408-parameter CPU checkpoint at step 24 generated 20 tokens for “The village library.” The saved completion was “ssssssssssssssssssss.” This is experimental base completion. Saved history remains local, and the generator receives only the active prompt.

Chrome exercised local sign-in, streamed real tokens, cancelled a separate request after its first token, opened and searched saved history, showed checkpoint metadata and generation settings, switched themes, navigated Studio and verified a tokenizer round trip. Studio started a fresh CPU training run, stopped at committed step 1 and resumed to step 2. Studio's worker controls were verified against a local authority using a confirmed round and epoch.

The measured web process RSS was 170.53 MiB before inference and 428.06 MiB afterward. Available RAM was 909.93 MiB after the CPU generation. A separate cold service snapshot recorded 28.32 MiB RSS before PyTorch initialized. A low-RAM training launch was rejected before creating a training process.

[1920 × 1080 dark](screenshots/arjun-1920x1080.png) · [1366 × 768 light](screenshots/arjun-1366x768-light.png) · [820 × 1180 tablet](screenshots/studio-tablet-820x1180.png) · [390 × 844 mobile](screenshots/arjun-mobile-390x844.png)

| Area | Verified behavior |
| --- | --- |
| ARJUN Chat | Actual base completion and cancellation, local chat persistence, search, rename, delete, checkpoint selector and sampling controls |
| Studio Overview and Training | Real RAM, GPU, process memory, training loss, validation loss, bounded job submission, committed stop and verified resume |
| Studio Workers | Local authority state, pause, transfer confirmation and stale boundary rejection. Private enrollment and revocation were verified over loopback |
| Studio Artifacts | Approved corpus provenance and split counts, tokenizer round trip, model registry and available local evidence |

Launch with .\scripts\start_arjun_web.ps1. If PowerShell policy blocks scripts, use .\.venv\Scripts\python.exe -m indian_ai_lab.web.server --open-browser. The service prints its bound 127.0.0.1 URL and a temporary local sign-in key. The review JSON carries the measured browser and training resource use.

## Acceptance

| Gate | Result | Evidence or dependency |
| --- | --- | --- |
| A01 | PASS | All 139 baseline tests passed in the split regression run. |
| A02 | PASS | Bounded binary round trip and actual multi-megabyte SafeTensors exchange. |
| A03 | PASS | Real three-round persistent runs on both decoder sizes. |
| A04 | PASS | Per-slot valid-token coverage and pooled-reference gradient checks. |
| A05 | PASS | Full immutable optimizer, scheduler and cursor state committed with the ledger. |
| A06 | PASS | Debug local A → B → A with each source stopped. |
| A07 | PASS | Debug migrated and uninterrupted full states compared with exact tensor equality. |
| A08 | PASS | Prior epochs and stale coordinator restarts rejected. Identical updates acknowledged without reapplication. |
| A09 | PASS | Truncated, overlapping, corrupted and oversized binary chunks rejected. |
| N01 | PASS | Verified TLS 1.3 and rejected untrusted CA on loopback. |
| N02 | PASS | Expiring one-time invitation, address binding, role scoping and revocation. |
| N03 | PASS | ZIP checks, extracted module entry, pinned wheel hash and PowerShell syntax verified locally. |
| N04 | BLOCKED | This session had no approved friend endpoint or local overlay address. |
| N05 | BLOCKED | No physical two-PC workload ran. |
| N06 | BLOCKED | Durable cross-host authority transfer is unimplemented. |
| N07 | BLOCKED | No physical transfer with the initial coordinator disconnected. |
| N08 | BLOCKED | Local reconnect passed. Physical path interruption remains untested. |
| W01 | PASS | Original responsive Chat and Studio UI. |
| W02 | PASS | The verified Phase 04 checkpoint generated real output. |
| W03 | PASS | Streamed token events and a separate stop request. |
| W04 | PASS | SQLite history persisted across sessions. Rename, search and deletion passed targeted tests. |
| W05 | PASS | The allowlisted CPU checkpoint passed identity and tokenizer validation. |
| W06 | PASS | Actual machine, GPU and training telemetry. |
| W07 | PASS | Controlled real CPU training and committed stop/resume. |
| W08 | PASS | Local monitoring and confirmed transfer API. Physical transfer controls stay disabled. |
| W09 | PASS | Tokenizer round trip and registered checkpoint metadata. |
| W10 | PASS | Experimental base-completion status and unsupported capabilities disclosed. |
| W11 | PASS | Bound loopback Host checks, login, Origin and CSRF, request size and static-scope checks. |
| W12 | PASS | Runtime budget sampled and a low-RAM training launch rejected. |
| W13 | PASS | Chrome desktop, tablet and mobile verification and screenshots. |
| Q01 | PASS | 148 local tests across two isolated CUDA cases and the remaining suite. A later shared-coordinator and web-boundary rerun passed all 14 selected checks. |
| Q02 | PASS | Ruff, pip check and Node syntax checks. |
| Q03 | PASS | Source commits synchronized to the verified private repository. |
| Q04 | PASS | CPU CI passed on the Phase 04.1 and Phase 05 source branches. |
| Q05 | PASS | Review archive contents and the SHA-256 manifest were checked after building. |

Source CI passed for 46e7a16 on feature/phase-04-1-transformer-distributed and 1b17a42 on feature/phase-05-private-network-web. Final Phase 05 CPU CI reported 144 passed and four CUDA cases deselected. [Phase 04.1 CPU CI](https://github.com/PAIN09x/RUDRA/actions/runs/47791705373) · [Phase 05 CPU CI](https://github.com/PAIN09x/RUDRA/actions/runs/47793537806)

The first review-commit run exposed a timing race in the original recovery fixture. The coordinator could hit its injected crash before recording the retry. The fixture now waits for a real replay acknowledgment before the second worker can trigger the crash. All 14 selected shared-training and web-boundary tests passed locally with the fix. [Initial review CI](https://github.com/PAIN09x/RUDRA/actions/runs/47794175836)

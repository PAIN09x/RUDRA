# TEAM HIND · RUDRA Phase 05.1 founder review

Local verification is ready for founder review. The full 705,408-parameter decoder passed local coordinator migration. The original FP32 pooled-reference weight criterion failed again. The first physical pilot needs overlay setup on both computers and is limited to the lightweight workload.

## Numerical findings

The Phase 05 baseline was `03f8ab94a44b5cd39f0173873682213b108e7afb`. The verified historical corpus and tokenizer fingerprints were `02da9d9a1095589ad7c9f6dabd3c6943494213ef61b5b2ccbd7705a250302bab` and `63d01dd50a97c8fb9421d288e9e8e1525c413ab81b05213aff809f589efffd44`. The debug experiment previously covered 159 valid targets with a maximum final weight delta of approximately `2.52e-7`. This phase reran the historical 705K settings and committed 172 targets across worker slots `30/32`, `6/44`, and `32/28`.

| Round | FP32 gradient error at the same weights | FP32 gradient error on independent trajectories |
| --- | ---: | ---: |
| 1 | 2.5331974e-7 | 2.5331974e-7 |
| 2 | 1.3411045e-7 | 1.6737438e-5 |
| 3 | 3.5762787e-7 | 4.8495829e-5 |

Batch shape and the placement of FP32 loss normalization both contributed to the gradient differences. The largest same-state gradient difference was in the tied embedding. The largest first-step optimizer difference was in `blocks.0.qkv.weight`. Clipped gradients at the affected coordinate were approximately `−3.671e-9` and `−3.138e-9`. AdamW with `ε=1e-8` predicts a `5.92952e-5` update difference there, matching the measured `5.92954e-5`. The corresponding predicted gaps for `ε=1e-7` and `1e-6` were `9.96e-6` and `1.06e-6`. These predictions are controlled sensitivity checks. Production epsilon and tolerances are unchanged.

The historical maximum final FP32 weight delta of `5.929451435804367e-5` reproduced exactly. It was `1.939` times the local `atol=2e-5`, `rtol=0.001` allowance at the most affected coordinate. The final optimizer delta against the pooled reference was `8.0254e-7`. The persistent CPU workers and coordinator matched the separately computed partition-matched model and optimizer state. The FP64 same-initialization comparison reduced the final weight difference to `2.10675e-13`. FP64 intermediate accumulation was already in production. Using FP32 instead for the accumulation changed the original same-state gradients by at most `5.96e-8` and would not address the downstream AdamW sensitivity.

| Seed, eight rounds | FP32 final max absolute weight delta | FP64 final max absolute weight delta | Peak FP32 final tolerance ratio |
| --- | ---: | ---: | ---: |
| 101 | 6.68429e-5 | 2.10203e-13 | 2.196 |
| 202 | 4.19188e-5 | 6.27623e-14 | 1.032 |
| 303 | 3.52357e-5 | 1.11702e-13 | 0.858 |

The included JSON contains each tensor's absolute and relative L2 error, validation losses, effective update deltas, clipping norms, moment differences and scheduler observations. These runs use CPU evaluation mode with zero dropout and verified token coverage. [Derivation and verification method](../../documentation/PHASE_05_1_DECODER_NUMERICS.md)

## Local migration and physical networking

The same-machine migration used independent A → B → A coordinator processes and reached epochs 1 → 2 → 3. Model weights and optimizer tensors matched the uninterrupted run bit-for-bit. Scheduler, RNG, cursor, model and run identifiers, tokenizer fingerprint, membership version, committed history and accepted contribution identities matched where expected. The two measured transfer windows were 4.07 and 4.81 seconds at rounds 1 and 2. The final generation was 8,520,659 bytes. The migration tested two stale worker submissions, two stale coordinator restarts and three idempotent duplicate acknowledgments. All AdamW step counters and the scheduler reached step 3 exactly once per round. Separate recovery checks held epoch 1 during interrupted or corrupted replication and preserved the end of round 2 after a committed crash.

The private pilot exercised TLS 1.3 loopback on one PC, committing five rounds and ten updates, with wrong-CA rejection, invitation replay rejection, revocation and reconnect. The versioned worker archive was imported from its own extraction and validated against the manifest. The Windows TLS provisioner verified its restricted directory and a disposable test certificate. Issuing the real TLS configuration requires the founder overlay IPv4 and the friend's separately assigned IPv4. No actual overlay or friend-PC connection was exercised. The same-machine authority uses one local SQLite database. Physical authority, safe restart from a stale copy on another PC, and physical coordinator transfer remain blocked. [Friend-PC setup and authority assumptions](../../documentation/PHASE_05_1_VERIFICATION.md)

## ARJUN and RUDRA Studio

Chrome recorded seven actual views and a short browser walkthrough. ARJUN's updated layout preserves search, saved chats, generated text, streaming, copy and regeneration. The verified model streamed 20 real tokens and the stop check cancelled after a streamed token. Base completion remains the default. The bounded history probe counted five prompt tokens, 40 historical tokens and 83 tokens available in a 128-token context. RUDRA Studio now shows live resource charts, historical losses, actual topology and committed worker contributions. Its training probe stopped at step 1 and resumed to step 2. The actual PowerShell launcher verified console approval, one-time session redemption, replay rejection and logout. The fallback key works through the existing manual sign-in.

| Sampled resource | Phase 05 | Phase 05.1 |
| --- | ---: | ---: |
| Web RSS before inference | 170.53 MiB | 50.34 MiB |
| Web RSS after inference | 428.06 MiB | 681.99 MiB |
| Idle Web RSS after cache eviction | Unmeasured | 142.32 MiB |
| Studio training sampled peak tree RSS | Unmeasured in this harness | 762.04 MiB |
| Local 705K migration sampled peak tree RSS | Unmeasured | 1,152.18 MiB |

The warm measurement increased in this run. The test recorded eviction and the measured idle RSS. The 705K migration stayed above the existing RAM floor with a minimum sampled 261.73 MiB available. Worker compute now loads the dataset, tokenizer and model without allocating AdamW state. The web server reads NVML telemetry without importing PyTorch for sensor access. Resource measurements reflect individual runs on the 7,975 MiB host with a 4 GiB GTX 1650.

The final local regression passed 149 tests, including the two isolated CUDA cases. The private source CI passed 145 CPU tests with four CUDA cases deselected. The source branch is `feature/phase-05-1-distributed-hardening`. [Private source CI](https://github.com/PAIN09x/RUDRA/actions/runs/47816777460)

## Acceptance gates

| Gate | Status | Evidence |
| --- | --- | --- |
| M01 | PASS | The historical three gradient deltas and final FP32 weight delta reproduced. |
| M02 | PASS | FP32 execution-order effects and first-step AdamW epsilon sensitivity were isolated. |
| M03 | PASS | Same-state, independent-trajectory and persistent checkpoint comparisons were recorded. |
| M04 | FAIL | The final FP32 pooled-reference comparison exceeded the original tolerance. |
| M05 | PASS | Three seeds ran for eight rounds with per-tensor scale-aware metrics. |
| M06 | PASS | The full 705K model completed same-machine A → B → A across three commits. |
| M07 | PASS | Final optimizer tensors and metadata, scheduler and cursor matched the uninterrupted run. |
| M08 | PASS | Two stale submissions were rejected and three replayed submissions were acknowledged idempotently. |
| H01 | BLOCKED | A physical cross-host authority design has yet to meet the deployment safety requirements. |
| H02 | BLOCKED | Local stale coordinator fencing passed. Physical restart with stale authority still needs verification. |
| H03 | BLOCKED | Local interrupted replication recovery passed. Physical handoff remains disabled. |
| H04 | BLOCKED | The local unavailable-authority regression passed. A deployed physical authority is required. |
| N01 | PASS | Windows x64 worker v1.1 passed archive, manifest and isolated import checks. |
| N02 | PASS | TLS 1.3 loopback and certificate, enrollment, replay and revocation checks passed. |
| N03 | BLOCKED | The friend PC's overlay setup and approved endpoints are pending. |
| N04 | BLOCKED | The verified lightweight workload is ready for the first two-PC run. |
| N05 | BLOCKED | A private tensor path, two-PC access and the applicable mathematical acceptance are required. |
| N06 | BLOCKED | Planned physical transfer requires durable cross-host fencing. |
| N07 | BLOCKED | Original-host disconnect after handoff requires deployed physical authority. |
| N08 | BLOCKED | Physical interruption and reconnect require the configured second PC. |
| W01 | PASS | Chrome recorded ARJUN V2 with original mark, navigation, settings and responsive layout. |
| W02 | PASS | The founder launcher established a session through short-lived local approval and rejected replay. |
| W03 | PASS | The approved real checkpoint streamed and cancelled inference. |
| W04 | PASS | Token-budget and history UI use the application's actual tokenizer and context limit. |
| W05 | PASS | Studio rendered measured resource charts and verified step-boundary training stop and resume. |
| W06 | PASS | Studio rendered registered local pilot nodes and the committed contribution ledger. |
| W07 | PASS | The authenticated, confirmed same-machine host request is supported by the real authority. |
| W08 | PASS | Physical transfer is disabled in Studio and the private coordinator supports the lightweight task. |
| W09 | PASS | Chrome verified desktop, tablet and 390-pixel-wide mobile layouts. |
| W10 | PASS | Host, Origin and CSRF checks, logout, request bounds and idle eviction were exercised. |
| Q01 | PASS | 149 local tests passed across the regular suite and isolated CUDA checks. |
| Q02 | PASS | Targeted auth, context, local migration and TLS checks passed. |
| Q03 | PASS | Both isolated CUDA resume cases executed. |
| Q04 | PASS | Ruff, dependency consistency and JavaScript syntax passed. |
| Q05 | PASS | The scoped and audited implementation was pushed to the private RUDRA repository. |
| Q06 | PASS | Private CPU CI succeeded for source commit `3d696e0a808a55c62f80c518d3993284f3dc1768`. |
| Q07 | PASS | The review ZIP includes source, tests, numerical and migration evidence, sanitized CI metadata, screen captures and verified SHA-256 hashes. |

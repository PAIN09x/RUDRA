# TEAM HIND · RUDRA Phase 04 final report

Phase 04 completed the local scratch-trained decoder and the bounded local tensor bridge. The standalone model trains, resumes and generates on CPU and the GTX 1650 in FP32. Coordinator migration for Transformer state remains blocked on integration with the existing shared-training authority.

## Corpus and configuration

The new pretraining corpus contains 24/3/4 train/validation/test documents and 6,796/221/295 UTF-8 bytes. It uses original English, educational, Python, Hindi and Gujarati examples and the approved pinned BSD Python subset. Instruction data remains outside the experiment. The training-only BPE learned 512 IDs.

- Dataset fingerprint `02da9d9a1095589ad7c9f6dabd3c6943494213ef61b5b2ccbd7705a250302bab`.
- Tokenizer fingerprint `63d01dd50a97c8fb9421d288e9e8e1525c413ab81b05213aff809f589efffd44`.
- Initial preset used width 128, 3 blocks, 4 attention heads, SwiGLU width 384, tied weights, training context 32 and maximum generation context 128. Both runs used micro-batch 2, accumulation 2, dropout 0.05 and a 24-step AdamW schedule.
- The corpus has 2,506 distinct eligible training positions, including EOS targets. The exposure counts below include repeats.

## Measured experiments

| Device | Parameters | Valid targets | Training s | Targets/s | Train loss at step 0 | Final train loss | Initial val loss | Final val loss | Test loss | Test perplexity | Checkpoint bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 705,408 | 2,634 | 2.3529 | 1,119.4700 | 6.2601 | 5.3617 | 6.2186 | 5.5187 | 5.7486 | 313.7614 | 8,521,585 |
| GTX 1650 | 705,408 | 2,634 | 3.4421 | 765.2300 | 6.2601 | 5.3549 | 6.2186 | 5.4865 | 5.6650 | 288.5931 | 8,521,617 |

Training runtime excludes the initial safety probe. Loss measures cross-entropy in nats. Held-out evaluation used a fixed small test split after training. These results characterize the bounded corpus experiment.

| Device | Preflight free RAM (MiB) | Preflight free VRAM (MiB) | Peak sampled process RSS (MiB) | Peak CUDA allocated (MiB) | Peak CUDA reserved (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 864.1000 | — | 634.2000 | — | — |
| GTX 1650 | 837.2000 | 3,299.3000 | 1,170.2100 | 77.5250 | 80.0000 |

Each first-update probe ran real forward, backward and AdamW operations and restored step zero. Estimates and final learning rates are in the machine-readable summary. Earlier single-invocation QA attempts stopped at 109.8 MiB and 142.7 MiB available RAM. The QA launcher isolates the fresh CUDA subprocess test in a separate pytest process and keeps the 256 MiB floor. After a Windows file-lock failure during a corpus fixture rebuild, the decoder unit tests reuse one read-only corpus fixture. The isolated one-document experiment reduced train loss from 5.5864 to 0.0262 after 100 steps. Held-out validation loss for that experiment was 4.2864.

## Checkpoint continuation and sampled text

Both device runs resumed step 12 in a fresh process. At step 24 the maximum absolute model and optimizer tensor differences were 0.0 on each device. Scheduler, RNG and cursor metadata matched exactly. The first post-resume step had zero recorded loss difference. Separate tests compared the entire generation immediately after the first resumed update.

The offline report and machine-readable summary contain actual fixed-prompt English, Python and Hindi completions. The short training and small corpus limit fluency and generalization.

## Shared tensor bridge

Two independent CPU interpreters ran sequentially and contributed valid-target counts [6, 32] using payloads of [107560, 107560] bytes. The largest absolute gradient difference from a single-process pooled batch was 8.94e-08. The comparison exchanged numbered chunks through local files. Integration with the persistent coordinator requires a tensor-aware commit and state-transfer adapter.

## Acceptance gates

| Gate | Scope | Result | Evidence |
| --- | --- | --- | --- |
| G01 | Phase 03.1 baseline | PASS | 121 tests passed on the verified base 5924fb8. |
| G02 | Repository handoff | PASS | Existing workspace, expected ancestry, private origin and virtual environment verified. |
| G03 | Configurable Transformer | PASS | FP32 decoder with RMSNorm, RoPE, causal attention, SwiGLU and optional tying. |
| G04 | Initialization and parameter count | PASS | Actual initial model count 705,408. Seeded initialization and tied/untied counts tested. |
| G05 | Causality and padding | PASS | Future-token isolation, key padding and finite all-masked queries tested. |
| G06 | Next-token data | PASS | BOS/EOS alignment, explicit masked pads and document boundaries tested. |
| G07 | Train-only BPE | PASS | 512 IDs learned using 24 train documents. |
| G08 | Data compatibility | PASS | Corpus and tokenizer fingerprints pinned. Same-size mismatched tokenizer rejected. |
| G09 | Valid-token accumulation | PASS | Unequal target counts reproduced pooled gradients within tolerance. |
| G10 | CPU training | PASS | 24 committed steps and 2,634 targets. |
| G11 | CUDA training | PASS | 24 committed FP32 steps on the GTX 1650. |
| G12 | Controlled memorization | PASS | Train loss 5.5864 to 0.0262 on one document. |
| G13 | Held-out evaluation | PASS | Explicit test evaluation over 4 documents. Test results are limited to this small fixture split. |
| G14 | Complete checkpoints | PASS | Verified SafeTensors weights and AdamW tensors, scheduler, RNGs, cursor and identity metadata. |
| G15 | Fresh-process resume | PASS | Exact weights, AdamW tensors and metadata on CPU and CUDA. Tests verify the first resumed update. |
| G16 | Autoregressive inference | PASS | Greedy and seeded top-k CLI generation. English, Python and Hindi probes captured. |
| G17 | Resource budgets | PASS | Workload estimates, real update probe, observed RAM and CUDA peaks, existing 256 MiB safety floor. |
| G18 | Model and task extension points | PASS | An independent decoder config and objective call the shared engine. Alternate head tying, task weighting and presets tested. |
| G19 | Tensor exchange contract | PASS | Named FP32 tensor chunks, stable weighted aggregation, full checkpoint-manifest reference and replay identity tested. |
| G20 | Tiny local Transformer bridge | PASS | Two sequential independent CPU workers. Maximum gradient difference 8.94e-08. |
| G21 | Transformer host migration | BLOCKED | Phase 03.1 SQLite publication and loopback messages use fixed numeric vectors and JSON checkpoint artifacts. Full optimizer-bearing Transformer migration requires an authority adapter and integration tests. |
| G22 | Shared-training regressions | PASS | Phase 03.1 recovery, duplicate-rejection and host-transfer tests passed in the full suite. |
| G23 | Full local QA | PASS | 139 pytest tests passed across the isolated CUDA case and remaining suite. Ruff and pip check passed. |
| G24 | Founder experience | PASS | Interactive launcher, noninteractive demo, reproducible run/test scripts and offline HTML report. |
| G25 | Private GitHub and CPU CI | PASS | Source commit f83f796 verified on the private branch with 135 tests passing in CPU CI. |
| G26 | Review ZIP integrity | PASS | Every payload entry has a SHA-256 checksum. Archive CRC, payload hashes and allowed paths verified locally. |

## Artifacts

- [Machine-readable summary](phase04_summary.json)
- [Offline training report](RUDRA_FOUNDATION_MODEL_REPORT.html)
- [Local review ZIP](RUDRA_PHASE_04_REVIEW.zip)
- [Architecture, launchers and contracts](../../documentation/PHASE_04_FOUNDATION_MODEL.md)
- [Private CPU CI for the verified source commit](https://github.com/PAIN09x/RUDRA/actions/runs/47777937632)

# TEAM HIND / RUDRA Continuation II founder review

Continuation II verified persistent CPU canonical training at 705K parameters, one-to-five logical worker scheduling, WebGPU RoPE attention, controlled loopback transport measurements and Studio-managed local runs. The original pooled FP32 gate still fails. The 705K CUDA comparison, complete WebGPU Transformer, remote native pairing and cross-host authority remain open. [Acceptance matrix](ACCEPTANCE_MATRIX.md)

The five newly passed gates are M02, M04, M05, E04 and S01. The 42-gate matrix now records 19 PASS, 13 PARTIAL, 8 BLOCKED, 1 FAIL and 1 SKIPPED. Adaptive assignment remains skipped. Reported simulations ran on the founder workstation and all physical verification stayed blocked.

## Canonical numerical execution

The schema-2 contract persists one independently verified gradient artifact per absolute document window. A worker reassigns a lease while the window ID, target count, checkpoint and aggregation slot stay fixed. The coordinator requires complete coverage, sums the per-window FP32 gradients in FP64 in window order, normalizes once and uses the existing global clipping and AdamW step. The default plan preserves the old 2/3-window alternating coverage. The five-window scheduling trial used a separately fingerprinted fixed plan.

| CPU worker seed | Committed rounds | Valid targets | Real loopback application bytes | Elapsed including startup |
| --- | ---: | ---: | ---: | ---: |
| 101 | 3 | 172 | 39,550,917 | 23.54 s |
| 202 | 3 | 172 | 39,673,943 | 84.55 s |
| 303 | 3 | 172 | 39,550,707 | 14.98 s |

For all three runs the same-weight CPU gradients and the independent single-window CPU trajectory matched exactly through optimizer weights, effective updates, both AdamW moments, optimizer metadata, scheduler, window cursor and RNG. The harness rotated the local authority instance before committing a pending accepted round. The archive contains per-tensor errors and losses against the separate pooled FP64 diagnostic trajectory. The 705K CUDA process-pair run reached the existing 1,400 MiB process-tree ceiling at 1,421.1 MiB. Single-process CUDA reference replays also stopped at the RAM guard. The candidate contract remains local. The historical seed-101 ratio of 1.939446 under `atol=2e-5, rtol=0.001` still governs physical 705K admission. [Numerical contract](../../documentation/PHASE_06_NUMERICAL_CONTRACT.md#continuation-ii-persistent-candidate)

## Transport and browser GPU

The real loopback browser pair used identical initial model weights, optimizer tensors and serialized training state, with the same dataset and tokenizer identities, five rounds, two browser CPU workers and an 80% scheduling target. Both produced identical final model, optimizer and serialized state bytes and committed 266 tokens. The host had 777 and 800 MiB available at scheduler resume, respectively.

| Download mode | Elapsed after resume | Requests for weight chunks | Application bytes | Summed worker transfer time |
| --- | ---: | ---: | ---: | ---: |
| Serial | 9.248 s | 40 | 1,940,854 | 8.528 s |
| Two concurrent | 8.716 s | 40 | 1,940,865 | 7.731 s |

The single pair measures 0.532 s less wall time with two concurrent reads. Transfer times can overlap across workers. In a separate native 705K CPU pair, verified one-checkpoint weight reuse reduced application bytes from 39,550,320 to 28,253,067 with identical reference state and token coverage. Wall times were 10.91 and 11.39 seconds, respectively. Full timing decomposition and protocol-level compression measurements remain open.

The Studio-managed Chrome run applied 100 ms RTT, deterministic jitter, and 10 Mbps per request to the binary training exchange. It deliberately cut one download, resumed through participant controls and committed all five rounds in 12.418 seconds with the browser harness on one machine. This is an application-level transport simulation. The same test closed the Studio coordinator and reopened the same committed checkpoint.

Intel WebGPU passed forward masked causal attention with RoPE and the query, key and value gradients against PyTorch. The largest error was `4.77e-7` and the largest scaled ratio was `0.07474`, below the predeclared threshold of 1. The passing run used 51,360 bytes of explicit buffers and recorded 8.85 ms in the GPU pass and 1.23 seconds for the measured experiment lifecycle. Cancellation before dispatch passed. The verified QKV, RMSNorm and attention operations remain separate experiments. Browser training still uses its verified CPU backend. Full graph integration, warm-versus-cold execution measurements and device-loss coverage remain open.

## Scheduler, handoff and Studio

The canonical local regression exercises one through five authenticated logical workers with five windows per round, reverse submission order, dropout and reassigning only the dropped attempt. A late first registration waits for the next boundary. The local SQLite handoff freezes scheduling and verifies checkpoint and ledger identity through A → B → A, while stale authorities fail closed. The durable service required for physical cross-host handoff remains design work. [Planned handoff contract](../../documentation/CONTINUATION_II_HANDOFF.md)

Studio Training can create or reopen a local Linear FP64 or pinned debug Transformer coordinator in fixed or dynamic mode. Reopen uses the original workload, step limit and scheduler and preserves the committed checkpoint. Closing pauses the run and releases live worker sessions. Existing local browser invitation and consent remain available, and the shared-run form displays the gated 705K preset as disabled. The archive includes the actual Studio screenshot. Native self-launch, arbitrary compatible checkpoint selection and gateway provisioning from the new lifecycle remain open.

To operate the local coordinator, open **Training**, enter a unique run name and select **Create new run**. Use **Prepare local browser worker** to request local participation and **Open Connect** to approve it. Open **Devices** to export the sanitized run report. To reopen after closing, enter the original settings, select **Resume existing run**, verify the checkpoint and resume scheduling.

## Native kit and foundation readiness

The 2,201-byte optional Windows kit has a versioned manifest and verifies the installed native module digest in a reused 64-bit Python 3.12 runtime. CPU and GTX 1650 CUDA 12.8 preflight passed after extraction, and the installed local CPU worker then completed three authenticated debug rounds and 159 valid tokens. Remote pairing remains disabled. The kit installs no driver or new runtime and is removed independently of the approved runtime.

The pinned 705K checkpoint at step 3 measured test loss 6.17139 and perplexity 478.85 over 176 held-out targets. Train loss was 6.12785 over 2,506 targets. The cross-split scanner flagged zero of 159 eligible document pairs at 0.6 five-word Jaccard and reported 21 pairs with too little text for that diagnostic. Greedy generation repeated exactly. Coding scored 0/2 and arithmetic scored 0/3 on five original forced-choice probes. Loss and the tiny scores are experimental diagnostics. The extended tokenizer suite compares a fixed set of 28 samples across English, Gujarati, Hindi, Bengali, Tamil, mixed script, code and math while preserving checkpoint identities. Differences between tokenizers with different training corpora cannot isolate vocabulary-size effects.

## Communication-efficient research

The isolated `research_periodic_weight_average_sgd_v1` experiment used two logical debug decoder workers, fixed-step plain SGD and periodic model averaging. Each arm covered the same 688 valid-target exposures. Synchronizing every step, every two steps and every four steps used 4,376,448, 2,188,224 and 1,094,112 bytes of serialized model payload, with validation losses 5.949085, 5.949115 and 5.949116. The final local worker L2 distance rose from 0.0302 to 0.0840. This is a one-process experiment with explicitly serialized tensor payloads. It draws on periodic averaging in Local SGD. A separate DiLoCo implementation with inner AdamW and outer Nesterov, followed by equal-token convergence comparisons, remains open. [Stich, Local SGD](https://arxiv.org/abs/1805.09767) · [Douillard et al., DiLoCo](https://arxiv.org/abs/2311.08105)

## Verification

An initial Windows suite passed 181 tests. The later Windows run recorded 180 passes and one legacy CUDA fresh-process resume failure at 162.5 MiB free RAM. The isolated retry reached the same 256 MiB guard at 202.3 MiB. The final Windows CPU-only suite passed 178 tests with four CUDA-marked cases deselected, including the added Studio lifecycle regression. Ruff, dependency and JavaScript syntax checks passed.

Private CPU CI passed 178 tests, with four CUDA-marked cases deselected, on source commit `b5bfff23b0ac21238de425a3ef0163aadcfe4f52` on `feature/rudra-advanced-development`. The acceptance matrix preserves all historical gates. The ZIP contains the changed source, measured JSON evidence, the native kit and verified Studio screenshots, with a SHA-256 manifest. Previous review files that the founder moved to Downloads remain in Downloads. [Private CPU CI](https://github.com/PAIN09x/RUDRA/actions/runs/48305789750)

## Decisions

- Physical gates stay blocked while participants are unavailable. The original 705K criterion remains in force. Any replacement requires founder approval after cross-backend evidence is ready.
- Cross-host activation requires an authenticated external authority and independent physical verification. Remote native enrollment requires a separately verified scoped TLS route and physical acceptance.

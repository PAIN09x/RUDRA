# RUDRA Phase 06 numerical contract

The coordinator starts from the same verified generation for both slot assignments. Each lease binds the run, leadership epoch, model version, checkpoint reference, architecture, tokenizer, corpus, batch slot and attempt. Two predetermined document-window partitions define a round. Worker changes preserve both partitions and the cursor.

For valid targets in slot (i), the worker differentiates the summed cross-entropy (S_i). Padding input IDs mask attention keys, with a self fallback for invalid queries. Targets marked `-100` are excluded from the loss and weight. The worker reports `n_i` and named gradient sums. The ledger checks `n_i` against the assigned windows. Tied input and output embeddings use one parameter and receive both gradient contributions. Workers use evaluation mode with dropout disabled. RoPE buffers are reconstructed from the pinned architecture.

The coordinator reads accepted updates in slot order. It accumulates the FP32 gradient sums in FP64 and divides by `n_0 + n_1` before casting to FP32. It clips the global gradient once and applies one AdamW and one scheduler step. The checkpoint includes optimizer moments and counters, learning-rate scheduler, RNG state and dataset cursor. The checkpoint reference and applied round advance in one SQLite transaction. Compare accepted-update replay, partition-matched PyTorch and pooled PyTorch independently. Same-platform exact replay establishes coordinator correctness. Cross-backend comparisons use the same mixed absolute and relative criterion for the registered debug workload.

## Original 705K gate

The Phase 05.1 records reproduce a seed-101 final pooled-versus-partitioned difference of `5.929451435804367e-5` over three rounds. The matching FP64 experiment measured `2.10675227263479e-13`. The original FP32 state criterion is `atol=2e-5, rtol=0.001` and remains **FAIL**. The partition-matched FP32 reference matched the coordinator model, gradients and AdamW tensors exactly. [Phase 05.1 numerical investigation](PHASE_05_1_DECODER_NUMERICS.md)

The stored eight-round FP32 weight differences were `6.68428838253021e-5`, `4.19188290834427e-5` and `3.5235658288002e-5` for seeds 101, 202 and 303. Batch-shaped FP32 kernels and scaling order can produce slightly different gradients. AdamW's near-zero sensitivity amplifies those differences, and repeated steps evolve from different models. FP64 accumulation reduces reduction-order error at the coordinator. Worker-level FP32 rounding still occurs before this reduction. The original optimizer settings and tolerances continue to apply. Physical 705K training requires founder acceptance if the original gate is replaced.

## Phase 06.1 single-window research contract

`decoder_fp32_single_window_v1` fixes each backward pass to exactly one document window. The probe initializes all arms from the same seeded FP32 weights, disables dropout, and keeps the same masks, RoPE positions, shared embedding, targets, AdamW settings and scheduler. It differentiates the loss sum per window, accumulates the named FP32 gradient sums in FP64 in document-window order and divides once by the total valid targets. It casts the mean to FP32 before clipping once and updating AdamW. It compares each result with pooled FP32, partition-matched FP32 and pooled FP64. A normalized error of at most 1 satisfies the historical elementwise criterion.

| Seed | Valid targets over three rounds | Partitioned FP32 max gate ratio | Single-window FP32 max gate ratio | Pooled vs. partitioned FP64 max parameter delta |
| --- | ---: | ---: | ---: | ---: |
| 101 | 172 | 1.939446 | 1.939446 | `2.10675e-13` |
| 202 | 172 | 0.983884 | 0.983884 | `6.28039e-14` |
| 303 | 172 | 0.924801 | 0.924806 | `1.11779e-13` |

Seed 101 still fails. Fixing micro-batch shape removes dependence on worker batch boundaries in the reference, while the pooled reference continues to differentiate a differently shaped graph. A future acceptance contract could use exact replay against a pinned same-backend single-window reference and independently require same-weight gradients within predeclared bounds against FP64. Cross-backend optimizer trajectories would need separate acceptance measurements. A distributed version must preserve individual window contributions in canonical order through reassignment, publish an exact replayable checkpoint, and quantify the extra execution and transfer cost. The measured probe is a local CPU reference. The original criterion remains in force.

```powershell
.\.venv\Scripts\python.exe scripts/investigate_decoder_rounds.py --config runs/decoder_inputs/config.json --output runs/decoder_research/numerical.json --canonical --seeds 101 202 303 --rounds 3
```

Use the approved CPU `initial` decoder configuration with dropout disabled and its pinned dataset and tokenizer. The output includes per-tensor absolute, relative L2 and tolerance-ratio errors at every round, losses, clipping norms, AdamW moments, step counters and cursor progression.

## Continuation II persistent candidate

The schema-2 local run binds `decoder_fp32_single_window_v1`, the window plan and valid-target counts into its assignment fingerprint. Each slot identifies one absolute document-window offset. The per-window gradient artifact, token count and attempt remain in the ledger even when a different worker completes the slot. A round commits only with every slot present. The coordinator loads artifacts in ascending slot order, accumulates in FP64, divides once, casts to FP32, clips globally and steps the existing AdamW and scheduler. The checkpoint cursor records the next absolute window. The default canonical plan partitions the historical window coverage into separate slots without changing which windows belong to each round. An explicit `windows_per_round` uses a different plan and fingerprint.

New workers become eligible at the next round if the current round already assigned work. An authenticated local worker may reclaim an expired window. Disconnect expires only pending assignments and accepted windows remain stable. Registered local workers can share up to five slots. Schema-1 Connect and the fixed-slot CLI keep their original schedule. Connect rejects the canonical contract and its physical admission gate remains closed.

The verification harness requires exact CPU equality for same-weight named gradients, parameter and optimizer trajectories, scheduler state and RNG. It compares the independent pooled FP64 trajectory as a diagnostic and uses a candidate-only gradient criterion of `atol=3e-6, rtol=1e-3` for same-weight CUDA means. It uses one real authenticated loopback worker process and rotates the authority instance while an accepted round is pending. The original pooled FP32 criterion remains the official gate.

```powershell
.\.venv\Scripts\python.exe scripts/verify_canonical_decoder.py --config runs/decoder_inputs/config.json --output runs/canonical_101 --seed 101
```

Use `--cache-weights` for one verified checkpoint of in-process weight reuse. The canonical harness records application bytes including the loopback binary protocol. This option still claims and submits each authenticated window independently.

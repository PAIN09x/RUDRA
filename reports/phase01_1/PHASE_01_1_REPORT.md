# TEAM HIND — RUDRA Phase 01.1

## Baseline verification

The starting feature branch was `feature/phase-01-training-engine` at `f7bfefa1ed6e2bf361e796333a0094130185dec1`. `origin/main` was at `428d53afe1b507cb8ae4dc0a7d6af1bff604ea23`. GitHub reported the repository private, PR #1 open, and both baseline `cpu-qa` checks successful. The existing Python 3.12.9 environment passed `pip check`, Ruff, CPU and CUDA doctor smoke tests, and all 45 pytest tests in 62.06 s.

The original engine advanced its cursor before a window completed, saved live model/optimizer state during an interrupt, and could handle OOM from post-step code as an update retry. The original OOM snapshot omitted RNG and copied full model and optimizer tensors every step. Its training fingerprint used only the first 64 training examples. These findings were confirmed in the baseline source.

## Transaction and task design

Each step records the cursor, Python/NumPy/PyTorch RNG states, and mutable model buffers. Counters commit together after the synchronized update and numerical checks. Failures before optimizer mutation restore this small snapshot. After mutation, deterministic runs restore an immutable SafeTensors generation and replay only completed steps since that generation. Replay gets each step's original cursor and RNG states and suppresses training callbacks. If replay cannot be verified by supported deterministic execution, the engine keeps the durable checkpoint as the restart point. A generation at step zero covers interruption on the first update. Whole-window size survives OOM re-batching, even when halving an odd micro-batch size. A new dropout partition may change the masks and floating-point reduction order.

The checkpoint resolver scans committed generations when `latest.json` lags or is damaged. It preserves corrupt generations and uses a separate recovery generation when an existing step name is damaged. Checkpoints with the old prefix-only dataset fingerprint require the old engine or a fresh training run. Phase 00 commands and formats remain supported.

Finiteness checks run on input and loss per micro-batch, gradients and their norm before the optimizer, and model and optimizer tensors after the update. These checks add reduction work and GPU synchronization. The task adapter handles model creation, batch weights, loss and evaluation. The independent fixture uses masked targets and produces perplexity. The default task still uses the scratch-initialized classification MLP.

## Bounded benchmark

Both engines ran 20 updates and 640 samples with the same 544,260-parameter, FP32 dropout workload. On each device, old and new checkpoints had identical model and optimizer file hashes and equal validation metrics. This was one run per configuration. OS peak working set includes Python, PyTorch and the CUDA runtime. The engine runtime includes monitoring and checkpoint I/O.

| Device | Engine | Peak working set (MiB) | Peak CUDA alloc. / reserved (MiB) | Engine runtime (s) | End-to-end (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | Phase 01 | 651.23 | — | 0.8817 | 4.171 |
| CPU | Phase 01.1 | 707.54 | — | 1.1266 | 3.883 |
| GTX 1650 | Phase 01 | 1166.21 | 83.694 / 84 | 1.5927 | 4.761 |
| GTX 1650 | Phase 01.1 | 1150.61 | 75.386 / 76 | 1.6834 | 4.833 |

The CUDA peak fell in this experiment. The CPU working set and measured training times increased. The replay journal trades per-update model/optimizer copies for lightweight metadata, an initial checkpoint, and occasional replay during a fault.

## Acceptance

| Gate | Status | Evidence |
| --- | --- | --- |
| H01 | PASS | 64 passed in the full suite; the added corruption-recovery scenario separately passed. |
| H02 | PASS | Deterministic interrupts injected during loading, forward, backward, accumulation, optimizer, scheduler and publication; final states matched reference byte-for-byte. |
| H03 | PASS | Simulated OOM before and after optimizer mutation produced equal final checkpoints, cursor, RNG and counters with an odd micro-batch size. Existing exhaustion tests passed. |
| H04 | PASS | Input, loss, gradient, gradient norm, post-update parameters and optimizer tensors rejected when non-finite. |
| H05 | PASS | Ordered full-split fingerprint; mutation of training sample 65 blocked resume. |
| H06 | PASS | Three fresh CPU interpreters with dropout; exact model/optimizer bytes, scheduler, RNG, cursor, counters and validation at steps 5 and 6. |
| H07 | PASS | Three fresh GTX 1650 CUDA interpreters with dropout; exact model/optimizer bytes, scheduler, RNG, cursor, counters and validation at steps 5 and 6. |
| H08 | PASS | CPU and CUDA baseline/final benchmark: 20 updates, 544260 parameters, measured OS peak working set, CUDA peak allocation/reservation and runtime. |
| H09 | PASS | Independent masked-target task with weighted accumulation and perplexity. |
| H10 | PASS | Existing checkpoint-corruption tests and engine resume through a damaged generation passed. |
| H11 | PASS | Phase 00 integration, existing training CLI and both entrypoint checks passed. |
| H12 | PASS | Implementation checkpoint 5a9113d57c6811b6111497be78f5e7ac21179769 on feature/phase-01-training-engine. |
| H13 | PASS | Private repo verified; staged diff audit returned zero forbidden paths and zero sensitive-pattern matches; pip check and Ruff clean. |

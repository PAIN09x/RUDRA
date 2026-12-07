# Hardware Resource Management — GTX 1650 & 8 GB RAM

## 1. Observed Host Constraints
- **System RAM:** `7.79 GiB` total, frequently `0.77–1.60 GiB` free under Windows desktop load.
- **GPU:** NVIDIA GeForce GTX 1650 (`4096 MiB` VRAM, Turing `sm_75`).
  - No Tensor Cores, native `BF16`, `FP8`, `FP4`, or `FlashAttention-2`.
  - Phase 00 benchmarks proved `FP16` dense matmul (`7.0584 ms`) runs ~6.3x slower than `FP32` (`1.1212 ms`) on this GPU; `float32` is enforced as the default precision.

## 2. Preflight & Runtime Budgets (`hardware/memory_budget.py`)
- `min_free_ram_mb` (`256 MiB` hard floor; `< 1024 MiB` emits `LOW_SYSTEM_RAM_PRESSURE` warning)
- `min_free_vram_mb` (`256 MiB` hard floor for CUDA runs)
- `min_free_disk_mb` (`512 MiB` hard floor)
- `max_gpu_temp_c` (`82.0 °C` thermal limit via NVML; disclosed as `GPU_TEMPERATURE_UNAVAILABLE` if sensor missing)
- `max_cpu_threads` (`4` threads cap)
- `dataloader_num_workers` (`0` on Windows to prevent multi-process RAM duplication)

## 3. Bounded OOM Recovery (`training/engine.py`)
When a genuine CUDA OOM occurs (`torch.cuda.OutOfMemoryError` or CUDA OOM `RuntimeError`):
1. Unrelated errors are re-raised immediately (never misclassified as OOM).
2. Invalid partial gradients are cleared (`optimizer.zero_grad(set_to_none=True)`, `torch.cuda.empty_cache()`).
3. Before optimizer mutation the engine restores the cursor, RNG and mutable buffers. After mutation it restores the durable generation and replays completed updates under deterministic settings. If replay is unavailable, the durable generation is the restart point.
4. The engine halves `micro_batch_size` and rounds up the required accumulation count. It caps each window at the original effective size, including when the new micro-batch size is an uneven divisor. Different partitions can change dropout masks and floating-point reduction order.
5. Retries stop cleanly with `FAILED` once `max_oom_retries` is exhausted or `micro_batch_size == 1` still OOMs.
6. Never silently switches a CUDA run to CPU mid-step.

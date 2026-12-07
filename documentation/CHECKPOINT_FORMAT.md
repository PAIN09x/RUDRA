# RUDRA Checkpoint Format Specification — Phase 01

## 1. Immutable Generation Layout
Phase 01 replaces Phase 00's two-step file swap with immutable per-step generation folders:

```text
checkpoints/phase01/<RUN_ID>/
  step_000040/
    model.safetensors
    optimizer.safetensors
    state.json
    manifest.json
  step_000080/
    ...
  latest.json
```

## 2. Publication & Crash Safety Protocol
1. Write all four files into `.staging_step_<STEP>_<UUID>/` and flush (`os.fsync`).
2. Validate file sizes, SHA-256 digests (`model.safetensors`, `optimizer.safetensors`, `state.json`), finite tensor values, tensor shapes/dtypes, and schemas while still in staging.
3. Publish the immutable directory with `os.replace(staging_dir, step_XXXXXX)`.
4. Atomically update `latest.json` via temporary file + `os.replace()`.
5. Never overwrite or delete prior verified generations automatically.
6. **Windows NTFS Limitation:** `os.replace()` guarantees atomic directory/file pointer swap at the filesystem namespace level within one volume, not universal hardware power-loss durability across unbuffered disk caches.

## 3. Complete State Contents (`state.json` + SafeTensors)
- `model.safetensors`: model parameters and buffers (no `pickle`).
- `optimizer.safetensors`: AdamW tensors (`exp_avg`, `exp_avg_sq`, `step`, optional `max_exp_avg_sq`) keyed by explicit `opt.<param_name>.<field>` mapping.
- `state.json`: `step`, `epoch`, `micro_batch_count`, `samples_processed`, `batch_cursor` (`sampler` + batching settings), `dataset_fingerprint`, `model_config`, `training_config`, `precision_mode`, `optimizer` param groups + mapping, `scheduler` state, and JSON-serialized `rng_states` (Python `random`, NumPy MT19937, PyTorch CPU `ByteTensor` hex, and CUDA RNG hex when active).

Phase 01.1 persists the effective batch target and OOM recovery count. Its synthetic identity hashes ordered features and labels across all splits. The engine preserves historical generations and requires a full fingerprint for hardened resume. `latest.json` serves as an index hint. The engine can find a newer verified generation after an interrupted pointer update and can publish a recovery generation beside a damaged one.
- **Resume Boundary:** Checkpoints commit at completed optimizer-step boundaries. Mid-micro-batch resumption is unsupported.
- **Legacy Compatibility:** Phase 00 `weights_only_smoke` checkpoints remain supported via `rudra verify-checkpoint`.

# ADR-0003: Immutable Checkpoint Generations Replacing Dual-File Swap

**Date:** 2026-12-07  
**Status:** Accepted (Phase 01)

## Context
Phase 00's `save_weights_checkpoint()` replaced `model.safetensors` before replacing `manifest.json`, leaving a theoretical crash window where weights and manifest could disagree. Additionally, Phase 00 saved weights only.

## Decisions
1. **Immutable `step_XXXXXX` Generations + `latest.json`:** Stage `model.safetensors`, `optimizer.safetensors`, `state.json`, and `manifest.json` in a unique `.staging_*` directory, flush and verify completely, atomically rename to `step_XXXXXX`, then atomically update `latest.json`.
2. **Keep Prior Verified Generations:** Never overwrite or delete the last known-good checkpoint generation; fallback recovery scans prior `step_*` folders if `latest.json` is damaged.
3. **Optimizer-Step Boundary Commits:** Checkpoints commit only at completed optimizer-step boundaries; mid-micro-batch resume is intentionally unsupported in Phase 01.
4. **Explicit Windows NTFS Disclaimer:** Document that `os.replace()` protects namespace swaps on a single volume, not universal hardware power-loss durability.

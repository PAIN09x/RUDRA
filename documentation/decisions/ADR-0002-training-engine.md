# ADR-0002: Modular Local Training Engine & Exact Gradient Accumulation

**Date:** 2026-12-07  
**Status:** Accepted (Phase 01)

## Context
RUDRA needs a reusable local training engine that runs reliably on `4 GB` VRAM / `8 GB` RAM today while preparing clean interfaces for Phase 02's coding dataset factory and Phase 04's scratch Coding Transformer.

## Decisions
1. **Preserve `indian_ai_lab` Import Namespace + Add `rudra` CLI:** Prevents breaking Phase 00 scripts, `.venv` editable links, or existing tests while adopting TEAM HIND / RUDRA branding.
2. **Sample-Weighted Accumulation (`sum_loss / window_total_samples`):** Ensures exact mathematical equivalence across equal, unequal, and partial final epoch accumulation windows.
3. **Windows `num_workers = 0` Default:** Avoids spawning multiple Python processes that would duplicate memory on an `8 GB` RAM host.
4. **FP32 Baseline Precision:** `bfloat16`, `fp8`, and `fp4` remain explicitly blocked on GTX 1650 (`sm_75`).

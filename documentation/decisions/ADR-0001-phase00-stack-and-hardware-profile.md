# ADR-0001: Phase 00 Python Stack, Hardware Profile, and Serialization Choice

**Date:** 2026-12-07  
**Status:** Accepted

## Context
The founder workstation runs Windows 11 Home x64 with Python 3.12.9 and Python 3.14.2 both present, an Intel Core i5-11300H (7.79 GiB total RAM, <1 GiB free under desktop load), and an NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing `sm_75`, driver 610.47).

## Decisions
1. **Dedicated `.venv` on Python 3.12.9:** Avoids Python 3.14 wheel gaps and PATH/`py` launcher conflicts.
2. **PyTorch `2.11.0+cu128` without standalone CUDA Toolkit:** Verified `sm_75` support and bundles CUDA runtime inside `.venv` cleanly.
3. **FP32 Baseline Precision:** GTX 1650 lacks Tensor Cores and native BF16/FP8/FP4; FP32 guarantees numerical correctness while FP16 is benchmarked separately only.
4. **SafeTensors + JSON Manifest (`weights_only_smoke`):** Avoids unsafe `pickle` deserialization and clearly defers full optimizer/RNG/cursor resumption to Phase 01.

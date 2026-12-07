# PROJECT_RULES.md — INDIAN AI LAB

**Mission:** Built in India. Powered by its people.

## 1. Core Engineering Principles
1. **Truthfulness Over Optimism:** Every reported metric, benchmark, hardware spec, and test pass must come from actual measured execution.
2. **Scratch-Trained Identity:** Product B (coding language model) must be trained from randomly initialized weights. External APIs or pretrained models must never replace scratch training.
3. **Beginner-Friendly & Maintainable:** All code must use clear naming, type hints, concise docstrings, and clean modular structure so the founder can study it manually alongside the *Zero to LLM Engineer* curriculum.
4. **Hardware Realism:** Design for real consumer hardware first (e.g., 4 GB VRAM GTX 1650 `sm_75`, 8 GB system RAM). Never assume Tensor Cores, BF16 hardware acceleration, FP8, FlashAttention-2, or unified multi-PC VRAM pools.
5. **Phase Discipline:** Only implement the phase authorized in `CURRENT_STATUS.md`. Document future phases without implementing them early.

## 2. Security & Safety Rules
- Never store secrets, tokens, or personal credentials in Git.
- Never use `shell=True` in subprocess calls unless explicitly reviewed and documented.
- Never deserialize untrusted `pickle` / `.pt` / `.pth` files; use `safetensors` + JSON metadata + SHA-256 checksums + shape/dtype/finite validation.
- Never disable Windows Defender, SmartScreen, UAC, or firewall rules.
- Never open public ports or run hidden background workloads.
- Respect thermal and memory limits before allocating tensors.

## 3. Quality & Git Hygiene
- All Python execution must target `.venv\Scripts\python.exe`.
- Every code change must pass `pytest`, `ruff check .`, and `pip check`.
- Keep `.venv/`, datasets, checkpoints, logs, and personal audit details out of Git.
- Never push to any remote repository without explicit founder authorization.

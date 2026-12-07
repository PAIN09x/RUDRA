# PROJECT_RULES.md — TEAM HIND / RUDRA

**Team:** TEAM HIND *(project team identity; not claimed as a legally registered company)*  
**Platform:** RUDRA  
**Mission:** Built in India. Powered by its people.

## 1. Core Engineering Principles
1. **Truthfulness Over Optimism:** Every reported metric, benchmark, hardware spec, CI result, and test pass must come from actual measured execution.
2. **Scratch-Trained Identity:** Product B (coding language model, name undecided) must be trained from randomly initialized weights. External APIs or pretrained models must never replace scratch training.
3. **Beginner-Friendly & Maintainable:** All code must use clear naming, type hints, concise docstrings, and clean modular structure so the founder can study it manually alongside *Zero to LLM Engineer*.
4. **Hardware Realism:** Design for real consumer hardware first (`4 GB` VRAM GTX 1650 `sm_75`, `8 GB` system RAM). Never assume Tensor Cores, BF16 hardware acceleration, FP8, FlashAttention-2, or unified multi-PC VRAM pools.
5. **Phase Discipline:** Only implement the phase authorized in `CURRENT_STATUS.md`. Document future phases without implementing them early.
6. **Brand & License Discipline:** Do not invent a model name or change licensing metadata without explicit founder approval.

## 2. Security & Safety Rules
- Never store secrets, tokens, or personal credentials in Git.
- Never use `shell=True` in subprocess calls unless explicitly reviewed and documented.
- Never deserialize untrusted `pickle` / `.pt` / `.pth` files; use `safetensors` + strict JSON schemas + SHA-256 verification + shape/dtype/finite validation.
- Never disable Windows Defender, SmartScreen, UAC, or firewall rules.
- Never open public ports or run hidden background workloads.
- Respect thermal and memory limits before allocating tensors.

## 3. Quality & Git Hygiene
- All local Python execution must target `.venv\Scripts\python.exe`.
- Every code change must pass `pytest`, `ruff check .`, and `pip check`.
- Keep `.venv/`, datasets, checkpoints, `runs/`, raw logs, review ZIPs, and personal audit details out of Git.
- Never force-push, delete protected history, or create public releases without explicit founder authorization.

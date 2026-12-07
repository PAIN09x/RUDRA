# Security Baseline — TEAM HIND / RUDRA (Phase 01)

Security is a cross-cutting requirement from Phase 00 onward.

## 1. Current Threat Model (Local Workstation + Private GitHub Sync)
In Phase 01, RUDRA remains a local training engine with private GitHub synchronization—zero public ports, zero external AI APIs, and zero WAN peer connections. Key threats:
1. **Secret or Personal Info Leakage to GitHub:** Accidental commits of tokens, `.env`, local Windows paths, or raw logs.
2. **Unsafe Checkpoint Deserialization:** Arbitrary code execution via `pickle` / `.pt` / `.pth` files.
3. **Partial-Write / Crash Corruption:** Interrupted saves leaving mismatched weights and metadata.
4. **Resource Exhaustion / Thermal Stress:** Unbounded allocations exhausting `8 GB` RAM or `4 GB` VRAM.

## 2. Controls Implemented (Phase 00 + Phase 01)
- **GitHub Pre-Push Audit & Hardened `.gitignore`:** Audited baseline history (`0` secrets/paths) and excluded `.venv/`, `.env*`, `*credentials*`, `runs/*`, `checkpoints/*`, `*.safetensors`, `*.log`, and `*.zip`.
- **SafeTensors + Strict JSON Schemas (No Pickle):** Both model weights and AdamW optimizer states serialize via `safetensors`; RNG/scheduler/cursor serialize via strict JSON schemas with explicit parameter mapping.
- **Immutable Checkpoint Generations:** Staged writes, `os.fsync`, SHA-256 verification of all generation files, finite-value checks (`torch.isfinite`), size caps, atomic `os.replace()` publish, and automatic fallback to prior verified generations if `latest.json` is corrupted.
- **Safe Subprocess Calls & Path Containment:** No `shell=True` in Python code; untrusted traversal paths in `latest.json` or project files are rejected.
- **Bounded Resource & OOM Guards:** Preflight checks on RAM, VRAM, disk, and GPU temperature (`82 °C`), plus strict `is_cuda_oom_error()` classification.

## 3. Future Security Controls (Unimplemented — Phases 05–08+)
- Mutual TLS, cryptographic peer identities, signed WAN gradient updates, Byzantine anomaly detection, and contributor workload sandboxing belong to Phases 05–08.

# Security Baseline — Phase 00

Security is a cross-cutting requirement from Phase 00 onward.

## 1. Current Threat Model (Single Local Workstation)
In Phase 00, all execution is local on the founder's Windows 11 workstation with zero network listeners and zero external AI APIs. Primary threats in this phase are:
1. **Supply-chain / Dependency Drift:** Accidental installation of untrusted scripts or mismatched binary packages.
2. **Unsafe Model Serialization:** Arbitrary code execution via `pickle` / `.pt` / `.pth` deserialization if a checkpoint file is tampered with or comes from an untrusted source.
3. **Resource Exhaustion / Thermal Stress:** Unbounded tensor allocations crashing an 8 GB RAM / 4 GB VRAM laptop or overheating the GPU.
4. **Accidental Data / Secret Exposure:** Committing personal paths, system identifiers, or credentials to Git or review bundles.
5. **Silent Data Corruption:** Truncated/interrupted checkpoint writes or `NaN`/`Inf` weights overwriting a valid artifact.

## 2. Controls Implemented in Phase 00
- **No Secrets / No Public Ports:** Zero API keys, zero network servers, zero firewall or UAC changes.
- **Safe Subprocess Calls:** External tools (`nvidia-smi`, `git`, `powershell` in tests) are invoked via argument arrays without `shell=True`.
- **SafeTensors + Strict Verification:** Checkpoints use `safetensors` (tensor-data-only format, no arbitrary Python pickle bytecode) paired with a JSON manifest storing SHA-256 hash, exact file size, architecture config, tensor names/shapes/dtypes, and finite-value checks (`torch.isfinite`).
- **Disclaimer on SafeTensors:** SafeTensors eliminates pickle code-execution risk, **not** every possible security risk (e.g., corrupted tensor values or spoofed files without hash verification). That is why Phase 00 enforces SHA-256 verification, file-size bounds, and finite checks alongside SafeTensors.
- **Atomic Staging:** Checkpoints write to `.tmp` files first and swap via `os.replace()` only after validation passes.
- **Path Containment & Sanitised Reports:** `ensure_within_project()` blocks path traversal outside the repository root; environment reports omit personal usernames, IP addresses, and hardware serial numbers.
- **Bounded Execution:** Benchmarks check free RAM, free VRAM, and GPU temperature limits (`82 °C` max) before execution.

## 3. Future Security Controls (Unimplemented — Phases 05–08+)
The following distributed/network controls are **not** present in Phase 00 and must be built before any multi-PC or WAN training:
- Mutual TLS / cryptographic peer authentication and node identity keys.
- Signed task manifests and signed gradient/weight updates across WAN links.
- Byzantine / poisoned-gradient anomaly detection and clipping.
- Contributor workload sandboxing, quota enforcement, and automated security audits.

# Compatibility Matrix — Phase 00

**Verification Date:** 2026-12-07  
**Target Workstation:** Windows 11 x64, Intel Core i5-11300H (4C/8T, 7.79 GiB RAM), NVIDIA GeForce GTX 1650 (4 GiB VRAM, Compute Capability `7.5` / `sm_75`), NVIDIA Driver `610.47`.

## 1. Selected Stack

| Component | Selected Version / Source | Rationale |
| :--- | :--- | :--- |
| **Operating System** | Windows 11 Home x64 (`10.0.26300`) | Existing host OS; fully supported by Python 3.12 and PyTorch Windows CUDA wheels. |
| **Python** | `3.12.9` (64-bit) | Installed on host; broadly supported by official PyTorch `cu128` wheels, `safetensors`, `psutil`, `matplotlib`, `pytest`, and `ruff`. Avoids Python `3.14` wheel gaps. |
| **NVIDIA Driver** | `610.47` (CUDA UMD `13.3`) | Existing driver supports CUDA `12.8` runtime bundled inside PyTorch wheels via NVIDIA backward/forward compatibility. No driver update or standalone CUDA Toolkit needed. |
| **PyTorch** | `2.11.0+cu128` (`--index-url https://download.pytorch.org/whl/cu128`) | Official PyTorch stable Windows CUDA `12.8` build. Verified `arch_list` includes `sm_75` (Turing / GTX 1650). Bundles required CUDA runtime libraries inside `.venv`. |
| **Precision Default** | `float32` (FP32) | Mandatory baseline for correctness and numerical stability on GTX 1650 (`sm_75`). |
| **Optional Half Precision** | `float16` (FP16) — benchmarked separately only | GTX 1650 (Turing TU117) lacks Tensor Cores and native `bfloat16` hardware acceleration; FP8, FP4, and FlashAttention-2 are unsupported. |

## 2. Architecture Constraints (GTX 1650 / 8 GB RAM)

- **Compute Capability `7.5` (TU117):**
  - Supports CUDA FP32 and FP16 arithmetic, **without** Ampere/Hopper Tensor Cores (`sm_80+`), native `BF16`, `FP8`, `FP4`, or `FlashAttention-2`.
  - PyTorch `torch.cuda.is_bf16_supported()` or software emulation must not be treated as native hardware acceleration.
- **4 GiB VRAM & 7.79 GiB System RAM:**
  - Benchmarks and smoke training allocate small bounded tensors (single-digit to tens of MiB) and explicitly check available memory before allocation.
  - Standalone CUDA Toolkit is **not** installed because PyTorch's `cu128` wheel packages the necessary CUDA runtime libraries (`cudart`, `cublas`, `cudnn`, etc.) for `.venv` execution without bloating disk or system PATH.

## 3. Official Documentation Sources Checked (2026-12-07)

- PyTorch Local Installation Selector: https://pytorch.org/get-started/locally/
- PyTorch Previous Versions: https://pytorch.org/get-started/previous-versions/
- PyTorch Windows CUDA 12.8 Wheel Index: https://download.pytorch.org/whl/cu128
- NVIDIA CUDA Documentation & Compute Capability (`sm_75`): https://docs.nvidia.com/cuda/
- NVIDIA Driver Downloads & Compatibility: https://www.nvidia.com/drivers/
- Python Windows Releases: https://www.python.org/downloads/windows/
- Git for Windows: https://git-scm.com/download/win
- Visual Studio Code: https://code.visualstudio.com/download

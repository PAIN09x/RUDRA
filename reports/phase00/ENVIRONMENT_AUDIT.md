# Environment Audit — Phase 00

**Audit Timestamp:** 2026-12-07T09:39:18+05:30  
**Workspace:** `C:\INDIAN_AI_LAB` (did not pre-exist; newly created and writable)  
**Sanitization:** Personal usernames, serial numbers, and network identifiers are omitted.

## 1. Operating System & Shell
- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`, Build `26300`, x64)
- **PowerShell:** `5.1.26100.9818` (Desktop Edition)
- **Administrator Privileges:** `False` (standard user session)
- **WSL:** Installed (WSL 2, default distribution `Ubuntu`)

## 2. Python Inventory
- **Default `python` on PATH:** Python `3.12.9` (`<LOCALAPPDATA>\Programs\Python\Python312\python.exe`), `pip 24.3.1`, `venv` supported.
- **Python Launcher (`py --list`):**
  - `-V:3.14[-64] *` — Python 3.14.2 (default for `py`)
  - `-V:3.12` — Python 3.12 (64-bit)
- **PATH / Launcher Conflict:** `py` defaults to Python 3.14.2 while `python` on PATH resolves to Python 3.12.9 (`where.exe python` also lists `<LOCALAPPDATA>\Python\bin\python.exe`). Using an isolated virtual environment at `C:\INDIAN_AI_LAB\.venv` pinned to Python 3.12.9 prevents version drift.
- **Pre-existing Global Packages (Python 3.12):** `torch 2.11.0+cu128` and `safetensors 0.8.0` were present globally; Phase 00 still creates an isolated `.venv` so dependencies remain clean and reproducible.

## 3. Development Tools
| Tool | Status | Version / Details |
| :--- | :--- | :--- |
| Git | Installed | `2.52.0.windows.1` (global author identity configured) |
| Visual Studio Code | Installed | `1.149.0` (x64) |
| Winget | Installed | `v1.29.380` |
| Node.js / npm | Installed (inventory only) | `v24.12.0` / `11.14.1` |
| Codex CLI | Installed | Available via npm global bin |
| OpenCode CLI | Not installed | Optional; not required |

### VS Code Extensions (Pre-existing vs Missing)
- Present before Phase 00: `ms-python.python` (`2026.10.0`), `ms-python.vscode-pylance` (`2026.4.1`), `ms-python.debugpy` (`2026.6.0`).
- Missing before Phase 00: `charliermarsh.ruff` (installed during Stage C).

## 4. GPU Inspection (`nvidia-smi`)
- **GPU:** NVIDIA GeForce GTX 1650 (Turing architecture)
- **Compute Capability:** `7.5` (`sm_75`)
- **Driver Version:** `610.47`
- **Reported Driver CUDA UMD Version:** `13.3` *(Note: This indicates the maximum CUDA runtime supported by the driver, NOT a locally installed CUDA Toolkit.)*
- **Total VRAM:** `4096 MiB` (`4.0 GiB`)
- **Used / Free VRAM at Audit:** `175 MiB` used / `3764 MiB` free
- **Temperature:** `57 °C`
- **Power Draw / Limit:** `3.25 W` / `50.0 W` (Mobile/Max-Q class 50 W TDP)
- **Utilization:** `0%`

## 5. System Resources & Pressure
- **CPU:** `11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz` (`4` physical cores, `8` logical threads)
- **System RAM:** `7.79 GiB` total, **`0.77 GiB` free at audit**
- **Storage (`C:`):** `474.71 GiB` total, `157.86 GiB` free
- **Power Status:** AC connected (`BatteryStatus=2`), `96%` charge

> [!WARNING]
> **Memory Pressure Detected:** Only `0.77 GiB` of free system RAM was available at audit time (~90% utilization on an 8 GB host). All Phase 00 benchmarks, smoke tests, and future Phase 01 data loaders must use conservative tensor sizes and avoid heavy concurrent background workloads.

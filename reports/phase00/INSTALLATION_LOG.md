# Installation Log — Phase 00

**Date:** 2026-12-07  
**Target Environment:** `C:\INDIAN_AI_LAB\.venv` (Python `3.12.9`, Windows 11 x64)

## 1. System Tools Checked (Not Reinstalled)
| Tool | Status | Installed Version | Action Taken |
| :--- | :--- | :--- | :--- |
| Python 3.12.9 (x64) | Already installed | `3.12.9` | Reused to create isolated `.venv` |
| Git for Windows | Already installed | `2.52.0.windows.1` | Reused as-is |
| Visual Studio Code | Already installed | `1.149.0` (x64) | Reused as-is |
| NVIDIA Driver (`nvidia-smi`) | Already installed | `610.47` (CUDA UMD `13.3`) | Reused as-is (no driver modification) |
| VS Code Python Extensions | Already installed | `ms-python.python@2026.10.0`, `ms-python.vscode-pylance@2026.4.1`, `ms-python.debugpy@2026.6.0` | Reused as-is |

## 2. Missing Tooling Installed

### VS Code Ruff Extension
- **Command:** `code --install-extension charliermarsh.ruff`
- **Result:** Installed `charliermarsh.ruff` `v2026.98.0` (CLI output confirmed successful install; Node emitted a non-fatal `DEP0169` warning on stderr).

### Isolated Python Environment (`.venv`)
- **Command 1 (venv creation):**
  `& "<LOCALAPPDATA>\Programs\Python\Python312\python.exe" -m venv "C:\INDIAN_AI_LAB\.venv"`
  - Exit Code: `0`
- **Command 2 (pip upgrade & dependency installation):**
  `& "C:\INDIAN_AI_LAB\.venv\Scripts\python.exe" -m pip install --upgrade pip`
  `& "C:\INDIAN_AI_LAB\.venv\Scripts\python.exe" -m pip install -r "C:\INDIAN_AI_LAB\requirements-dev.txt"`
  - Official package indexes: `https://pypi.org/simple` and `https://download.pytorch.org/whl/cu128`
  - Exit Code: `0`
- **Command 3 (editable package installation & consistency check):**
  `& "C:\INDIAN_AI_LAB\.venv\Scripts\python.exe" -m pip install --no-deps -e .`
  `& "C:\INDIAN_AI_LAB\.venv\Scripts\python.exe" -m pip check`
  - Exit Codes: `0` and `0` (`No broken requirements found.`)

## 3. Installed Direct Package Versions
- `torch`: `2.11.0+cu128`
- `numpy`: `2.5.5`
- `psutil`: `7.2.2`
- `safetensors`: `0.8.0`
- `matplotlib`: `3.11.2`
- `nvidia-ml-py`: `13.615.71`
- `pytest`: `9.2.0`
- `pytest-cov`: `7.1.0`
- `ruff`: `0.17.6`
- `indian-ai-lab`: `0.1.0` (editable)

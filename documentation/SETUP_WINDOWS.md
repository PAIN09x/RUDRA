# Windows Setup & Recovery Guide — Phase 00

**Target OS:** Windows 11 x64  
**Verified Python:** `3.12.9` (64-bit) isolated inside `C:\INDIAN_AI_LAB\.venv`

## 1. Why We Always Use `.venv\Scripts\python.exe`
On this workstation, `py --list` shows Python `3.14.2` as the launcher default while `python` on `PATH` points to Python `3.12.9`. Running `.venv\Scripts\python.exe` explicitly guarantees that every command, test, and training run uses the exact verified Python 3.12 + PyTorch `2.11.0+cu128` environment without relying on global packages or changing system-wide PowerShell execution policies.

## 2. Reproducible Setup (Idempotent)

```powershell
cd C:\INDIAN_AI_LAB

# Create/verify .venv without reinstalling already-working packages
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1

# Verify interpreter, pip check, and hardware/CUDA smoke checks
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verify_environment.ps1
```

## 3. Running Phase 00 Commands

```powershell
# Individual CLI commands
.\.venv\Scripts\python.exe -m indian_ai_lab.cli doctor
.\.venv\Scripts\python.exe -m indian_ai_lab.cli hardware --save
.\.venv\Scripts\python.exe -m indian_ai_lab.cli benchmark --device cpu
.\.venv\Scripts\python.exe -m indian_ai_lab.cli benchmark --device auto
.\.venv\Scripts\python.exe -m indian_ai_lab.cli train-smoke --device auto
.\.venv\Scripts\python.exe -m indian_ai_lab.cli verify-checkpoint
.\.venv\Scripts\python.exe -m indian_ai_lab.cli phase00-report

# Full end-to-end launcher
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase00.ps1
```

## 4. CUDA Installation Failure Recovery & CPU Fallback
If a future workstation or fresh `.venv` fails to install or initialize CUDA:
1. Inspect driver status first: `nvidia-smi`.
2. Confirm `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cu128`.
3. Never install a standalone CUDA Toolkit unless a build step genuinely requires `nvcc`.
4. To test CPU-only mode immediately without modifying code:
   ```powershell
   .\.venv\Scripts\python.exe -m indian_ai_lab.cli benchmark --device cpu
   .\.venv\Scripts\python.exe -m indian_ai_lab.cli train-smoke --device cpu
   ```
5. If a broken wheel was installed into `.venv`, remove `.venv` cleanly and re-run `scripts\bootstrap.ps1` (or install CPU wheels temporarily via `--index-url https://download.pytorch.org/whl/cpu` while diagnosing the driver).

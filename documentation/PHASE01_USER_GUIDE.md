# RUDRA Phase 01 User Guide

**Workspace:** `C:\INDIAN_AI_LAB`  
**Always run with the isolated `.venv`:**

## 1. Quick Commands (PowerShell)
```powershell
cd C:\INDIAN_AI_LAB

# Check workstation readiness (CPU + CUDA smoke checks)
.\.venv\Scripts\rudra.exe doctor

# Inspect hardware telemetry
.\.venv\Scripts\rudra.exe hardware

# Launch bounded Phase 01 training with live terminal monitor
.\.venv\Scripts\rudra.exe train --config configs/training_phase01.json --device auto

# List runs and inspect a run
.\.venv\Scripts\rudra.exe runs
.\.venv\Scripts\rudra.exe inspect-run --run-id <RUN_ID>

# Verify immutable checkpoint generation
.\.venv\Scripts\rudra.exe verify-checkpoint --run-id <RUN_ID>

# Resume an interrupted or partial run
.\.venv\Scripts\rudra.exe resume --run-id <RUN_ID>

# Compare two runs
.\.venv\Scripts\rudra.exe compare-runs <RUN_A> <RUN_B>

# Generate offline HTML & PNG experiment report
.\.venv\Scripts\rudra.exe report --run-id <RUN_ID>
```

## 2. One-Command Founder Launchers
```powershell
# Run end-to-end Phase 01 founder demo + HTML report
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase01.ps1

# Run full Ruff + Pytest + pip check QA suite
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase01_tests.ps1
```

Press `Ctrl+C` at any time during `rudra train` to interrupt cleanly; RUDRA preserves the last completed optimizer-step boundary.

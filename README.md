# INDIAN AI LAB

> **Built in India. Powered by its people.**

**Current Phase:** Phase 00 — Project Foundation, Hardware Audit & First AI Training Smoke Test

INDIAN AI LAB is building two interconnected systems from the ground up:
1. **Product A — Distributed AI Computing & Training Network:** Consent-driven distributed training across consumer machines over the internet.
2. **Product B — Scratch-Trained Coding Language Model:** A coding-focused language model trained from randomly initialized weights (starting with Python).

Phase 00 establishes the verified Windows 11 workstation foundation, hardware detection engine, bounded CPU/CUDA benchmarks, first scratch-trained MLP smoke test, SafeTensors weight checkpointing, automated QA suite, and founder manual learning guide.

## Quick Start (PowerShell)

Always use the isolated virtual environment at `.venv\Scripts\python.exe`:

```powershell
cd C:\INDIAN_AI_LAB

# 1. Inspect environment & readiness
.\.venv\Scripts\python.exe -m indian_ai_lab.cli doctor

# 2. Full hardware detection report
.\.venv\Scripts\python.exe -m indian_ai_lab.cli hardware

# 3. Bounded CPU & auto-device benchmarks
.\.venv\Scripts\python.exe -m indian_ai_lab.cli benchmark --device auto

# 4. Scratch MLP training smoke test
.\.venv\Scripts\python.exe -m indian_ai_lab.cli train-smoke --device auto

# 5. Verify saved SafeTensors weight checkpoint
.\.venv\Scripts\python.exe -m indian_ai_lab.cli verify-checkpoint

# 6. Run end-to-end Phase 00 launcher (hardware + benchmark + train + verify + pytest + report)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase00.ps1
```

## Key Documents
- Canonical status: [CURRENT_STATUS.md](CURRENT_STATUS.md)
- Engineering & security rules: [PROJECT_RULES.md](PROJECT_RULES.md)
- Architecture overview: [documentation/ARCHITECTURE.md](documentation/ARCHITECTURE.md)
- Windows setup guide: [documentation/SETUP_WINDOWS.md](documentation/SETUP_WINDOWS.md)
- Compatibility matrix: [documentation/COMPATIBILITY_MATRIX.md](documentation/COMPATIBILITY_MATRIX.md)
- Security baseline: [documentation/SECURITY_BASELINE.md](documentation/SECURITY_BASELINE.md)
- Manual learning guide: [documentation/MANUAL_LEARNING_GUIDE.md](documentation/MANUAL_LEARNING_GUIDE.md)

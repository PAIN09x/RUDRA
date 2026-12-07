# RUDRA — by TEAM HIND

> **Built in India. Powered by its people.**

**Team Identity:** TEAM HIND *(engineering project team; legacy Phase 00 name: INDIAN AI LAB)*  
**Platform:** RUDRA

**Future Language Model Name:** Undecided *(using neutral identifiers such as `experimental_mlp`)*

RUDRA trains scratch models, builds datasets and tokenizers, and runs controlled shared-training experiments on consumer hardware. ARJUN serves the experimental base model through local completion. RUDRA Studio shows live resource and training state. See the canonical status for physical-network and migration gates.

## Quick Start (PowerShell)

Always run commands with the isolated `.venv` interpreter:

```powershell
cd C:\INDIAN_AI_LAB

# ARJUN and RUDRA Studio
.\scripts\start_arjun_web.ps1 -Port 8765

# Doctor & hardware checks
.\.venv\Scripts\rudra.exe doctor
.\.venv\Scripts\rudra.exe hardware

# Bounded Phase 01 training run with live monitor & immutable checkpoints
.\.venv\Scripts\rudra.exe train --config configs/training_phase01.json --device auto

# List runs, inspect, verify checkpoint, and generate offline HTML report
.\.venv\Scripts\rudra.exe runs
.\.venv\Scripts\rudra.exe verify-checkpoint --run-id <RUN_ID>
.\.venv\Scripts\rudra.exe report --run-id <RUN_ID>

# End-to-end Phase 01 founder launcher
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase01.ps1
```

Legacy Phase 00 commands (`.\.venv\Scripts\indian-ai-lab.exe` and `python -m indian_ai_lab.cli`) remain fully supported for backward compatibility.

## Key Documents
- Phase 05.1 launch and verification guide: [documentation/PHASE_05_1_VERIFICATION.md](documentation/PHASE_05_1_VERIFICATION.md)
- Canonical status: [CURRENT_STATUS.md](CURRENT_STATUS.md)
- Brand identity: [documentation/BRAND_IDENTITY.md](documentation/BRAND_IDENTITY.md)
- Engineering & security rules: [PROJECT_RULES.md](PROJECT_RULES.md)
- GitHub workflow: [documentation/GITHUB_WORKFLOW.md](documentation/GITHUB_WORKFLOW.md)
- Training engine & checkpoints: [documentation/TRAINING_ENGINE.md](documentation/TRAINING_ENGINE.md), [documentation/CHECKPOINT_FORMAT.md](documentation/CHECKPOINT_FORMAT.md)
- Resource management: [documentation/RESOURCE_MANAGEMENT.md](documentation/RESOURCE_MANAGEMENT.md)
- Phase 01 user guide: [documentation/PHASE01_USER_GUIDE.md](documentation/PHASE01_USER_GUIDE.md)
- Security baseline: [documentation/SECURITY_BASELINE.md](documentation/SECURITY_BASELINE.md)

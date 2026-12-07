# RUDRA — by TEAM HIND

> **Built in India. Powered by its people.**

**Team Identity:** TEAM HIND *(engineering project team; legacy Phase 00 name: INDIAN AI LAB)*  
**Platform:** RUDRA (Local AI Training Engine — Phase 01)  
**Future Language Model Name:** Undecided *(using neutral identifiers such as `experimental_mlp`)*

RUDRA is our modular, consumer-hardware-first AI training platform, currently running as a verified **local training foundation** on Windows 11 (`4 GB` VRAM GTX 1650 `sm_75`, `8 GB` RAM). Distributed WAN computing (Phases 05–09) and coding datasets/tokenizers/Transformers (Phases 02–04) are not yet implemented.

## Quick Start (PowerShell)

Always run commands with the isolated `.venv` interpreter:

```powershell
cd C:\INDIAN_AI_LAB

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
- Canonical status: [CURRENT_STATUS.md](CURRENT_STATUS.md)
- Brand identity: [documentation/BRAND_IDENTITY.md](documentation/BRAND_IDENTITY.md)
- Engineering & security rules: [PROJECT_RULES.md](PROJECT_RULES.md)
- GitHub workflow: [documentation/GITHUB_WORKFLOW.md](documentation/GITHUB_WORKFLOW.md)
- Training engine & checkpoints: [documentation/TRAINING_ENGINE.md](documentation/TRAINING_ENGINE.md), [documentation/CHECKPOINT_FORMAT.md](documentation/CHECKPOINT_FORMAT.md)
- Resource management: [documentation/RESOURCE_MANAGEMENT.md](documentation/RESOURCE_MANAGEMENT.md)
- Phase 01 user guide: [documentation/PHASE01_USER_GUIDE.md](documentation/PHASE01_USER_GUIDE.md)
- Security baseline: [documentation/SECURITY_BASELINE.md](documentation/SECURITY_BASELINE.md)

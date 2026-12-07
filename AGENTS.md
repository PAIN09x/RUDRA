# AGENTS.md — AI Engineering Agent Instructions (INDIAN AI LAB)

This file defines mandatory operating rules for any AI coding agent (Codex, Antigravity, or other assistants) working in `C:\INDIAN_AI_LAB`.

## Mandatory Startup Sequence
1. Read `CURRENT_STATUS.md` first to verify the currently authorized phase, active hardware profile, and open blockers.
2. Read `PROJECT_RULES.md` to review non-negotiable engineering, security, and phase-boundary rules.
3. Read `documentation/COMPATIBILITY_MATRIX.md` before modifying Python or PyTorch dependencies.

## Non-Negotiable Rules
- **Phase Boundary:** Implement ONLY the phase marked `AUTHORIZED` in `CURRENT_STATUS.md`. Never prematurely implement future phases.
- **No Fabrication:** Never fabricate test results, benchmark numbers, training metrics, or hardware capabilities.
- **Preserve Existing Work:** Do not delete or overwrite existing user files without explicit founder approval.
- **Regression Testing:** Run `.venv\Scripts\python.exe -m pytest` and `.venv\Scripts\python.exe -m ruff check .` after code changes.
- **No Silent Substitution:** Never replace our scratch-trained model objective with external LLM APIs or pretrained model weights.
- **Minimal Dependencies:** Do not add heavy ML frameworks (Transformers, DeepSpeed, Ray, TensorFlow, JAX, Docker, etc.) unless explicitly authorized in the active phase.
- **Approval Gate:** Request founder approval before destructive operations, system-wide installations, driver updates, firewall/port changes, or machine reboots.
- **Privacy & Security:** Never publish private code/data, commit secrets, or load untrusted pickle files.
- **Decision Logging:** Record significant architectural decisions in `documentation/decisions/` and blockers in `CURRENT_STATUS.md`.
- **Founder Review Gate:** Update `CURRENT_STATUS.md` and documentation at phase completion, then stop for founder review before starting the next phase.

## Canonical Sources
- Active phase & status: `CURRENT_STATUS.md`
- Engineering & security rules: `PROJECT_RULES.md`
- Compatibility decisions: `documentation/COMPATIBILITY_MATRIX.md`

# AGENTS.md — AI Engineering Agent Instructions (TEAM HIND — RUDRA)

This file defines mandatory operating rules for any AI coding agent (Codex, Antigravity, or other assistants) working in `C:\INDIAN_AI_LAB`.

## Mandatory Startup Sequence
1. Read `CURRENT_STATUS.md` first to verify the currently authorized phase, active hardware profile, and open blockers.
2. Read `PROJECT_RULES.md` to review non-negotiable engineering, security, brand, and phase-boundary rules.
3. Read `documentation/BRAND_IDENTITY.md` and `documentation/COMPATIBILITY_MATRIX.md` before modifying branding, CLI names, or dependencies.

## Non-Negotiable Rules
- **Phase Boundary:** Implement ONLY the phase marked `AUTHORIZED` in `CURRENT_STATUS.md`. Never prematurely implement future phases.
- **Brand Discipline:** Use **TEAM HIND** (team) and **RUDRA** (platform). Never invent a commercial name for the future language model; use neutral identifiers (`experimental_mlp`, `scratch_python_model`).
- **Compatibility:** Preserve `C:\INDIAN_AI_LAB\`, the `indian_ai_lab` Python import namespace, and Phase 00 CLI commands alongside `rudra`.
- **No Fabrication:** Never fabricate test results, benchmark numbers, training metrics, GitHub URLs, or CI statuses.
- **Preserve Existing Work:** Do not delete or overwrite existing user files or historical Phase 00 evidence without explicit founder approval.
- **Regression Testing:** Run `.venv\Scripts\python.exe -m pytest` and `.venv\Scripts\python.exe -m ruff check .` after code changes.
- **No Silent Substitution:** Never replace our scratch-trained model objective with external LLM APIs or pretrained model weights.
- **Approval Gate:** Request founder approval before destructive operations, force pushes, public releases, license changes, driver updates, or machine reboots.
- **Privacy & Security:** Run pre-push secret/privacy audits before pushing; never publish private credentials, raw machine logs, `.venv/`, or checkpoints.
- **Founder Review Gate:** Update `CURRENT_STATUS.md` and documentation at phase completion, then stop for founder review before starting the next phase.

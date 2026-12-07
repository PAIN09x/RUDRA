# GEMINI.md — Antigravity / Gemini Agent Instructions (INDIAN AI LAB)

This file mirrors `AGENTS.md` so Antigravity and other AI agents share one consistent workflow without contradicting `CURRENT_STATUS.md` or `PROJECT_RULES.md`.

## Before Doing Any Work
1. Read `CURRENT_STATUS.md` (single canonical source of project phase and status).
2. Read `PROJECT_RULES.md` (non-negotiable rules, security baseline, and quality standards).
3. Inspect existing code and Git status before editing.

## Execution Standards
- Implement **only** the currently authorized phase listed in `CURRENT_STATUS.md`.
- Use the isolated project virtual environment `.venv\Scripts\python.exe` for all Python commands, tests, and scripts.
- Preserve existing functionality and comments.
- Never fabricate metrics, benchmarks, or test passes. Report `BLOCKED` or `FAIL` honestly if a hardware or environment check fails.
- Never substitute external AI APIs or pretrained weights for scratch-trained model work.
- Do not introduce unnecessary dependencies or premature complexity.
- Ask founder approval before destructive actions, system-wide changes, driver changes, or reboots.
- Document architectural decisions in `documentation/decisions/`.
- Update `CURRENT_STATUS.md` and stop at the founder review gate upon phase completion.

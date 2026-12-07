# GitHub Workflow — TEAM HIND / RUDRA

**Private Repository:** `https://github.com/PAIN09x/RUDRA`

## Branch Policy
- **`main`:** Reviewed, verified baseline only. Never push unverified or failing work to `main`.
- **`feature/phase-01-training-engine`:** Active Phase 01 development branch.
- **No Force Push / No Public Releases:** Force pushes (`--force`) and automatic public releases are forbidden without explicit founder authorization.

## Pre-Push Checklist
1. Run local QA via `.venv\Scripts\python.exe`:
   - `pip check`
   - `ruff check .`
   - `pytest -v` (verifying both CPU and real CUDA tests locally)
2. Verify `.gitignore` keeps `.venv/`, `runs/`, `checkpoints/`, `logs/`, `.env*`, and `*.zip` untracked.
3. Run a secret/path scan before pushing (`git grep`).

Phase 02 depends on the hardened `feature/phase-01-training-engine` branch. While PR #1 is open against `main`, the dataset branch is a stacked branch. Any separate Phase 02 pull request should use the hardened Phase 01 branch as its base until the founder approves a merge. Dataset shards, raw downloads, private evaluation material, and checkpoints stay local.

## CPU-Only CI (`.github/workflows/ci.yml`)
- GitHub Actions runs on `ubuntu-latest` with `requirements-ci.txt` (lightweight CPU PyTorch wheels) so CI never downloads multi-gigabyte CUDA wheels or alters local CUDA requirements.
- Remote CI executes `pip check`, `ruff check .`, and `pytest -m "not cuda" -v`. Local CUDA verification remains mandatory on the founder workstation.

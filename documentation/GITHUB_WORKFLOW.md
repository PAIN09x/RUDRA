# GitHub Workflow — TEAM HIND / RUDRA

**Private Repository:** `https://github.com/PAIN09x/RUDRA`

## Branch Policy
- **`main`:** Reviewed, verified baseline only. Never push unverified or failing work to `main`.
- **`feature/phase-01-training-engine`:** Historical Phase 01 development branch.
- **No Force Push / No Public Releases:** Force pushes (`--force`) and automatic public releases are forbidden without explicit founder authorization.

## Pre-Push Checklist
1. Run local QA via `.venv\Scripts\python.exe`:
   - `pip check`
   - `ruff check .`
   - `pytest -v` (verifying both CPU and real CUDA tests locally)
2. Verify `.gitignore` keeps `.venv/`, `runs/`, `checkpoints/`, `logs/`, `.env*`, and `*.zip` untracked.
3. Run a secret/path scan before pushing (`git grep`).

PR #1 merged into `main`. The Phase 02.1 and 03 branch `feature/phase-03-universal-foundation` is based on Phase 02 commit `3fc7728` on `feature/phase-02-dataset-factory`. While Phase 02 remains outside `main`, that branch is the review base for inspecting the Phase 02.1 and 03 diff independently. Dataset shards, raw downloads, private evaluations, tokenizer models, migration packages, checkpoints and review ZIPs stay local.

## CPU-Only CI (`.github/workflows/ci.yml`)
- GitHub Actions runs on `ubuntu-latest` with `requirements-ci.txt` (lightweight CPU PyTorch wheels) so CI never downloads multi-gigabyte CUDA wheels or alters local CUDA requirements.
- Remote CI executes `pip check`, `ruff check .`, and `pytest -m "not cuda" -v`. Local CUDA verification remains mandatory on the founder workstation.

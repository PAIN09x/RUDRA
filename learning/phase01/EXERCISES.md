# RUDRA Phase 01 — Manual Exercises

Run any commands from `C:\INDIAN_AI_LAB` using `.venv\Scripts\python.exe`.

## Exercise 1 — Write a Mini Gradient Accumulation Check
Goal: Verify that 1 batch of 8 samples gives the same gradients as two micro-batches of 4 samples when scaled by `num_samples / 8`.
- Study: `src/indian_ai_lab/training/metrics.py` (`compute_weighted_microbatch_loss`).
- Try changing micro-batch sizes to unequal splits (`3` + `5` = `8`) and verify the gradients still match!

## Exercise 2 — Inspect a Resumable Checkpoint Generation
Goal: Run a short training job and inspect every artifact saved inside `checkpoints/phase01/<RUN_ID>/step_000040/`.
```powershell
.\.venv\Scripts\rudra.exe train --config configs/training_phase01.json --device auto --max-steps 40 --run-id study_run_01
.\.venv\Scripts\rudra.exe verify-checkpoint --run-id study_run_01
```
Open `checkpoints/phase01/study_run_01/step_000040/manifest.json` and `state.json` to see how SHA-256 hashes, `param_mapping`, `scheduler`, and `rng_states` are stored without `pickle`.

## Exercise 3 — Pause & Resume Manually
```powershell
.\.venv\Scripts\rudra.exe resume --run-id study_run_01
```
Check `runs/study_run_01/summary.json` and generate your offline HTML report:
```powershell
.\.venv\Scripts\rudra.exe report --run-id study_run_01
```

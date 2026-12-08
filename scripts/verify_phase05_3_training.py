"""Verify an isolated ARJUN checkpoint fork, safe stop, and resume through Studio's workspace."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from indian_ai_lab.utils.validation import atomic_write_json
from indian_ai_lab.web.state import Workspace


def checkpoint_hashes(root: Path) -> dict[str, str]:
    hashes = {}
    for file in root.iterdir():
        with file.open("rb") as handle:
            hashes[file.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def end(workspace: Workspace, run: str) -> dict:
    assert workspace.job is not None
    if workspace.job.process.wait(timeout=180):
        raise RuntimeError(f"Studio training exited with code {workspace.job.process.returncode}. Check local output.")
    with (workspace.root / "runs" / run / "summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    fields = ("status", "device_used", "parameter_count", "steps_completed", "valid_tokens_processed",
              "final_train_loss", "final_val", "tokens_per_sec", "peak_vram_allocated_mb",
              "peak_process_rss_mb", "last_checkpoint_generation", "resumed_from_generation",
              "preflight_available_ram_mb", "preflight_available_vram_mb")
    return {field: summary.get(field) for field in fields}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    workspace = Workspace(root, root / "runs" / "phase05_3_training_studio")
    baseline = root / "checkpoints" / "phase01" / "phase04_cuda_full" / "step_000018"
    before = checkpoint_hashes(baseline)
    source_state = json.loads((baseline / "state.json").read_text(encoding="utf-8"))
    preflight = workspace.telemetry()["resources"]
    run = workspace.begin_training("phase04_cuda", "cuda", 22, source=baseline.name)
    workspace.stop_training()
    stopped = end(workspace, run)
    assert stopped["steps_completed"] == 19, stopped
    workspace.begin_training("phase04_cuda", "cuda", 22, resume_id=run)
    resumed = end(workspace, run)
    assert resumed["steps_completed"] == 22 and resumed["resumed_from_generation"] == "step_000019", resumed
    after = checkpoint_hashes(baseline)
    assert before == after
    assert resumed["parameter_count"] == 705_408
    report = next(row for row in workspace.training_runs() if row["id"] == run)
    assert report["checkpoint"] == resumed["last_checkpoint_generation"]
    atomic_write_json(args.output, {"run": run, "preflight": preflight, "stopped": stopped, "resumed": resumed,
                     "source_files_unchanged": True, "source_step": 18, "source_hashes": before,
                     "new_valid_token_exposures": resumed["valid_tokens_processed"] - source_state["samples_processed"],
                     "history": report["history"],
                     "recorded_utc_epoch": time.time()})
    print(f"Studio ARJUN {run}, stop {stopped['steps_completed']}, resume {resumed['steps_completed']}")


if __name__ == "__main__":
    main()

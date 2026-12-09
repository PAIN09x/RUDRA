"""Verify an isolated bounded Studio continuation against the approved CUDA generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from indian_ai_lab.utils.validation import get_project_root, load_json_config
from indian_ai_lab.web.state import Workspace


def checkpoint_hashes(path: Path) -> dict[str, str]:
    hashes = {}
    for item in sorted(path.iterdir()):
        with item.open("rb") as stream:
            hashes[item.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def completed(state: Workspace, run_id: str, target: int) -> dict:
    deadline = time.monotonic() + 90
    resources = []
    while time.monotonic() < deadline:
        observation = state.telemetry()
        resources.append(observation["resources"])
        exit_code = observation["activity"]["exit_code"]
        if exit_code is not None:
            if exit_code:
                raise RuntimeError(f"Training subprocess exited with status {exit_code}.")
            break
        time.sleep(0.2)
    else:
        state.stop_training()
        raise RuntimeError("The bounded run exceeded its verification deadline.")
    run = next(item for item in observation["runs"] if item["id"] == run_id)
    if run["checkpoint_step"] != target:
        raise RuntimeError("The run did not commit the planned optimizer step.")
    summary = load_json_config(state.root / "runs" / run_id / "summary.json")
    return {
        "step": target, "checkpoint": run["checkpoint"], "parameters": summary["parameter_count"],
        "training_loss": run["metrics"]["train_loss"], "validation_loss": run["validation"][-1]["loss"],
        "tokens_per_sec": run["metrics"]["tokens_per_sec"], "summary_tokens_per_sec": summary["samples_per_sec"],
        "valid_token_exposures": run["metrics"]["valid_tokens_processed"],
        "minimum_sampled_free_ram_mib": min(row["ram_available_mib"] for row in resources),
        "peak_sampled_tree_rss_mib": max(row["tree_rss_mib"] for row in resources),
        "maximum_sampled_device_vram_used_mib": max(
            (row["gpu"]["vram_used_mb"] for row in resources if row["gpu"] and row["gpu"].get("vram_used_mb") is not None),
            default=None,
        ),
        "resources": run["metrics"]["resources"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = get_project_root()
    output = args.output.resolve()
    if not output.is_relative_to(root / "runs"):
        parser.error("Use a new output directory under runs.")
    output.mkdir()
    state = Workspace(root, output / "studio")
    _, approved = state.configured("phase04_cuda")
    source = approved.parent / "step_000018"
    before = checkpoint_hashes(source)
    source_state = load_json_config(source / "state.json")
    run_id = state.begin_training("phase04_cuda", "cuda", 20, source=source.name)
    fork = completed(state, run_id, 20)
    state.begin_training("phase04_cuda", "cuda", 22, resume_id=run_id)
    resumed = completed(state, run_id, 22)
    if checkpoint_hashes(source) != before:
        raise RuntimeError("Source generation hash changed.")
    report = {"run": run_id, "source": source.name, "source_hashes_unchanged": True,
              "source_valid_tokens": source_state.get("valid_tokens_processed", source_state.get("samples_processed")),
              "fork": fork, "resumed": resumed}
    (output / "evidence.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

"""Run the same bounded training workload against a selected repository checkout."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import psutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine_root.resolve() / "src"))

    from indian_ai_lab.storage.manifest import compute_sha256
    from indian_ai_lab.training.config import DataSpec, ModelSpec, Phase01Config, TrainingSpec
    from indian_ai_lab.training.engine import RudraTrainingEngine

    config = Phase01Config(
        model=ModelSpec(input_dim=32, hidden_dims=(512, 512, 512), num_classes=4, dropout=0.2),
        data=DataSpec(input_dim=32, train_samples=800, val_samples=48, test_samples=48),
        training=TrainingSpec(
            device=args.device, max_epochs=2, max_steps=20, micro_batch_size=16,
            gradient_accumulation_steps=2, eval_every_steps=10, checkpoint_every_steps=10,
        ),
    )
    with tempfile.TemporaryDirectory(prefix="rudra-hardening-bench-") as directory:
        start = time.perf_counter()
        result = RudraTrainingEngine(config, Path(directory)).run(run_id="benchmark")
        elapsed = time.perf_counter() - start
        generation = Path(directory) / "checkpoints/phase01/benchmark" / result["last_checkpoint_generation"]
        hashes = {
            file: compute_sha256(generation / file)
            for file in ("model.safetensors", "optimizer.safetensors")
        }
        memory = psutil.Process().memory_info()
        peak_wset = getattr(memory, "peak_wset", None)
        print(json.dumps({
            "device": args.device, "checkpoint_tensor_hashes": hashes, "end_to_end_seconds": round(elapsed, 3),
            "os_peak_rss_mib": round(peak_wset / 2**20, 2) if peak_wset is not None else None,
            **{key: result[key] for key in (
                "parameter_count", "steps_completed", "samples_processed", "final_val",
                "runtime_seconds", "peak_process_rss_mb", "peak_vram_allocated_mb", "peak_vram_reserved_mb",
            )},
        }, indent=2))


if __name__ == "__main__":
    main()

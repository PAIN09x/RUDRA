"""CLI commands for the foreground shared-training application."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def _run(args: argparse.Namespace) -> int:
    from indian_ai_lab.distributed.authority import Authority
    from indian_ai_lab.distributed.reporting import overview, render_report
    from indian_ai_lab.distributed.runner import credentials, demo, run_shared
    from indian_ai_lab.distributed.training import RunConfig
    from indian_ai_lab.utils.validation import atomic_write_json

    action = args.action
    if action == "start":
        result = run_shared(args.output, RunConfig(args.cluster_id, args.run_id, args.task, args.rounds))
        payload = {key: result[key] for key in ("run_id", "round", "coordinator", "epoch", "traffic", "resources")}
    elif action == "demo":
        evidence = overview(demo(args.output))
        atomic_write_json(args.output / "metrics.json", evidence)
        render_report(args.output / "RUDRA_SHARED_TRAINING_REPORT.html", evidence)
        passed = all(evidence[key]["numerically_equivalent"] for key in ("reference", "migrated_reference"))
        passed = passed and evidence["migration_bitwise_equal"] and evidence["pytorch"]["status"] != "FAIL"
        print(json.dumps({
            "status": "PASS" if passed else "FAIL", "metrics": str(args.output / "metrics.json"),
            "pytorch": evidence["pytorch"]["status"], "host_epochs": [1, *[t["new_epoch"] for t in evidence["migrated"]["transfers"]]],
        }))
        return 0 if passed else 1
    else:
        authority = Authority(args.run_dir)
        admin = credentials(args.run_dir)["admin"]
        if action == "stop":
            authority.stop(admin)
            payload = {"status": "stopped"}
        elif action == "transfer-host":
            manifest = authority.prepare(admin, args.target, trigger=args.trigger)
            until = time.monotonic() + 15
            while time.monotonic() < until:
                payload = authority.status(admin)
                if payload["epoch"] == manifest["epoch"] + 1 and payload["coordinator"] == args.target:
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("Transfer has not activated. The run remains quiesced.")
        else:
            state = authority.status(admin)
            payload = {"workers": state["workers"]} if action == "workers" else state
    print(json.dumps(payload, ensure_ascii=True))
    return 0


def add_shared_commands(commands: Any) -> None:
    for command, description in (
        ("start", "Run a foreground coordinator and two worker identities."),
        ("demo", "Execute the shared-training, migration and recovery comparisons."),
        ("status", "Read current durable run status."),
        ("workers", "List worker identities and process state."),
        ("transfer-host", "Authorize a planned transfer to the named local standby."),
        ("stop", "Stop a shared training run safely."),
    ):
        parser = commands.add_parser(command, help=description)
        parser.set_defaults(func=_run, action=command)
        if command in {"start", "demo"}:
            parser.add_argument("--output", type=Path, required=True)
        else:
            parser.add_argument("--run-dir", type=Path, required=True)
        if command == "start":
            parser.add_argument("--rounds", type=int, default=30)
            parser.add_argument("--task", choices=("linear_fp64", "torch_mlp_fp32"), default="linear_fp64")
            parser.add_argument("--cluster-id", default="rudra_local")
            parser.add_argument("--run-id", default="shared_training")
        if command == "transfer-host":
            parser.add_argument("--target", required=True, choices=("host_a", "host_b"))
            parser.add_argument("--trigger", default="planned", choices=("planned", "simulated_thermal_warning"))

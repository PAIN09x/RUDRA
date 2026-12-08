"""Exercise the local native runtime or measure a completed Connect pilot."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import psutil

from indian_ai_lab.connect.native import HTTPSWorker, _parse_pair, run_session
from indian_ai_lab.connect.protocol import Policy
from indian_ai_lab.distributed.artifacts import verified_pair
from indian_ai_lab.distributed.authority import Authority
from indian_ai_lab.distributed.training import compute, reference


def native() -> dict:
    origin, code = _parse_pair(sys.stdin.readline())
    if urlsplit(origin).hostname != "127.0.0.1":
        raise ValueError("QA native workers are restricted to loopback.")
    transport = HTTPSWorker(origin)
    secret = secrets.token_hex(32)
    transport.call("activate", {"code": code, "worker": secret})
    transport.token = secret
    receipts = []
    started = time.perf_counter()

    def controls(wait: float) -> str:
        time.sleep(wait)
        return ""

    result = run_session(transport, Policy(80, 60), controls, receipts.append, share_hardware=True)
    return {"exit": result, "receipts": receipts, "seconds": time.perf_counter() - started,
            "rss_bytes": psutil.Process().memory_info().rss}


def report(root: Path) -> dict:
    authority = Authority(root)
    config = authority.config()
    expected, expected_gradients = reference(config)
    with authority.session() as conn:
        rounds = conn.execute("SELECT * FROM rounds ORDER BY round").fetchall()
        run = conn.execute("SELECT * FROM run").fetchone()
        current = authority._current(run)[1]["state"]
        jobs = conn.execute("""
            SELECT jobs.round, jobs.slot, jobs.result FROM jobs JOIN rounds USING (round, epoch)
            WHERE jobs.update_id IS NOT NULL ORDER BY jobs.round, jobs.slot
            """).fetchall()
        traffic = dict(conn.execute("SELECT request_bytes,response_bytes FROM traffic").fetchone())
        events = dict(conn.execute("SELECT kind, count(*) FROM events GROUP BY kind"))
        items = []
        for job in jobs:
            item = json.loads(job["result"])
            batch_start, count = config.ranges(job["round"])[job["slot"]]
            previous = conn.execute("SELECT * FROM rounds WHERE round=?", (job["round"] - 1,)).fetchone()
            if previous is None:
                parameters = config.initial_state()["parameters"]
            else:
                _, artifact = verified_pair(root, previous["host"], config, previous["round"],
                                            previous["checksum"], previous["bytes"])
                parameters = artifact["state"]["parameters"]
            gradient, loss = compute(config, parameters, batch_start, count)
            items.append({"round": job["round"], "slot": job["slot"], "count": item["count"],
                          "gradient_max_abs_diff": max(abs(a - b) for a, b in zip(gradient, item["gradient_sum"], strict=True)),
                          "loss_abs_diff": abs(loss - item["loss_sum"]),
                          "compute_ms": (item["end_ns"] - item["start_ns"]) / 1e6})
    gradient_diff = max((abs(a - b) for row, gradient in zip(rounds, expected_gradients, strict=True)
                         for a, b in zip(json.loads(row["gradient"]), gradient, strict=True)), default=0.0)
    parameter_diff = max(abs(a - b) for a, b in zip(current["parameters"], expected["parameters"], strict=True))
    return {"rounds": len(rounds), "updates": len(items), "samples": sum(r["count"] for r in rounds),
            "per_update": items, "aggregate_gradient_max_abs_diff": gradient_diff, "parameter_max_abs_diff": parameter_diff,
            "checkpoint_sha256": run["checksum"], "json_payload_bytes": traffic, "events": events}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native-local", "ledger"))
    parser.add_argument("path", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "native-local":
        result = native()
    else:
        if args.path is None:
            parser.error("Pass the dedicated ledger run directory.")
        result = report(args.path)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

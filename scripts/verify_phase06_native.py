"""Exercise the installed CPU or CUDA worker through real local Connect HTTP."""

from __future__ import annotations

import argparse
import secrets
import threading
import time
from pathlib import Path

import psutil

from indian_ai_lab.connect.decoder import DecoderPilot, debug_config
from indian_ai_lab.connect.native import HTTPSWorker
from indian_ai_lab.connect.native_decoder import TorchDecoder, run_session
from indian_ai_lab.connect.protocol import Policy
from indian_ai_lab.connect.service import Pilot, WorkerServer
from indian_ai_lab.utils.validation import atomic_write_json, get_project_root


def verify(root: Path, device: str) -> dict:
    started = time.perf_counter()
    compute = TorchDecoder(device)
    config = debug_config(get_project_root(), root.with_name(root.name + "_inputs"), root.name, 3)
    with WorkerServer(0) as server:
        pilot = server.pilot = Pilot(root, server.server_port, dynamic=True, decoder=DecoderPilot(config))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1})
        thread.start()
        try:
            participant, invitation = pilot.invites.create({
                "node": "worker_a", "label": "Local QA", "mode": "native", "audience": "local",
                "workload": config.task, "expires": 120, "seconds": 120, "duty": 100,
            })
            device_credential = secrets.token_hex(32)
            pilot.invites.redeem(invitation, device_credential, "local")
            pilot.change(participant, True)
            code = pilot.invites.pair(device_credential, "local")
            client = HTTPSWorker(server.origin)
            token = secrets.token_hex(32)
            client.call("activate", {"code": code, "worker": token})
            client.token = token
            timing = []
            run_session(client, compute, Policy(100, 60), timing.append)
            report = pilot.report()
            if not report["training_complete"] or len(timing) != 6:
                raise RuntimeError("Native worker did not complete all three two-slot rounds.")
            contributions = report["devices"][0]["contribution"]
            if contributions["committed"] != 6 or sum(item["valid_tokens"] for item in timing) != contributions["samples"]:
                raise RuntimeError("Native measurement and committed ledger do not match.")
            process = psutil.Process()
            return {"device": device, "workload": report["workload"], "rounds": report["round"],
                    "valid_tokens": contributions["samples"], "traffic_bytes": report["traffic_bytes"],
                    "checkpoint": report["checkpoint"], "measurements": timing,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "process_tree_rss_mib_at_completion": sum(item.memory_info().rss for item in [
                        process, *process.children(recursive=True),
                    ]) / 1024**2}
        finally:
            server.shutdown()
            thread.join(5)
            pilot.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atomic_write_json(args.output, verify(args.run.resolve(), args.device))

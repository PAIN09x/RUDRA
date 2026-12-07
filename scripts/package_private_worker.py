"""Build the Windows x64 lightweight worker ZIP from approved source files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "src/indian_ai_lab"
WORKER_FILES = (
    "scripts/setup_private_worker.ps1",
    f"{PACKAGE}/__init__.py",
    f"{PACKAGE}/data_factory/__init__.py",
    f"{PACKAGE}/data_factory/config.py",
    f"{PACKAGE}/distributed/__init__.py",
    f"{PACKAGE}/distributed/artifacts.py",
    f"{PACKAGE}/distributed/authority.py",
    f"{PACKAGE}/distributed/binary_transport.py",
    f"{PACKAGE}/distributed/private_network.py",
    f"{PACKAGE}/distributed/private_pilot.py",
    f"{PACKAGE}/distributed/process.py",
    f"{PACKAGE}/distributed/training.py",
    f"{PACKAGE}/utils/__init__.py",
    f"{PACKAGE}/utils/validation.py",
)
REQUIREMENTS = (
    "psutil==7.2.2 --hash=sha256:eb7e81434c8d223ec4a219b5fc1c47d0417b12be7ea866e24fb5ad6e84b3d988\n"
)
INSTRUCTIONS = r"""# RUDRA lightweight private worker v1.1

Use 64-bit CPython 3.12 on Windows. Verify the ZIP's SHA-256 with the founder before extracting.
In an extracted directory, run:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --require-hashes --only-binary=:all: -r requirements-worker.txt
    .\scripts\setup_private_worker.ps1 -Config .\peer.json -Node worker_b -Preflight
    .\scripts\setup_private_worker.ps1 -Config .\peer.json -Node worker_b -OptIn -Enroll

Provision the approved overlay, peer.json, public CA certificate, and invitation with the founder.
Save the issued per-worker key privately. To reconnect, omit -Enroll and enter that key.
Ctrl+C disconnects. The lightweight workload uses one CPU thread and needs no CUDA, PyTorch, or private dataset.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        checksums = {}
        for relative in WORKER_FILES:
            content = (ROOT / relative).read_bytes()
            archive.writestr(relative, content)
            checksums[relative] = hashlib.sha256(content).hexdigest()
        for name, content in (("requirements-worker.txt", REQUIREMENTS), ("README.md", INSTRUCTIONS)):
            archive.writestr(name, content)
            checksums[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        archive.writestr("manifest.json", json.dumps({"version": "1.1", "protocol": 1, "sha256": checksums}, indent=2))
    with ZipFile(args.output) as archive:
        if archive.testzip() is not None or any(hashlib.sha256(archive.read(name)).hexdigest() != sha
                                              for name, sha in checksums.items()):
            raise ValueError("Worker archive failed integrity verification")
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

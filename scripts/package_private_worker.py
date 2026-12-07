"""Build the Windows x64 lightweight worker ZIP from approved source files."""

from __future__ import annotations

import argparse
import hashlib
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
INSTRUCTIONS = r"""# RUDRA lightweight private worker v1.0

Use 64-bit CPython 3.12 on Windows. Verify the ZIP's SHA-256 with the founder before extracting.
In an extracted directory, run:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --require-hashes --only-binary=:all: -r requirements-worker.txt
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
        for relative in WORKER_FILES:
            archive.write(ROOT / relative, relative)
        archive.writestr("requirements-worker.txt", REQUIREMENTS)
        archive.writestr("README.md", INSTRUCTIONS)
    with ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Worker archive failed integrity verification")
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

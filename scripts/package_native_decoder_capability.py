"""Build the local, runtime-reusing Windows Transformer capability kit."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from indian_ai_lab.connect.tensors import WIRE
from indian_ai_lab.distributed.training import DECODER_TASK

ROOT = Path(__file__).resolve().parents[1]
GUIDE = """# RUDRA local native debug Transformer capability

Verify the complete ZIP's SHA-256 against the founder's trusted digest before extraction.
This kit reuses an approved Windows x64 Python 3.12 runtime with RUDRA, PyTorch and its dependencies already installed.
Choose CPU with a CPU or CUDA PyTorch build. Choose CUDA only if the installed build supports the GPU and driver.
From the extracted directory, run:

    .\\start_native_decoder_capability.ps1 -RuntimePython <approved-python.exe> -Device cpu -Preflight
    .\\start_native_decoder_capability.ps1 -RuntimePython <approved-python.exe> -Device cpu -OptIn

Create and approve a local native debug invitation in Studio. Paste its pairing link into the private prompt,
then confirm the requested compute policy. Stop the foreground worker with Ctrl+C. Revoke the invitation in Studio
if the device no longer participates. Uninstall the kit by removing its extracted directory after the worker stops.
The reused runtime is independently managed. This kit makes no Windows security policy or driver changes.
Remote Transformer pairing requires a separately verified scoped HTTPS route and remains disabled.
"""


def build(output: Path) -> str:
    launcher = ROOT / "scripts/start_native_decoder_capability.ps1"
    module = ROOT / "src/indian_ai_lab/connect/native_decoder.py"
    entries = {launcher.name: launcher.read_bytes(), "README.md": GUIDE.encode()}
    manifest = {"schema_version": 1, "capability_version": "0.1.0", "scope": "local_loopback", "wire": WIRE,
                "workload": DECODER_TASK, "devices": ["cpu", "cuda"], "runtime": "approved Windows x64 Python 3.12",
                "native_decoder_sha256": sha256(module.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                "sha256": {name: sha256(content).hexdigest() for name, content in entries.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    with ZipFile(output) as archive:
        if archive.testzip() is not None or assert_manifest(archive) != manifest:
            raise ValueError("Native capability archive failed verification")
    return sha256(output.read_bytes()).hexdigest()


def assert_manifest(archive: ZipFile) -> dict:
    manifest = json.loads(archive.read("manifest.json"))
    expected = manifest["sha256"]
    if sorted(archive.namelist()) != sorted(["manifest.json", *expected]) or any(
        sha256(archive.read(name)).hexdigest() != checksum for name, checksum in expected.items()
    ):
        raise ValueError("Native capability archive member differs from its manifest")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(build(parser.parse_args().output))

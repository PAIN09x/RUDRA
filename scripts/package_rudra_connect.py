"""Build an unsigned, application-local Windows x64 launcher with pinned CPython."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from indian_ai_lab.connect.protocol import VERSION

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "3.13.17"
RUNTIME_URL = f"https://www.python.org/ftp/python/{PYTHON}/python-{PYTHON}-embed-amd64.zip"
RUNTIME_SHA256 = "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38"
WORKER_FILES = (
    "__init__.py",
    "connect/__init__.py",
    "connect/native.py",
    "connect/protocol.py",
    "data_factory/__init__.py",
    "data_factory/config.py",
    "distributed/__init__.py",
    "distributed/artifacts.py",
    "distributed/training.py",
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def worker_payload(runtime: bytes) -> tuple[bytes, dict[str, str]]:
    if sha(runtime) != RUNTIME_SHA256:
        raise ValueError("The official Windows runtime SHA-256 differs from the pinned digest.")
    checksums = {}
    buffer = BytesIO()
    with ZipFile(BytesIO(runtime)) as source, ZipFile(buffer, "w", compression=ZIP_DEFLATED) as target:
        for member in source.infolist():
            filename = PurePosixPath(member.filename)
            if len(filename.parts) != 1 or str(filename) in (".", "..") or "\\" in member.filename:
                raise ValueError("Unexpected runtime archive layout.")
            if member.is_dir():
                continue
            payload = source.read(member)
            if member.filename == "python313._pth":
                payload = b"python313.zip\n.\nsrc\n"
            target.writestr(member.filename, payload)
            checksums[member.filename] = sha(payload)
        for name in WORKER_FILES:
            relative = f"src/indian_ai_lab/{name}"
            payload = (ROOT / relative).read_bytes()
            target.writestr(relative, payload)
            checksums[relative] = sha(payload)
    return buffer.getvalue(), checksums


def build(runtime: bytes, output: Path, compiler: Path) -> dict:
    if output.suffix.lower() != ".exe" or output.exists() or output.with_suffix(".manifest.json").exists():
        raise ValueError("Choose a new .exe and manifest output.")
    payload, checksums = worker_payload(runtime)
    with tempfile.TemporaryDirectory(prefix="rudra-connect-build-") as temporary:
        directory = Path(temporary)
        archive, pins, compiled = (directory / name for name in ("runtime.zip", "pins.cs", "RUDRA-Connect.exe"))
        archive.write_bytes(payload)
        pins.write_text(f'internal static class BuildPins {{ internal const string Payload = "{sha(payload)}"; }}',
                        encoding="ascii")
        subprocess.run([compiler, "/nologo", "/target:exe", "/platform:x64", "/optimize+",
                        "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
                        f"/out:{compiled}", f"/resource:{archive},RUDRA.Runtime",
                        ROOT / "scripts" / "connect_launcher.cs", pins], check=True, timeout=90)
        test = subprocess.check_output([compiled, "--self-test"], timeout=45, text=True)
        if json.loads(test)["python"] != PYTHON:
            raise ValueError("The compiled launcher did not start its pinned runtime.")
        executable = compiled.read_bytes()
    manifest = {"protocol": VERSION, "platform": "windows-x64", "authenticode": "unsigned",
                "runtime": f"CPython {PYTHON}", "runtime_url": RUNTIME_URL, "runtime_sha256": RUNTIME_SHA256,
                "runtime_license": "LICENSE.txt", "payload_sha256": sha(payload), "files_sha256": checksums,
                "bytes": len(executable), "sha256": sha(executable)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(executable)
    with output.with_suffix(".manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_zip", type=Path, help=f"Pinned Windows x64 embeddable ZIP from {RUNTIME_URL}")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Use the Windows x64 founder workstation to compile the launcher.")
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    manifest = build(args.runtime_zip.read_bytes(), args.output, compiler)
    print(manifest["sha256"])


if __name__ == "__main__":
    main()

"""Run real Chromium and native Connect computation through an isolated TLS gateway fixture."""

import argparse
import base64
import hashlib
import os
import secrets
import shutil
import socket
import ssl
import subprocess
import threading
from pathlib import Path

from provision_private_tls import issue, protect

from indian_ai_lab.connect.gateway import Gateway


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("launcher", type=Path)
    parser.add_argument("--openssl", type=Path, required=True)
    parser.add_argument("--studio-state", type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    if not target.is_relative_to(Path.cwd() / "runs"):
        parser.error("Use a new output directory under runs.")
    target.mkdir(exist_ok=False)
    private = target / "fixture"
    private.mkdir(mode=0o700)
    protect(private)
    cert, private_key, ca = issue(args.openssl, private, "127.0.0.1")
    pub = subprocess.check_output([args.openssl, "x509", "-in", cert, "-pubkey", "-noout"], timeout=10)
    der = subprocess.check_output([args.openssl, "pkey", "-pubin", "-outform", "DER"], input=pub, timeout=10)
    spki = base64.b64encode(hashlib.sha256(der).digest()).decode()
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    origin = f"https://127.0.0.1:{port}"
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, private_key)
    key = secrets.token_hex(32)
    run = "connect_qa_" + secrets.token_hex(5)
    env = {**os.environ, "RUDRA_GATEWAY_KEY": key, "SSL_CERT_FILE": str(ca),
           "RUDRA_QA_GATEWAY": origin, "RUDRA_QA_SPKI": spki, "RUDRA_QA_CONNECT_RUN": run}
    if args.studio_state:
        env["RUDRA_QA_STUDIO_STATE"] = str(args.studio_state.resolve())
    with Gateway(port, origin, key, run, tls=tls) as gateway:
        thread = threading.Thread(target=gateway.serve_forever)
        thread.start()
        try:
            subprocess.run([shutil.which("node"), "scripts/verify_rudra_connect_browser.mjs", target,
                            args.launcher.resolve()], env=env, check=True, timeout=210)
        finally:
            gateway.shutdown()
            thread.join()


if __name__ == "__main__":
    main()

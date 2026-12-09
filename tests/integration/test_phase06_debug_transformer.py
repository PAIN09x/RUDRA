"""Numerical and persistent ledger checks for the Connect debug Transformer."""

from __future__ import annotations

import json
import secrets
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import load, load_file, save

from indian_ai_lab.connect.decoder import DecoderPilot, debug_config
from indian_ai_lab.connect.gateway import TENSOR_UPLOAD, decode_pull, encode_pull
from indian_ai_lab.connect.native_decoder import TorchDecoder
from indian_ai_lab.connect.service import Pilot
from indian_ai_lab.connect.tensors import CHUNK, WIRE, pack, reference, unpack, validate_chunk
from indian_ai_lab.data_factory.config import sha256
from indian_ai_lab.distributed.authority import Conflict
from indian_ai_lab.distributed.binary_transport import Artifact
from indian_ai_lab.distributed.decoder_run import checkpoint, gradient_path, gradient_sums
from indian_ai_lab.distributed.training import DECODER_TASK

ROOT = Path(__file__).resolve().parents[2]


def test_concurrent_browser_download_schedule():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to run the browser transport simulation.")
    subprocess.run([node, str(ROOT / "scripts" / "verify_decoder_download.mjs")], check=True, timeout=15,
                   capture_output=True, text=True)


@pytest.fixture
def decoder(tmp_path, monkeypatch):
    # Resource admission has its own tests and real hardware runs.
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    monkeypatch.setattr("indian_ai_lab.distributed.process.check_memory", lambda *_: None)
    return DecoderPilot(debug_config(ROOT, tmp_path / "inputs", "debug", 3))


def test_decoder_rejects_invalid_gradient_before_mutating_runtime(decoder, tmp_path):
    runtime = decoder.config.runtime(tmp_path)
    runtime.apply({name: torch.ones_like(parameter) for name, parameter in runtime.parameters.items()})
    parameters = runtime.parameters
    before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    gradients = {name: parameter.grad for name, parameter in parameters.items()}
    first = next(iter(parameters))
    gradient = gradients[first]
    invalid = [
        {name: value for name, value in gradients.items() if name != first},
        {**gradients, "unexpected": gradient},
        {**gradients, first: gradient.flatten()[:1]},
        {**gradients, first: gradient.double()},
        {**gradients, first: torch.full_like(gradient, float("nan"))},
        {**gradients, first: torch.full_like(gradient, float("inf"))},
    ]
    for update in invalid:
        with pytest.raises(ValueError, match="Gradient names|Non-finite"):
            runtime.apply(update)
    for name, parameter in parameters.items():
        assert torch.equal(parameter, before[name])
        assert parameter.grad is gradients[name]
        assert runtime.optimizer.state[parameter]["step"].item() == 1
    assert runtime.scheduler.last_epoch == 1


def test_trace_browser_debug_against_pytorch(decoder, tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to run the production browser compute module independently.")
    runtime = decoder.config.runtime(tmp_path)
    indices = torch.tensor([[2, 20, 300, 9, 0, 4] + [0] * 26, [0] * 32])
    labels = torch.tensor([[20, 300, 9, -100, -100, 30] + [-100] * 26, [-100] * 32])
    captured = {}
    hook = runtime.model.blocks[0].register_forward_hook(lambda _m, _i, value: captured.update(block=value.detach()))
    logits = runtime.model(indices, indices.ne(decoder.descriptor["pad_id"])).detach()
    hook.remove()
    grads, loss, count = gradient_sums(runtime.model, indices, labels, decoder.descriptor["pad_id"])
    model_path = tmp_path / "model.safe"
    model_path.write_bytes(save(runtime.model.state_dict()))
    fixture = {"descriptor": decoder.descriptor, "x": indices.tolist(), "y": labels.tolist()}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    out = tmp_path / "grad.safe"
    uri = (ROOT / "src/indian_ai_lab/connect/assets/decoder.js").as_uri()
    script = f"""
import {{readFileSync, writeFileSync}} from 'node:fs';
import {{computeDecoder, layout, loadWeights, saveGradients}} from {json.dumps(uri)};
const {{descriptor, x, y}} = JSON.parse(readFileSync(process.argv[1]));
const model = Uint8Array.from(readFileSync(process.argv[2])).buffer;
const shapes = layout(descriptor.model);
const trace = {{block: [], logits: []}};
const result = computeDecoder(descriptor, x, y, loadWeights(model, shapes),
  (name, values) => trace[name].push(...values));
writeFileSync(process.argv[3], new Uint8Array(saveGradients(result.gradients, shapes)));
console.log(JSON.stringify({{...trace, loss: result.loss, count: result.count}}));
"""
    result = subprocess.run([node, "--input-type=module", "-e", script, str(path), str(model_path), str(out)],
                            check=True, capture_output=True, text=True, timeout=20)
    actual = json.loads(result.stdout)
    assert actual["count"] == count == 4
    assert actual["loss"] == pytest.approx(loss, abs=1e-5)
    for key, expected in (("block", captured["block"]), ("logits", logits)):
        torch.testing.assert_close(torch.tensor(actual[key]), expected.flatten(), atol=2e-6, rtol=2e-5)
    browser_grads = load_file(out)
    assert set(browser_grads) == set(grads)
    for name, expected in grads.items():
        torch.testing.assert_close(browser_grads[name], expected, atol=3e-6, rtol=2e-5)


def enroll(pilot, node, mode="browser"):
    audience = "local"
    identifier, invite = pilot.invites.create({
        "node": node, "label": node, "mode": mode, "audience": audience,
        "workload": DECODER_TASK, "expires": 120, "seconds": 90, "duty": 100,
    })
    credential = secrets.token_hex(32)
    pilot.invites.redeem(invite, credential, audience)
    pilot.change(identifier, True)
    if mode == "native":
        code = pilot.invites.pair(credential, audience)
        credential = secrets.token_hex(32)
        pilot.invites.activate(code, credential, audience)
    return identifier, credential


def session(pilot, credential, *, mode="browser"):
    nonce = secrets.token_hex(32)

    def call(operation, payload, data=None):
        return pilot.worker(operation, credential, "local", {"nonce": nonce, "payload": payload}, data)

    options = {"mode": mode, "workload": DECODER_TASK, "consent": True, "duty": 100, "seconds": 60}
    with pytest.raises(ValueError, match="capability"):
        call("start", options)
    info = call("start", {**options, "capability": {
        "wire": WIRE, "architecture": "scratch_decoder_v1", "representation": "F32",
        "backend": "browser_cpu" if mode == "browser" else "torch_cpu",
    }})
    return call, info


def receive_job(pilot, node, call, info):
    pilot.active[node].next_claim = 0
    job = call("claim", {})["job"]
    bound = reference({**job, "identity": info["identity"]})
    info = call("tensor_describe", bound)
    artifact = Artifact(**info)
    parts = bytearray()
    for offset in range(0, artifact.size_bytes, CHUNK):
        header, data = unpack(call("tensor_get", {**bound, "offset": offset}))
        validate_chunk(header, data, offset, artifact.size_bytes)
        parts.extend(data)
    assert sha256(parts) == artifact.sha256
    return job, bound, bytes(parts)


def send_gradient(call, job, bound, weights, compute, *, interrupt=False):
    data, gradient, _ = compute.compute(job["decoder"], job, weights)
    assert len(load(gradient)) == 8
    data.pop("serialize_ms")
    body = {**bound, **data, "artifact": asdict(Artifact(len(gradient), sha256(gradient)))}
    assert call("tensor_begin", body) == {"offset": 0}
    for offset in range(0, len(gradient), CHUNK):
        chunk = gradient[offset:offset + CHUNK]
        header = {**bound, "offset": offset, "sha256": sha256(chunk)}
        if offset == 0:
            with pytest.raises(ValueError, match="checksum"):
                call("tensor_put", {**header, "sha256": "0" * 64}, chunk)
        assert call("tensor_put", header, chunk) == {"offset": offset + len(chunk)}
        if offset == 0:
            with pytest.raises(ValueError):
                call("tensor_put", header, chunk)
            if interrupt:
                call("stop", {"connection_lost": True})
                return body
    ack = call("tensor_finish", {**body, "timing": {"transfer_ms": 1, "serialize_ms": 1}})
    assert call("tensor_finish", body) == {**ack, "duplicate": True}
    return body


def test_dynamic_lease_tensor_retry_and_full_state_resume(decoder, tmp_path):
    root = tmp_path / "debug"
    pilot = Pilot(root, 18766, dynamic=True, decoder=decoder)
    compute = TorchDecoder("cpu")
    device_a, token_a = enroll(pilot, "worker_a", mode="native")
    device_b, token_b = enroll(pilot, "worker_b", mode="native")
    call_a, info_a = session(pilot, token_a, mode="native")
    job, bound, weights = receive_job(pilot, "worker_a", call_a, info_a)
    call_b, info_b = session(pilot, token_b, mode="native")
    assert call_b("claim", {})["job"] is None
    send_gradient(call_a, {**job, "decoder": info_a["decoder"]}, bound, weights, compute)
    job, bound, weights = receive_job(pilot, "worker_a", call_a, info_a)
    send_gradient(call_a, {**job, "decoder": info_a["decoder"]}, bound, weights, compute)
    pilot.tick()
    assert pilot.snapshot()["round"] == 1
    job, bound, weights = receive_job(pilot, "worker_a", call_a, info_a)
    old = send_gradient(call_a, {**job, "decoder": info_a["decoder"]}, bound, weights, compute, interrupt=True)
    assert not list(root.glob(".connect-tensor-*"))
    job, bound, weights = receive_job(pilot, "worker_b", call_b, info_b)
    assert job["slot"] == 1
    send_gradient(call_b, {**job, "decoder": info_b["decoder"]}, bound, weights, compute)
    job, bound, weights = receive_job(pilot, "worker_b", call_b, info_b)
    assert job["slot"] == 0 and job["attempt"] == 2
    with pytest.raises(Conflict):
        call_b("tensor_finish", old)
    send_gradient(call_b, {**job, "decoder": info_b["decoder"]}, bound, weights, compute)
    pilot.close()  # Restart with both accepted receipts still pending.
    pilot = Pilot(root, 18767, dynamic=True, decoder=decoder)
    try:
        pilot.tick()
        ledger = pilot.authority.status(pilot.keys["admin"], full=True)
        assert ledger["round"] == 2
        assert ledger["rounds"][0]["count"] != ledger["rounds"][1]["count"]
        contributions = {row["device_id"]: row["contribution"] for row in pilot.report()["devices"]}
        assert contributions[device_a]["committed"] == contributions[device_b]["committed"] == 2
        config = decoder.config
        runtime = config.runtime(root)
        data = runtime.data("train")
        total = 0
        for entry in ledger["rounds"]:
            step = entry["round"]
            sums = {name: torch.zeros_like(tensor, dtype=torch.float64) for name, tensor in runtime.parameters.items()}
            for slot in (0, 1):
                x, y = config.batch(data, step, slot)
                gradients, _, count = gradient_sums(runtime.model, x, y, runtime.task.tokenizer.pad_id)
                total += count
                for name in sums:
                    sums[name].add_(gradients[name])
            gradients = {name: (tensor / entry["count"]).float() for name, tensor in sums.items()}
            saved = load_file(gradient_path(root, entry["gradient"]["artifact"]["sha256"]))
            assert all(torch.equal(saved[name], tensor) for name, tensor in gradients.items())
            runtime.apply(gradients)
        last = ledger["rounds"][-1]
        path, _ = checkpoint(root, "host_a", config, 2, last["checksum"], last["bytes"])
        state = load_file(path / "model.safetensors")
        assert all(torch.equal(state[name], tensor) for name, tensor in runtime.model.state_dict().items())
        clone = config.runtime(root)
        metadata = clone.restore(path)
        assert metadata["samples_processed"] == total
        assert clone.scheduler.state_dict() == runtime.scheduler.state_dict()
        for name, param in clone.parameters.items():
            expected = runtime.optimizer.state[runtime.parameters[name]]
            assert all(torch.equal(expected[key], tensor) for key, tensor in clone.optimizer.state[param].items())
    finally:
        pilot.close()


def test_relay_keeps_tensor_binary_and_bounds_routing():
    raw = bytes(range(256)) * 96
    body = pack({"sha256": sha256(raw), "offset": 0}, raw)
    request = {"id": "1" * 64, "path": TENSOR_UPLOAD, "token": "2" * 64, "body": body}
    encoded = encode_pull(request)
    assert encoded.endswith(body) and len(encoded) < len(body) + 512
    assert decode_pull(encoded) == request
    with pytest.raises(ValueError):
        decode_pull(encoded + b"x" * CHUNK)

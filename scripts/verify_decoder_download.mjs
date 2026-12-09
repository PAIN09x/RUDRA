import assert from "node:assert/strict";
import {checksum} from "../src/indian_ai_lab/connect/assets/compute.js";
import {trainDecoder} from "../src/indian_ai_lab/connect/assets/tensor-client.js";

// Virtual time isolates the chunk scheduling from host timing and excludes protocol overhead.
const chunkSize = 24 * 1024;
const source = Uint8Array.from({length: 92112}, (_, index) => index % 251);
const digest = await checksum(source);
const checkpoint = "a".repeat(64);
const job = {epoch: 1, round: 1, version: 0, checkpoint_sha256: checkpoint};
const registration = {epoch: 1, identity: {model_id: "scratch_decoder"},
  decoder: {wire: "connect_decoder_v1", architecture: "scratch_decoder_v1"}};
const chunks = await Promise.all(Array.from({length: Math.ceil(source.length / chunkSize)}, async (_, index) => {
  const offset = index * chunkSize;
  const bytes = source.subarray(offset, offset + chunkSize);
  const header = new TextEncoder().encode(JSON.stringify({offset, sha256: await checksum(bytes)}));
  const frame = new Uint8Array(4 + header.length + bytes.length);
  new DataView(frame.buffer).setUint32(0, header.length);
  frame.set(header, 4);
  frame.set(bytes, 4 + header.length);
  return {bytes: bytes.length, frame};
}));

async function simulate({rtt, mbps, interrupted = false, corrupt = false}) {
  const requests = [];
  let computeCalls = 0;
  let clock = 0;
  let scheduled = false;
  let peak = 0;
  const batches = [];
  const active = {abort: new AbortController(), nonce: "local-fixture", worker: {async run({checkpoint: buffer}) {
    computeCalls++;
    assert.deepEqual(new Uint8Array(buffer), source);
    return {gradients: new ArrayBuffer(4), result: {count: 1}, serializeMs: 0};
  }}};
  const call = async (operation) => {
    if (operation === "tensor_describe") return {version: 1, sha256: digest, size_bytes: source.length};
    assert.equal(operation, "tensor_begin");
    return {duplicate: true};
  };
  const api = (operation, options) => new Promise((resolve, reject) => {
    assert.equal(operation, "worker/tensor_get");
    const index = options.body.payload.offset / chunkSize;
    requests.push({index, resolve, reject});
    if (scheduled) return;
    scheduled = true;
    queueMicrotask(() => {
      scheduled = false;
      const ready = requests.splice(0);
      peak = Math.max(peak, ready.length);
      batches.push(ready.map(({index}) => index));
      clock += rtt + ready.reduce((count, {index}) => count + chunks[index].bytes * 0.008 / mbps, 0);
      for (const request of ready.reverse()) {
        const {index} = request;
        if (interrupted && index === 1) {
          request.reject(new Error("Simulated transfer interruption"));
        } else {
          const frame = chunks[index].frame.slice();
          if (corrupt && index === 1) frame[frame.length - 1] ^= 1;
          request.resolve(frame.buffer);
        }
      }
    });
  });
  const result = trainDecoder({active, call, api, registration, job, reference: {}});
  if (interrupted || corrupt) {
    await assert.rejects(result, interrupted ? /transfer interruption/ : /integrity checks/);
    assert.equal(computeCalls, 0);
    assert.equal(active.weights, undefined);
    return;
  }
  assert.equal((await result).ack.duplicate, true);
  assert.deepEqual(batches, [[0, 1], [2, 3]]);
  assert.equal(peak, 2);
  await trainDecoder({active, call, api, registration, job, reference: {}});
  assert.equal(batches.length, 2);
  assert.equal(computeCalls, 2);
  return {rtt_ms: rtt, mbps, requests: chunks.length, optimized_ms: clock,
    serial_reference_ms: rtt * chunks.length + source.length * 0.008 / mbps};
}

const scenarios = [];
for (const [rtt, mbps] of [[20, 50], [100, 10], [200, 5], [300, 1]]) {
  scenarios.push(await simulate({rtt, mbps}));
}
await simulate({rtt: 100, mbps: 10, interrupted: true});
await simulate({rtt: 100, mbps: 10, corrupt: true});
console.log(JSON.stringify({mode: "virtual download latency simulation", payload_bytes: source.length,
  scenarios, interruption_rejected: true, corruption_rejected: true, verified_cache_reuse: true}, null, 2));

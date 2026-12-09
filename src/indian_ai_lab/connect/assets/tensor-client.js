import {checksum} from "./compute.js";

export const decoderTask = "causal_decoder_fp32";
export const capability = {backend: "browser_cpu", wire: "connect_decoder_v1",
  architecture: "scratch_decoder_v1", representation: "F32"};
const maxArtifact = 128 * 1024, chunk = 24 * 1024;
const downloadConcurrency = 2;
const digest = /^[a-f0-9]{64}$/;
const mime = "application/vnd.rudra.tensor.v1";

function decodeFrame(buffer) {
  if (buffer.byteLength < 5 || buffer.byteLength > 32768) throw new Error("Invalid binary frame.");
  const size = new DataView(buffer).getUint32(0);
  if (size < 1 || size > 4096 || size + 4 >= buffer.byteLength) throw new Error("Invalid frame header.");
  const header = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(new Uint8Array(buffer, 4, size)));
  return {header, bytes: new Uint8Array(buffer, 4 + size)};
}

function encodeFrame(header, bytes) {
  const text = new TextEncoder().encode(JSON.stringify(header));
  if (!text.length || text.length > 4096 || !bytes.length || bytes.length > chunk) throw new Error("Oversized frame.");
  const buffer = new ArrayBuffer(4 + text.length + bytes.length);
  new DataView(buffer).setUint32(0, text.length);
  new Uint8Array(buffer, 4).set(text);
  new Uint8Array(buffer, 4 + text.length).set(bytes);
  return buffer;
}

export async function trainDecoder({call, api, active, registration, job, reference}) {
  const signal = active.abort.signal;
  const identity = registration.identity;
  if (registration.decoder?.wire !== capability.wire || registration.decoder.architecture !== capability.architecture ||
      identity.model_id !== "scratch_decoder" || registration.epoch !== job.epoch ||
      job.version !== job.round - 1 || !digest.test(job.checkpoint_sha256)) throw new Error("Invalid decoder assignment.");
  const bound = {...reference, identity, checkpoint_sha256: job.checkpoint_sha256};
  const transfer = performance.now();
  let cached = active.weights;
  if (cached?.checkpoint !== job.checkpoint_sha256) {
    const artifact = await call("tensor_describe", bound);
    const {size_bytes: size, sha256} = artifact;
    if (artifact.version !== 1 || !digest.test(sha256) || !Number.isInteger(size) || size < 1 || size > maxArtifact) {
      throw new Error("Invalid weight artifact descriptor.");
    }
    const buffer = new ArrayBuffer(size);
    const download = async (offset) => {
      const frame = await api("worker/tensor_get", {body: {nonce: active.nonce, payload: {...bound, offset}},
        signal, binary: true});
      const {header, bytes} = decodeFrame(frame);
      if (header.offset !== offset || bytes.length !== Math.min(size - offset, chunk) ||
          header.sha256 !== await checksum(bytes)) throw new Error("Model chunk failed integrity checks.");
      new Uint8Array(buffer).set(bytes, offset);
    };
    // The download endpoint verifies the same lease for every offset. Keep at most two reads in flight.
    for (let offset = 0; offset < size; offset += downloadConcurrency * chunk) {
      signal.throwIfAborted();
      const offsets = Array.from({length: downloadConcurrency}, (_, index) => offset + index * chunk)
        .filter((position) => position < size);
      const results = await Promise.allSettled(offsets.map(download));
      for (const result of results) {
        if (result.status === "rejected") throw result.reason;
      }
    }
    if (await checksum(buffer) !== sha256) throw new Error("Model weights failed integrity checks.");
    cached = active.weights = {checkpoint: job.checkpoint_sha256, buffer};
  }
  const downloadMs = performance.now() - transfer;
  const computed = await active.worker.run({operation: decoderTask, registration, job, checkpoint: cached.buffer});
  signal.throwIfAborted();
  const start = performance.now();
  const gradients = new Uint8Array(computed.gradients);
  const artifact = {version: 1, size_bytes: gradients.length, sha256: await checksum(gradients)};
  const contribution = {...bound, ...computed.result, artifact};
  const receipt = await call("tensor_begin", contribution);
  if (receipt.duplicate) return {...computed, ack: receipt};
  if (receipt.offset !== 0) throw new Error("Unexpected upload state.");
  for (let offset = 0; offset < gradients.length; offset += chunk) {
    const bytes = gradients.subarray(offset, offset + chunk);
    const frame = encodeFrame({nonce: active.nonce, payload: {...bound, offset, sha256: await checksum(bytes)}}, bytes);
    const result = await api("worker/tensor_put", {body: frame, mime, signal});
    if (result.offset !== offset + bytes.length) throw new Error("Gradient chunk was not staged.");
  }
  let ack;
  const timing = {transfer_ms: downloadMs + performance.now() - start, serialize_ms: computed.serializeMs};
  try {
    ack = await call("tensor_finish", {...contribution, timing});
  } catch (error) {
    if (error.status && error.status < 500 || signal.aborted) throw error;
    ack = await call("tensor_finish", {...contribution, timing});
  }
  return {...computed, ack, communicationMs: downloadMs + performance.now() - start};
}

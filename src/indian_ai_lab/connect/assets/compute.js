import {gpuComparison} from "./webgpu.js";
import {computeDecoder, layout, loadWeights, saveGradients} from "./decoder.js";

const task = "linear_fp64";
const names = ["weight", "bias"];
const plans = [[8192, 8192], [12288, 6144], [6144, 1025]];
const encoder = new TextEncoder();

export const hex = (bytes) => Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, "0")).join("");
export const checksum = async (bytes) => hex(await crypto.subtle.digest("SHA-256", bytes));
const boundedInt = (value, low, high) => Number.isSafeInteger(value) && value >= low && value <= high;
const finite = (value) => Number.isFinite(value) && Math.abs(value) <= 1e6;
const pair = (values) => Array.isArray(values) && values.length === 2 && values.every(finite);
const matches = (left, right) => left && typeof left === "object" &&
  Object.keys(left).length === Object.keys(right).length && Object.keys(right).every((key) => left[key] === right[key]);

function verifyAssignment(registration, job) {
  const {epoch, config, identity} = registration;
  if (config.task !== task || config.schema_version !== 1 || identity.model_id !== task ||
      !boundedInt(config.seed, 0, 2 ** 32 - 1) || !boundedInt(config.rounds, 1, 1000) ||
      !boundedInt(epoch, 1, Number.MAX_SAFE_INTEGER) || epoch !== job.epoch ||
      !boundedInt(job.round, 1, config.rounds) || job.version !== job.round - 1 ||
      !boundedInt(job.slot, 0, 1) || !boundedInt(job.attempt, 1, 8) ||
      config.cluster_id !== identity.cluster_id || config.run_id !== identity.run_id) {
    throw new Error("Incompatible workload or stale assignment.");
  }
  const turn = job.round - 1;
  const offset = turn % 3;
  const start = Math.floor(turn / 3) * 41985 + plans.slice(0, offset).flat().reduce((sum, count) => sum + count, 0);
  if (job.start !== start + (job.slot ? plans[offset][0] : 0) || job.count !== plans[offset][job.slot]) {
    throw new Error("Unexpected training batch.");
  }
}

async function verifiedParameters(registration, job, checkpoint) {
  verifyAssignment(registration, job);
  if (typeof checkpoint !== "string" || checkpoint.length > 32768) throw new Error("Invalid checkpoint size.");
  const bytes = encoder.encode(checkpoint);
  if (bytes.length !== job.checkpoint_bytes || await checksum(bytes) !== job.checkpoint_sha256) {
    throw new Error("Checkpoint digest mismatch.");
  }
  const pack = JSON.parse(checkpoint);
  if (pack.schema_version !== 1 || pack.round !== job.version || pack.model_version !== job.version ||
      pack.membership_version !== 1 || !boundedInt(pack.committed_epoch, 1, job.epoch) ||
      !matches(pack.identity, registration.identity) || JSON.stringify(pack.names) !== JSON.stringify(names) ||
      !pair(pack.state?.parameters) || pack.state.step !== job.version || pack.state.data_seed !== registration.config.seed) {
    throw new Error("Checkpoint does not match the assigned model.");
  }
  return new Float64Array(pack.state.parameters);
}

export function linearGradient(parameters, seed, start, count) {
  if (!(parameters instanceof Float64Array) || !pair(Array.from(parameters)) ||
      !boundedInt(seed, 0, 2 ** 32 - 1) || !boundedInt(start, 0, 20_000_000) || !boundedInt(count, 1, 16384)) {
    throw new Error("Invalid CPU inputs.");
  }
  const sums = new Float64Array(3);
  const compensation = new Float64Array(3);
  const add = (index, value) => {
    const old = sums[index];
    const next = old + value;
    compensation[index] += Math.abs(old) >= Math.abs(value) ? (old - next) + value : (value - next) + old;
    sums[index] = next;
  };
  for (let index = start; index < start + count; index++) {
    const x = ((index * 37 + seed) % 257 - 128) / 128;
    const target = 0.75 * x - 0.2 + ((index * 13 + seed) % 19 - 9) / 512;
    const error = parameters[0] * x + parameters[1] - target;
    add(0, error * x);
    add(1, error);
    add(2, error * error);
  }
  const result = Array.from(sums, (sum, index) => sum + compensation[index]);
  if (!result.every(Number.isFinite)) throw new Error("Non-finite computation result.");
  return {gradient_sum: result.slice(0, 2), loss_sum: result[2] * 0.5};
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = async ({data}) => {
    try {
      if (data.operation === "gpu") {
        self.postMessage({result: await gpuComparison(linearGradient)});
        return;
      }
      if (data.operation === "causal_decoder_fp32") {
        const {registration, job, checkpoint} = data;
        const shapes = layout(registration.decoder.model);
        const weights = loadWeights(checkpoint, shapes);
        const start = performance.now();
        const computed = computeDecoder(registration.decoder, job.inputs, job.targets, weights);
        const end = performance.now();
        if (computed.count !== job.count) throw new Error("Assigned valid target count differs.");
        const gradients = saveGradients(computed.gradients, shapes);
        self.postMessage({result: {count: computed.count, loss_sum: computed.loss,
          start_ns: Math.max(1, Math.round(start * 1e6)), end_ns: Math.max(1, Math.round(end * 1e6))},
          gradients, elapsed: end - start, serializeMs: performance.now() - end}, [gradients]);
        return;
      }
      if (data.operation !== task) throw new Error("Unregistered compute backend.");
      const {registration, job, checkpoint} = data;
      const parameters = await verifiedParameters(registration, job, checkpoint);
      const start = performance.now();
      const result = linearGradient(parameters, registration.config.seed, job.start, job.count);
      const end = performance.now();
      self.postMessage({result: {...result, names, count: job.count,
        start_ns: Math.max(1, Math.round(start * 1e6)), end_ns: Math.max(1, Math.round(end * 1e6))}, elapsed: end - start});
    } catch (error) {
      self.postMessage({error: error.message});
    }
  };
}

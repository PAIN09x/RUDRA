// Offline experiment for one debug decoder QKV projection, including its backward pass.
const rows = 32, features = 32, projections = 96;
const shader = `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  var sum = 0.0;
  if (i < 3072u) {
    let row = i / 96u;
    let projection = i % 96u;
    for (var k = 0u; k < 32u; k += 1u) {
      sum += x[row * 32u + k] * weights[projection * 32u + k];
    }
  } else if (i < 4096u) {
    let row = (i - 3072u) / 32u;
    let feature = i % 32u;
    for (var k = 0u; k < 96u; k += 1u) {
      sum += dy[row * 96u + k] * weights[k * 32u + feature];
    }
  } else if (i < 7168u) {
    let projection = (i - 4096u) / 32u;
    let feature = i % 32u;
    for (var k = 0u; k < 32u; k += 1u) {
      sum += dy[k * 96u + projection] * x[k * 32u + feature];
    }
  } else {
    return;
  }
  result[i] = sum;
}
`;

export function bounded(values, length) {
  if (!Array.isArray(values) && !(values instanceof Float32Array)) throw new Error("Expected a tensor fixture.");
  if (values.length !== length || !values.every((value) => Number.isFinite(Math.fround(value)))) {
    throw new Error("Unexpected decoder projection fixture.");
  }
  return Float32Array.from(values);
}

export async function projectionExperiment(fixture, signal = AbortSignal.timeout(8000)) {
  const inputs = [
    bounded(fixture.x, rows * features),
    bounded(fixture.weights, projections * features),
    bounded(fixture.dy, rows * projections),
  ];
  const expected = [bounded(fixture.y, rows * projections), bounded(fixture.dx, rows * features),
    bounded(fixture.dw, projections * features)];
  return runTensorExperiment({shader, entryPoint: "project", inputs, expected, signal});
}

const rmsShader = `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

fn inverseRms(row: u32) -> f32 {
  var squares = 0.0;
  for (var col = 0u; col < 32u; col += 1u) {
    let value = x[row * 32u + col];
    squares += value * value;
  }
  return inverseSqrt(squares / 32.0 + 1e-5);
}

@compute @workgroup_size(64)
fn rmsnorm(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < 1024u) {
    result[i] = weights[i % 32u] * x[i] * inverseRms(i / 32u);
  } else if (i < 2048u) {
    let j = i - 1024u;
    let row = j / 32u;
    let inverse = inverseRms(row);
    var dot = 0.0;
    for (var col = 0u; col < 32u; col += 1u) {
      let k = row * 32u + col;
      dot += dy[k] * weights[col] * x[k];
    }
    result[i] = (dy[j] * weights[j % 32u] - x[j] * (dot / 32.0) * inverse * inverse) * inverse;
  } else if (i < 2080u) {
    let col = i - 2048u;
    var sum = 0.0;
    for (var row = 0u; row < 32u; row += 1u) {
      let j = row * 32u + col;
      sum += dy[j] * x[j] * inverseRms(row);
    }
    result[i] = sum;
  }
}
`;

export async function rmsNormExperiment(fixture, signal = AbortSignal.timeout(8000)) {
  const count = rows * features;
  const inputs = [bounded(fixture.x, count), bounded(fixture.weights, features), bounded(fixture.dy, count)];
  const expected = [bounded(fixture.y, count), bounded(fixture.dx, count), bounded(fixture.dw, features)];
  return runTensorExperiment({shader: rmsShader, entryPoint: "rmsnorm", inputs, expected, signal});
}

export async function runTensorExperiment({shader, entryPoint, inputs, expected, signal, workgroups, labels}) {
  signal.throwIfAborted();
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error(`No WebGPU adapter available for ${entryPoint}.`);
  const timestamp = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({requiredFeatures: timestamp ? ["timestamp-query"] : []});
  const buffers = [];
  let queries;
  const start = performance.now();
  const resource = (size, usage) => {
    const buffer = device.createBuffer({size, usage});
    buffers.push(buffer);
    return buffer;
  };
  const run = async () => {
    signal.throwIfAborted();
    const storage = inputs.map((input) => resource(input.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
    const size = expected.reduce((bytes, input) => bytes + input.byteLength, 0);
    const output = resource(size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const staging = resource(size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const pipeline = await device.createComputePipelineAsync({layout: "auto", compute: {
      module: device.createShaderModule({code: shader}), entryPoint,
    }});
    const bindings = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
      entries: [...storage, output].map((buffer, binding) => ({binding, resource: {buffer}}))});
    const descriptor = {};
    let timestamps, readTimestamps;
    if (timestamp) {
      queries = device.createQuerySet({type: "timestamp", count: 2});
      timestamps = resource(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
      readTimestamps = resource(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      descriptor.timestampWrites = {querySet: queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1};
    }
    signal.throwIfAborted();
    const upload = performance.now();
    inputs.forEach((input, index) => device.queue.writeBuffer(storage[index], 0, input));
    await device.queue.onSubmittedWorkDone();
    const uploadMs = performance.now() - upload;
    const execution = device.createCommandEncoder();
    const pass = execution.beginComputePass(descriptor);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(workgroups ?? Math.ceil(size / 4 / 64));
    pass.end();
    const dispatched = performance.now();
    device.queue.submit([execution.finish()]);
    await device.queue.onSubmittedWorkDone();
    const dispatchMs = performance.now() - dispatched;
    signal.throwIfAborted();
    const readback = performance.now();
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(output, 0, staging, 0, size);
    if (queries) {
      copy.resolveQuerySet(queries, 0, 2, timestamps, 0);
      copy.copyBufferToBuffer(timestamps, 0, readTimestamps, 0, 16);
    }
    device.queue.submit([copy.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(staging.getMappedRange());
    let offset = 0;
    const errors = expected.map((part) => {
      let absolute = 0, scaleRatio = 0;
      for (const reference of part) {
        const difference = Math.abs(actual[offset++] - reference);
        absolute = Math.max(absolute, difference);
        scaleRatio = Math.max(scaleRatio, difference / (2e-6 + 2e-5 * Math.abs(reference)));
      }
      return {absolute, scaleRatio};
    });
    staging.unmap();
    let gpuMs = null;
    if (readTimestamps) {
      await readTimestamps.mapAsync(GPUMapMode.READ);
      const [first, last] = new BigUint64Array(readTimestamps.getMappedRange());
      if (last > first) gpuMs = Number(last - first) / 1e6;
      readTimestamps.unmap();
    }
    const names = labels ?? ["forward", "inputGradient", "weightGradient"];
    const comparisons = Object.fromEntries(names.map((name, index) => [name, errors[index]]));
    return {backend: adapter.info?.description || adapter.info?.vendor, fallback: adapter.info?.isFallbackAdapter,
      ...comparisons, uploadMs, gpuMs, dispatchMs,
      readbackMs: performance.now() - readback, totalMs: performance.now() - start,
      allocatedBytes: buffers.reduce((sum, buffer) => sum + buffer.size, 0),
      pass: errors.every(({scaleRatio}) => scaleRatio <= 1)};
  };
  let cancel;
  try {
    const cancelled = new Promise((_, reject) => {
      cancel = () => reject(signal.reason);
      signal.addEventListener("abort", cancel, {once: true});
    });
    const lost = device.lost.then(({reason}) => { throw new Error(`WebGPU ${entryPoint} device lost (${reason}).`); });
    return await Promise.race([run(), lost, cancelled]);
  } finally {
    signal.removeEventListener("abort", cancel);
    for (const buffer of buffers) buffer.destroy();
    queries?.destroy();
    device.destroy();
  }
}

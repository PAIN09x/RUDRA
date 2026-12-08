// The shader is packaged with Connect. Network messages cannot supply programs.
const shader = `struct Input {
  weight: f32,
  bias: f32,
  start: u32,
  count: u32,
  seed: u32,
}
@group(0) @binding(0) var<storage, read> input: Input;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
@compute @workgroup_size(64)
fn gradient(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= input.count) { return; }
  let index = input.start + id.x;
  let x = (f32((index * 37u + input.seed) % 257u) - 128.0) / 128.0;
  let y = 0.75 * x - 0.2 + (f32((index * 13u + input.seed) % 19u) - 9.0) / 512.0;
  let error = input.weight * x + input.bias - y;
  output[id.x] = vec4f(error * x, error, 0.5 * error * error, 0.0);
}`;

export async function describeGPU() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) return null;
  const {vendor, architecture, device, isFallbackAdapter} = adapter.info ?? {};
  return {vendor, architecture, device, fallback: isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
    features: [...adapter.features].sort(),
    limits: {maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize}};
}

export async function gpuComparison(cpuGradient) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter is available. Browser CPU remains available.");
  const timestamp = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({requiredFeatures: timestamp ? ["timestamp-query"] : []});
  const buffers = [];
  let queries;
  const resource = (size, usage) => {
    const buffer = device.createBuffer({size, usage});
    buffers.push(buffer);
    return buffer;
  };
  const work = async () => {
    const count = 8192, start = 8192, seed = 101;
    const parameters = new Float64Array([0.1, -0.08]);
    const input = resource(20, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const size = count * 16;
    const output = resource(size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const staging = resource(size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const bytes = new DataView(new ArrayBuffer(20));
    bytes.setFloat32(0, parameters[0], true);
    bytes.setFloat32(4, parameters[1], true);
    bytes.setUint32(8, start, true);
    bytes.setUint32(12, count, true);
    bytes.setUint32(16, seed, true);
    const pipeline = await device.createComputePipelineAsync({layout: "auto",
      compute: {module: device.createShaderModule({code: shader}), entryPoint: "gradient"}});
    const bindings = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
      entries: [{binding: 0, resource: {buffer: input}}, {binding: 1, resource: {buffer: output}}]});
    const cpuStarted = performance.now();
    const reference = cpuGradient(parameters, seed, start, count);
    const cpuMs = performance.now() - cpuStarted;
    let queryRead;
    let queryResolve;
    const descriptor = {};
    if (timestamp) {
      queries = device.createQuerySet({type: "timestamp", count: 2});
      queryResolve = resource(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
      queryRead = resource(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      descriptor.timestampWrites = {querySet: queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1};
    }
    const uploadStarted = performance.now();
    device.queue.writeBuffer(input, 0, bytes);
    await device.queue.onSubmittedWorkDone();
    const uploadMs = performance.now() - uploadStarted;
    const command = device.createCommandEncoder();
    const pass = command.beginComputePass(descriptor);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    const submitted = performance.now();
    device.queue.submit([command.finish()]);
    await device.queue.onSubmittedWorkDone();
    const dispatchMs = performance.now() - submitted;
    const downloadStarted = performance.now();
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(output, 0, staging, 0, size);
    if (timestamp) {
      copy.resolveQuerySet(queries, 0, 2, queryResolve, 0);
      copy.copyBufferToBuffer(queryResolve, 0, queryRead, 0, 16);
    }
    device.queue.submit([copy.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const downloadMs = performance.now() - downloadStarted;
    const values = new Float32Array(staging.getMappedRange());
    const result = [0, 0, 0];
    for (let i = 0; i < values.length; i += 4) {
      for (let lane = 0; lane < 3; lane++) result[lane] += values[i + lane];
    }
    staging.unmap();
    let gpuMs = null;
    if (timestamp) {
      await queryRead.mapAsync(GPUMapMode.READ);
      const [first, last] = new BigUint64Array(queryRead.getMappedRange());
      if (last > first) gpuMs = Number(last - first) / 1e6;
      queryRead.unmap();
    }
    const expected = [...reference.gradient_sum, reference.loss_sum];
    const errors = result.map((value, i) => Math.abs(value - expected[i]));
    const tolerances = expected.map((value) => 2e-6 * Math.max(1, Math.abs(value)));
    return {backend: "WebGPU FP32", samples: count, result, expected, errors, tolerances, cpuMs, gpuMs,
      dispatchMs, uploadMs, downloadMs, bufferBytes: buffers.reduce((sum, buffer) => sum + buffer.size, 0),
      fallbackAdapter: adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
      pass: errors.every((error, i) => error <= tolerances[i])};
  };
  let timer;
  try {
    const lost = device.lost.then(({reason}) => { throw new Error("WebGPU device lost (" + reason + "). CPU remains available."); });
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error("WebGPU check timed out. CPU remains available.")), 8000);
    });
    return await Promise.race([work(), lost, timeout]);
  } finally {
    clearTimeout(timer);
    for (const buffer of buffers) buffer.destroy();
    queries?.destroy();
    device.destroy();
  }
}

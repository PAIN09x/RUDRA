import {bounded, runTensorExperiment} from "./decoder-projection-gpu.js";

// Debug decoder, one 32-position window, two 16-wide heads. Each invocation owns one head.
const shader = `
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> position: array<f32>;
@group(0) @binding(2) var<storage, read> dy: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

const tokens = 32u;
const width = 16u;
const headSize = tokens * width;
const tensorSize = 2u * headSize;
const attentionScale = 0.25;

fn permitted(query: u32, key: u32) -> bool {
  let validKey = position[512u + key] == 1.0;
  let queryFallback = query == key && position[512u + query] == 0.0;
  return (key <= query && validKey) || queryFallback;
}

@compute @workgroup_size(1)
fn attention(@builtin(global_invocation_id) id: vec3u) {
  let base = id.x * headSize;
  var q: array<f32, 512>;
  var k: array<f32, 512>;
  var p: array<f32, 32>;
  var ds: array<f32, 32>;
  var dq: array<f32, 512>;
  var dk: array<f32, 512>;
  for (var j = 0u; j < headSize; j += 2u) {
    let c = position[j / 2u];
    let s = position[256u + j / 2u];
    let qi = base + j;
    let ki = tensorSize + qi;
    q[j] = qkv[qi] * c - qkv[qi + 1u] * s;
    q[j + 1u] = qkv[qi] * s + qkv[qi + 1u] * c;
    k[j] = qkv[ki] * c - qkv[ki + 1u] * s;
    k[j + 1u] = qkv[ki] * s + qkv[ki + 1u] * c;
  }
  for (var row = 0u; row < tokens; row += 1u) {
    var maximum = -3.402823e38;
    for (var col = 0u; col <= row; col += 1u) {
      if (permitted(row, col)) {
        var score = 0.0;
        for (var d = 0u; d < width; d += 1u) {
          score += q[row * width + d] * k[col * width + d] * attentionScale;
        }
        p[col] = score;
        maximum = max(maximum, score);
      }
    }
    var sum = 0.0;
    for (var col = 0u; col <= row; col += 1u) {
      if (permitted(row, col)) {
        let value = exp(p[col] - maximum);
        p[col] = value;
        sum += value;
      }
    }
    var weighted = 0.0;
    for (var col = 0u; col <= row; col += 1u) {
      if (permitted(row, col)) {
        let probability = p[col] / sum;
        p[col] = probability;
        var dp = 0.0;
        for (var d = 0u; d < width; d += 1u) {
          let vi = base + col * width + d;
          let yi = base + row * width + d;
          let v = qkv[2u * tensorSize + vi];
          output[yi] += probability * v;
          output[3u * tensorSize + vi] += probability * dy[yi];
          dp += dy[yi] * v;
        }
        ds[col] = dp;
        weighted += probability * dp;
      }
    }
    for (var col = 0u; col <= row; col += 1u) {
      if (permitted(row, col)) {
        let scaled = p[col] * (ds[col] - weighted) * attentionScale;
        for (var d = 0u; d < width; d += 1u) {
          dq[row * width + d] += scaled * k[col * width + d];
          dk[col * width + d] += scaled * q[row * width + d];
        }
      }
    }
  }
  for (var j = 0u; j < headSize; j += 2u) {
    let c = position[j / 2u];
    let s = position[256u + j / 2u];
    let qOffset = tensorSize + base + j;
    let kOffset = 2u * tensorSize + base + j;
    output[qOffset] = dq[j] * c + dq[j + 1u] * s;
    output[qOffset + 1u] = -dq[j] * s + dq[j + 1u] * c;
    output[kOffset] = dk[j] * c + dk[j + 1u] * s;
    output[kOffset + 1u] = -dk[j] * s + dk[j + 1u] * c;
  }
}
`;

export async function attentionExperiment(fixture, signal = AbortSignal.timeout(8000)) {
  const count = 2 * 32 * 16;
  const inputs = [bounded(fixture.qkv, 3 * count), bounded(fixture.position, 544), bounded(fixture.dy, count)];
  if (!inputs[1].subarray(512).every((value) => value === 0 || value === 1)) {
    throw new Error("Expected a boolean key mask.");
  }
  const expected = [fixture.y, fixture.dq, fixture.dk, fixture.dv].map((values) => bounded(values, count));
  return runTensorExperiment({shader, entryPoint: "attention", inputs, expected, signal, workgroups: 2,
    labels: ["forward", "queryGradient", "keyGradient", "valueGradient"]});
}

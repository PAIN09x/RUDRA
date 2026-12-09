// Version 1 of the bounded debug decoder. Reductions use JS double precision;
// weights and emitted named gradient sums use float32 SafeTensors.

export function layout(model) {
  const d = model.model_dim, f = model.ff_dim;
  const shapes = {"embedding.weight": [model.vocab_size, d], "norm.weight": [d]};
  for (let layer = 0; layer < model.layers; layer++) {
    const p = `blocks.${layer}.`;
    Object.assign(shapes, {
      [p + "attention_norm.weight"]: [d], [p + "qkv.weight"]: [3 * d, d],
      [p + "attention_out.weight"]: [d, d], [p + "ff_norm.weight"]: [d],
      [p + "gate_up.weight"]: [2 * f, d], [p + "down.weight"]: [d, f],
    });
  }
  return shapes;
}

const product = (shape) => shape.reduce((a, b) => a * b, 1);

export function loadWeights(buffer, shapes) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8 || buffer.byteLength > 131072) throw new Error("Invalid weight artifact size.");
  const size = Number(view.getBigUint64(0, true));
  if (size < 2 || size > 4096 || size + 8 > buffer.byteLength) throw new Error("Invalid tensor header.");
  const header = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(new Uint8Array(buffer, 8, size)));
  const weights = Object.create(null);
  let offset = 0;
  for (const [name, info] of Object.entries(header)) {
    const shape = shapes[name];
    if (!shape || info.dtype !== "F32" || JSON.stringify(info.shape) !== JSON.stringify(shape) ||
        info.data_offsets?.length !== 2 || info.data_offsets[0] !== offset ||
        info.data_offsets[1] !== offset + product(shape) * 4) throw new Error("Invalid tensor layout.");
    const values = new Float64Array(product(shape));
    for (let i = 0; i < values.length; i++, offset += 4) {
      if (offset + size + 12 > buffer.byteLength) throw new Error("Truncated tensor.");
      values[i] = view.getFloat32(offset + size + 8, true);
      if (!Number.isFinite(values[i])) throw new Error("Nonfinite tensor.");
    }
    weights[name] = values;
  }
  if (Object.keys(weights).length !== Object.keys(shapes).length || offset + size + 8 !== buffer.byteLength) {
    throw new Error("Missing or unexpected tensor bytes.");
  }
  return weights;
}

export function saveGradients(gradients, shapes) {
  const header = Object.create(null);
  let offset = 0;
  for (const name of Object.keys(shapes).sort()) {
    const end = offset + 4 * product(shapes[name]);
    header[name] = {dtype: "F32", shape: shapes[name], data_offsets: [offset, end]};
    offset = end;
  }
  const json = JSON.stringify(header);
  const text = new TextEncoder().encode(json.padEnd(Math.ceil(json.length / 8) * 8, " "));
  const buffer = new ArrayBuffer(8 + text.length + offset);
  const view = new DataView(buffer);
  view.setBigUint64(0, BigInt(text.length), true);
  new Uint8Array(buffer, 8, text.length).set(text);
  for (const [name, record] of Object.entries(header)) {
    let at = 8 + text.length + record.data_offsets[0];
    for (const value of gradients[name]) {
      if (!Number.isFinite(Math.fround(value))) throw new Error("Nonfinite gradient.");
      view.setFloat32(at, value, true);
      at += 4;
    }
  }
  return buffer;
}

const variable = (values) => ({values, grad: new Float64Array(values.length)});
const zeros = (n) => variable(new Float64Array(n));

function add(a, b, tape) {
  const out = zeros(a.values.length);
  for (let i = 0; i < out.values.length; i++) out.values[i] = a.values[i] + b.values[i];
  tape.push(() => {
    for (let i = 0; i < out.grad.length; i++) {
      a.grad[i] += out.grad[i];
      b.grad[i] += out.grad[i];
    }
  });
  return out;
}

function linear(x, w, rows, input, output, tape) {
  const out = zeros(rows * output);
  for (let row = 0; row < rows; row++) {
    for (let j = 0; j < output; j++) {
      let sum = 0;
      for (let k = 0; k < input; k++) sum += x.values[row * input + k] * w.values[j * input + k];
      out.values[row * output + j] = sum;
    }
  }
  tape.push(() => {
    for (let row = 0; row < rows; row++) {
      for (let j = 0; j < output; j++) {
        const delta = out.grad[row * output + j];
        for (let k = 0; k < input; k++) {
          x.grad[row * input + k] += delta * w.values[j * input + k];
          w.grad[j * input + k] += delta * x.values[row * input + k];
        }
      }
    }
  });
  return out;
}

function rmsNorm(x, w, rows, width, epsilon, tape) {
  const out = zeros(x.values.length);
  const inverse = new Float64Array(rows);
  for (let row = 0; row < rows; row++) {
    const start = row * width;
    let square = 0;
    for (let k = 0; k < width; k++) square += x.values[start + k] ** 2;
    inverse[row] = 1 / Math.sqrt(square / width + epsilon);
    for (let k = 0; k < width; k++) out.values[start + k] = x.values[start + k] * inverse[row] * w.values[k];
  }
  tape.push(() => {
    for (let row = 0; row < rows; row++) {
      const start = row * width, scale = inverse[row];
      let dot = 0;
      for (let k = 0; k < width; k++) dot += out.grad[start + k] * w.values[k] * x.values[start + k];
      for (let k = 0; k < width; k++) {
        const i = start + k;
        w.grad[k] += out.grad[i] * x.values[i] * scale;
        x.grad[i] += out.grad[i] * w.values[k] * scale - x.values[i] * dot * scale ** 3 / width;
      }
    }
  });
  return out;
}

function swiglu(x, rows, width, tape) {
  const out = zeros(rows * width);
  const sigmoid = new Float64Array(out.values.length);
  for (let i = 0; i < out.values.length; i++) {
    const gate = i + Math.floor(i / width) * width;
    sigmoid[i] = 1 / (1 + Math.exp(-x.values[gate]));
    out.values[i] = x.values[gate] * sigmoid[i] * x.values[gate + width];
  }
  tape.push(() => {
    for (let i = 0; i < out.values.length; i++) {
      const gate = i + Math.floor(i / width) * width;
      const s = sigmoid[i], g = x.values[gate];
      x.grad[gate] += out.grad[i] * x.values[gate + width] * s * (1 + g * (1 - s));
      x.grad[gate + width] += out.grad[i] * g * s;
    }
  });
  return out;
}

function attention(qkv, tokens, pad, model, tape) {
  const rows = tokens.length, width = model.model_dim, heads = model.heads, head = width / heads;
  const out = zeros(rows * width), rotated = zeros(qkv.values.length);
  const cos = new Float64Array(rows * head / 2), sin = new Float64Array(cos.length);
  for (let row = 0; row < rows; row++) {
    for (let k = 0; k < head; k += 2) {
      const at = (row * head + k) / 2;
      const angle = Math.fround(row * Math.fround(model.rope_base ** (-k / head)));
      cos[at] = Math.fround(Math.cos(angle));
      sin[at] = Math.fround(Math.sin(angle));
    }
  }
  const rotate = (source, dest, direction) => {
    for (let row = 0; row < rows; row++) {
      for (let k = 0; k < 2 * width; k += 2) {
        const i = row * 3 * width + k, at = (row * head + k % head) / 2;
        dest[i] = source[i] * cos[at] - direction * source[i + 1] * sin[at];
        dest[i + 1] = source[i] * sin[at] * direction + source[i + 1] * cos[at];
      }
      for (let k = 2 * width; k < 3 * width; k++) dest[row * 3 * width + k] = source[row * 3 * width + k];
    }
  };
  rotate(qkv.values, rotated.values, 1);
  const weights = new Float64Array(rows * rows * heads), scale = 1 / Math.sqrt(head);
  const p = rotated.values;
  const usable = (row, col) => (col <= row && tokens[col] !== pad) || (row === col && tokens[row] === pad);
  for (let h = 0; h < heads; h++) {
    for (let row = 0; row < rows; row++) {
      const q = row * 3 * width + h * head, base = (h * rows + row) * rows;
      let max = -Infinity;
      for (let col = 0; col <= row; col++) {
        const key = col * 3 * width + width + h * head;
        let score = 0;
        for (let k = 0; k < head; k++) score += p[q + k] * p[key + k];
        weights[base + col] = usable(row, col) ? score * scale : -Infinity;
        max = Math.max(max, weights[base + col]);
      }
      let sum = 0;
      for (let col = 0; col <= row; col++) {
        weights[base + col] = Math.exp(weights[base + col] - max);
        sum += weights[base + col];
      }
      for (let col = 0; col <= row; col++) {
        const value = col * 3 * width + 2 * width + h * head;
        weights[base + col] /= sum;
        for (let k = 0; k < head; k++) out.values[row * width + h * head + k] += weights[base + col] * p[value + k];
      }
    }
  }
  tape.push(() => {
    const delta = new Float64Array(rows), grad = rotated.grad;
    for (let h = 0; h < heads; h++) {
      for (let row = 0; row < rows; row++) {
        const q = row * 3 * width + h * head, base = (h * rows + row) * rows, dest = row * width + h * head;
        let average = 0;
        for (let col = 0; col <= row; col++) {
          const value = col * 3 * width + 2 * width + h * head;
          delta[col] = 0;
          for (let k = 0; k < head; k++) {
            delta[col] += out.grad[dest + k] * p[value + k];
            grad[value + k] += weights[base + col] * out.grad[dest + k];
          }
          average += weights[base + col] * delta[col];
        }
        for (let col = 0; col <= row; col++) {
          const key = col * 3 * width + width + h * head;
          const ds = scale * weights[base + col] * (delta[col] - average);
          for (let k = 0; k < head; k++) {
            grad[q + k] += ds * p[key + k];
            grad[key + k] += ds * p[q + k];
          }
        }
      }
    }
    rotate(grad, qkv.grad, -1);
  });
  return out;
}

export function computeDecoder(descriptor, inputs, targets, weights, observe = () => {}) {
  const {model, context, pad_id: pad, ignore} = descriptor;
  const {model_dim: width, ff_dim: ff, vocab_size: vocab} = model;
  if (descriptor.wire !== "connect_decoder_v1" || model.schema_version !== 1 || model.model_type !== "scratch_decoder" ||
      model.layers !== 1 || width !== 32 || model.heads !== 2 || ff !== 64 || vocab !== 384 || context !== 32 ||
      model.dropout !== 0 || !model.tie_weights || inputs.length < 1 || inputs.length > 2 ||
      inputs.length !== targets.length) throw new Error("Unsupported browser Transformer configuration.");
  const parameters = Object.fromEntries(Object.entries(weights).map(([name, values]) => [name, variable(values)]));
  const embedding = parameters["embedding.weight"];
  let loss = 0, count = 0;
  for (let row = 0; row < inputs.length; row++) {
    const tokens = inputs[row], labels = targets[row];
    if (tokens.length !== context || labels.length !== context ||
        tokens.some((id) => !Number.isInteger(id) || id < 0 || id >= vocab) ||
        labels.some((id) => id !== ignore && (!Number.isInteger(id) || id < 0 || id >= vocab))) {
      throw new Error("Invalid assigned token batch.");
    }
    const tape = [];
    let x = zeros(context * width);
    const activation = x;
    for (let i = 0; i < context; i++) x.values.set(embedding.values.subarray(tokens[i] * width, (tokens[i] + 1) * width), i * width);
    tape.push(() => {
      for (let i = 0; i < context; i++) {
        for (let k = 0; k < width; k++) embedding.grad[tokens[i] * width + k] += activation.grad[i * width + k];
      }
    });
    const w = (name) => parameters["blocks.0." + name + ".weight"];
    const normalized = rmsNorm(x, w("attention_norm"), context, width, model.norm_eps, tape);
    const projected = linear(normalized, w("qkv"), context, width, 3 * width, tape);
    const attended = attention(projected, tokens, pad, model, tape);
    x = add(x, linear(attended, w("attention_out"), context, width, width, tape), tape);
    const norm = rmsNorm(x, w("ff_norm"), context, width, model.norm_eps, tape);
    const gateUp = linear(norm, w("gate_up"), context, width, 2 * ff, tape);
    const activated = swiglu(gateUp, context, ff, tape);
    x = add(x, linear(activated, w("down"), context, ff, width, tape), tape);
    observe("block", x.values);
    const last = rmsNorm(x, parameters["norm.weight"], context, width, model.norm_eps, tape);
    const logits = linear(last, embedding, context, width, vocab, tape);
    observe("logits", logits.values);
    for (let i = 0; i < context; i++) {
      if (labels[i] === ignore) continue;
      const start = i * vocab;
      let max = -Infinity, total = 0;
      for (let j = 0; j < vocab; j++) max = Math.max(max, logits.values[start + j]);
      for (let j = 0; j < vocab; j++) total += Math.exp(logits.values[start + j] - max);
      loss += max + Math.log(total) - logits.values[start + labels[i]];
      count++;
      for (let j = 0; j < vocab; j++) logits.grad[start + j] = Math.exp(logits.values[start + j] - max) / total;
      logits.grad[start + labels[i]]--;
    }
    while (tape.length) tape.pop()();
  }
  if (!Number.isFinite(loss) || !count) throw new Error("Invalid causal loss.");
  return {loss, count, gradients: Object.fromEntries(Object.entries(parameters).map(([name, p]) => [name, p.grad]))};
}

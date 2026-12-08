"use strict";

const $ = (id) => document.getElementById(id);
const node = (tag, text = "", css = "") => {
  const element = document.createElement(tag);
  element.textContent = text;
  if (css) element.className = css;
  return element;
};
const action = (title, handler, css = "") => {
  const button = node("button", title, css);
  button.type = "button";
  button.addEventListener("click", handler);
  return button;
};

let csrf = "";
let active = null;
let catalog = [];
let streaming = false;
let tab = "Overview";
let refresh;
let searchTimer;
let currentMessages = [];
let contextTimer;
let contextRequest = 0;
const liveResources = [];
let modelDisplay = "ARJUN";
const intro = $("intro").cloneNode(true);
const compact = matchMedia("(max-width:700px)");

async function api(path, body, raw = false) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json", "X-CSRF-Token": csrf},
    body: JSON.stringify(body)
  };
  const response = await fetch(path, options);
  if (!response.ok) {
    const reason = await response.json().catch(() => ({}));
    throw new Error(reason.error || "The local service did not complete the request.");
  }
  return raw ? response : response.json();
}

function status(id, text, failed = false) {
  const target = $(id);
  target.textContent = text;
  target.dataset.error = String(failed);
}

function toggleHistory(show) {
  $("history-panel").hidden = !show;
  $("history-toggle").setAttribute("aria-expanded", String(show));
  $("chat-view").classList.toggle("collapsed", !show);
}

function theme(value) {
  document.documentElement.dataset.theme = value;
  localStorage.setItem("arjun-theme", value);
  $("theme").textContent = value === "dark" ? "Light mode" : "Dark mode";
}

function chooseModels(select, keep) {
  select.replaceChildren();
  for (const item of catalog) {
    const option = node("option", item.id + " · " + item.checkpoint + (item.available ? "" : " · unavailable"));
    option.value = item.id;
    option.disabled = !item.available;
    select.append(option);
  }
  if (catalog.some((item) => item.id === keep && item.available)) select.value = keep;
}

async function models() {
  const chosen = $("models").value;
  catalog = await api("/api/models");
  modelDisplay = catalog[0]?.display_name || "ARJUN";
  $("nav-chat").textContent = modelDisplay + " Chat";
  intro.querySelector("h1").textContent = modelDisplay;
  $("intro")?.querySelector("h1")?.replaceChildren(modelDisplay);
  chooseModels($("models"), chosen);
}

function fields(target, entries) {
  target.replaceChildren();
  for (const [title, value] of Object.entries(entries)) {
    target.append(node("dt", title), node("dd", value === undefined || value === null ? "Unavailable" : String(value)));
  }
}

function displayModel() {
  const item = catalog.find((candidate) => candidate.id === $("models").value);
  if (!item) return;
  fields($("model-info"), {
    Model: item.display_name, Architecture: item.architecture, Parameters: item.parameters,
    "Verified step": item.verified_step, Generation: item.checkpoint, "Context limit": item.context,
    Tokenizer: item.tokenizer, Device: item.device, Status: item.status
  });
  $("model-dialog").showModal();
}

async function loadHistory() {
  const chats = await api("/api/chats?q=" + encodeURIComponent($("search").value));
  $("history").replaceChildren();
  for (const chat of chats) {
    const line = node("div", "", "history-item");
    const open = action(chat.title, () => guarded(() => openChat(chat.id)));
    if (chat.id === active) open.setAttribute("aria-current", "true");
    const menu = action("Manage", () => manage(chat));
    menu.setAttribute("aria-label", "Manage conversation " + chat.title);
    line.append(open, menu);
    $("history").append(line);
  }
  if (!chats.length) $("history").append(node("p", $("search").value ? "No matching conversations." : "No saved conversations."));
}

function manage(chat) {
  const dialog = node("dialog");
  const name = node("input");
  name.value = chat.title;
  name.maxLength = 100;
  const label = node("label", "Conversation name");
  label.append(name);
  dialog.append(node("h2", "Manage conversation"), label,
    action("Save name", () => guarded(async () => {
      await api("/api/chat/rename", {id: chat.id, title: name.value});
      dialog.close();
      await loadHistory();
    })),
    action("Delete conversation", () => guarded(async () => {
      if (!window.confirm("Delete this conversation and its messages?")) return;
      await api("/api/chat/delete", {id: chat.id});
      if (active === chat.id) clearChat();
      dialog.close();
      await loadHistory();
    })),
    action("Cancel", () => dialog.close()));
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
}

function message(role, content, copy = false) {
  const card = node("div", "", "message " + role);
  const text = node("p", content);
  card.append(node("span", role === "user" ? "Your prompt" : modelDisplay, "tag"), text);
  if (copy && role === "model") {
    card.append(action("Copy response", async () => {
      try {
        await navigator.clipboard.writeText(content);
        status("chat-status", "Response copied.");
      } catch {
        status("chat-status", "Clipboard access unavailable.", true);
      }
    }));
  }
  $("messages").append(card);
  $("messages").scrollTop = $("messages").scrollHeight;
  return text;
}

function clearChat() {
  active = null;
  currentMessages = [];
  $("messages").replaceChildren(intro.cloneNode(true));
  $("regenerate").hidden = true;
}

async function showChat(id) {
  const chat = await api("/api/chat/" + id);
  if (active !== id) return;
  $("messages").replaceChildren();
  currentMessages = chat.messages;
  if (currentMessages.length) {
    for (const item of currentMessages) message(item.role, item.text, true);
  } else {
    $("messages").append(intro.cloneNode(true));
  }
  $("regenerate").hidden = !currentMessages.some((item) => item.role === "user");
}

async function openChat(id) {
  if (streaming) throw new Error("Wait for generation to finish or stop it.");
  active = id;
  await showChat(id);
  await loadHistory();
  scheduleContext();
  if (compact.matches) toggleHistory(false);
}

async function newChat() {
  if (streaming) throw new Error("Wait for generation to finish or stop it.");
  clearChat();
  $("prompt").value = "";
  await loadHistory();
  if (compact.matches) toggleHistory(false);
  scheduleContext();
  $("prompt").focus();
}

function generationSettings() {
  const inputs = ["tokens", "temperature", "top-k", "seed"].map($);
  if (inputs.some((input) => !input.checkValidity())) throw new Error("Review the generation settings.");
  const [max_new_tokens, temperature, top_k, seed] = inputs.map((input) => input.valueAsNumber);
  return {max_new_tokens, temperature, top_k, seed};
}

function showContext(info) {
  $("context-status").textContent = `${info.limit} context · ${info.prompt_tokens} prompt · ` +
    `${info.history_tokens} history · ${info.truncated_turns} earlier turns omitted · ${info.output_budget} output available`;
}

function scheduleContext() {
  clearTimeout(contextTimer);
  const request = ++contextRequest;
  const model = $("models").value;
  if (!model || !csrf) return;
  contextTimer = setTimeout(async () => {
    try {
      const context = await api("/api/context", {id: active, model, prompt: $("prompt").value,
        max_new_tokens: generationSettings().max_new_tokens, mode: $("context-mode").value});
      if (request === contextRequest && !streaming) showContext(context);
    } catch (error) {
      if (request === contextRequest) $("context-status").textContent = error.message;
    }
  }, 360);
}

async function runGeneration(regenerate = false) {
  if (streaming) return;
  const input = $("prompt");
  const prompt = regenerate ? currentMessages.findLast((item) => item.role === "user")?.text : input.value;
  if (!prompt?.trim()) return;
  const model = $("models").value;
  if (!model) throw new Error("No approved checkpoint is available.");
  const settings = generationSettings();
  streaming = true;
  $("send").disabled = true;
  $("regenerate").disabled = true;
  $("stop").hidden = false;
  $("stop").disabled = true;
  status("chat-status", "Loading the checkpoint and generating…");
  let completed = false;
  try {
    if (!active) active = (await api("/api/chat", {})).id;
    if ($("messages").firstElementChild?.id === "intro") $("messages").replaceChildren();
    if (!regenerate) message("user", prompt);
    const completion = message("model", "");
    const response = await api("/api/generate", {id: active, model, prompt, regenerate,
      mode: $("context-mode").value, ...settings}, true);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      let boundary;
      while ((boundary = buffer.indexOf("\n")) >= 0) {
        const item = JSON.parse(buffer.slice(0, boundary));
        buffer = buffer.slice(boundary + 1);
        if (item.type === "started") {
          $("stop").disabled = false;
          showContext(item.context);
          status("chat-status", "Generating…");
        }
        if (item.type === "token") completion.textContent += item.text;
        if (item.type === "error") throw new Error(item.error);
        if (item.type === "complete") {
          completion.textContent = item.completion;
          completed = true;
          status("chat-status", (item.stopped ? "Stopped" : "Generated") + " · " + item.tokens + " tokens");
        }
        $("messages").scrollTop = $("messages").scrollHeight;
      }
    }
    if (!completed) throw new Error("The local generation stream ended before completion.");
    if (!regenerate) input.value = "";
  } finally {
    streaming = false;
    $("send").disabled = false;
    $("regenerate").disabled = false;
    $("stop").hidden = true;
    if (active) await showChat(active);
    await loadHistory();
    await models();
  }
}

function card(title, body, extra) {
  const panel = node("article", "", "card");
  panel.append(node("h2", title), node("p", body, "value"));
  if (extra) panel.append(node("p", extra));
  return panel;
}

function cardGrid(content, ...cards) {
  const grid = node("div", "", "cards");
  grid.append(...cards);
  content.append(grid);
}

function ask(field, input) {
  const label = node("label", field);
  label.append(input);
  return label;
}

function chart(title, values, unit, axis = []) {
  const panel = node("article", "", "card chart");
  panel.append(node("h2", title));
  const points = values.map((value, index) => ({value, x: axis[index] ?? index}))
    .filter((point) => Number.isFinite(point.value));
  const observations = points.map((point) => point.value);
  if (!observations.length) {
    panel.append(node("p", "No samples available."));
    return panel;
  }
  const latest = observations.at(-1);
  const figure = node("canvas");
  figure.width = 480;
  figure.height = 104;
  figure.setAttribute("role", "img");
  figure.setAttribute("aria-label", `${title}, latest ${latest.toFixed(2)} ${unit}, ${observations.length} samples`);
  const drawing = figure.getContext("2d");
  const colors = getComputedStyle(document.documentElement);
  const bottom = Math.min(...observations);
  const span = Math.max(...observations) - bottom;
  drawing.strokeStyle = colors.getPropertyValue("--border");
  for (const line of [16, 52, 88]) {
    drawing.beginPath(); drawing.moveTo(8, line); drawing.lineTo(472, line); drawing.stroke();
  }
  drawing.strokeStyle = colors.getPropertyValue("--gold");
  drawing.fillStyle = drawing.strokeStyle;
  drawing.lineWidth = 3;
  drawing.beginPath();
  points.forEach(({value, x: point}, index) => {
    const x = 8 + (point - points[0].x) * 464 / (points.at(-1).x - points[0].x || 1);
    const y = span ? 88 - (value - bottom) * 72 / span : 52;
    if (!index) drawing.moveTo(x, y);
    else drawing.lineTo(x, y);
  });
  drawing.stroke();
  if (observations.length === 1) drawing.fillRect(8, 50, 4, 4);
  const range = axis.length ? ` · ${points[0].x}–${points.at(-1).x}` : "";
  panel.append(node("p", `${latest.toFixed(2)} ${unit} · ${observations.length} measurements${range}`), figure);
  return panel;
}

async function telemetryPanel(content, selected) {
  const data = await api("/api/studio");
  if (tab !== selected || $("studio-view").hidden) return;
  const resources = data.resources;
  if (selected === "Overview") {
    liveResources.push(resources);
    if (liveResources.length > 48) liveResources.shift();
    const cluster = await api("/api/cluster");
    if (tab !== selected || $("studio-view").hidden) return;
    content.replaceChildren();
    cardGrid(content, card("CPU utilization", resources.cpu_percent.toFixed(1) + "%",
      (resources.logical_cpus ?? "Unknown") + " logical CPUs · Live"),
      card("RAM in use", (resources.ram_total_mib - resources.ram_available_mib).toFixed(0) + " MiB",
        resources.ram_available_mib.toFixed(0) + " MiB available"),
      card("Web process", resources.server_rss_mib.toFixed(1) + " MiB",
        "Process tree " + resources.tree_rss_mib.toFixed(1) + " MiB"),
      card("GPU", resources.gpu?.name || "Unavailable",
        resources.gpu?.vram_total_mb ? resources.gpu.vram_used_mb + " / " + resources.gpu.vram_total_mb
          + " MiB VRAM · " + (typeof resources.gpu.temperature_c === "number" ? resources.gpu.temperature_c + " °C" : "Temperature unavailable")
          : "Live GPU telemetry unavailable"));
    const shared = cluster.cluster;
    if (shared) cardGrid(content, card("Distributed round", String(shared.round), `Checkpoint ${shared.checkpoint_status}`),
      card("Coordinator", shared.coordinator, `Leadership epoch ${shared.epoch}`),
      card("Traffic", `${cluster.bytes.toLocaleString()} B`, `${shared.workers.filter((worker) => worker.connected).length} connected workers`));
    cardGrid(content, chart("CPU utilization", liveResources.map((item) => item.cpu_percent), "%"),
      chart("Available RAM", liveResources.map((item) => item.ram_available_mib), "MiB"),
      chart("GPU utilization", liveResources.map((item) => item.gpu?.utilization_percent), "%"));
    const run = data.runs.find((item) => item.id === data.activity.training);
    if (run) {
      const table = node("dl");
      fields(table, {"Training run": run.id, Step: run.metrics.step, "Training loss": run.metrics.train_loss,
        "Validation loss": run.metrics.val_loss, "Tokens/s": run.metrics.tokens_per_sec, Checkpoint: run.checkpoint ? "Recorded" : "Pending"});
      content.append(table);
    } else {
      content.append(node("p", "No Studio training run is active."));
    }
  } else {
    const list = $("training-runs");
    if (!list) return;
    list.replaceChildren();
    for (const run of data.runs) {
      const panel = card(run.id, run.metrics.step === undefined ? "Awaiting metrics" : "Step " + run.metrics.step);
      const info = node("dl");
      fields(info, {"Train loss": run.metrics.train_loss, "Validation loss": run.validation.at(-1)?.loss,
        "Tokens/s": run.metrics.tokens_per_sec, "Valid token exposures": run.metrics.valid_tokens_processed,
        Checkpoint: run.checkpoint || "Pending"});
      panel.append(info);
      if (run.history.length) cardGrid(panel,
        chart("Training loss by step", run.history.map((row) => row.train_loss), "", run.history.map((row) => row.step)),
        chart("Validation loss by step", run.validation.map((row) => row.loss), "", run.validation.map((row) => row.step)),
        chart("Tokens per second by step", run.history.map((row) => row.tokens_per_sec), "tokens/s", run.history.map((row) => row.step)),
        chart("Training process RAM", run.history.map((row) => row.resources?.process_rss_mb), "MiB"),
        chart("Training process peak allocated VRAM", run.history.map((row) => row.resources?.peak_vram_allocated_mb), "MiB"));
      if (run.checkpoint) {
        const resume = action("Resume verified checkpoint", () => studioAction(async () => {
          const settings = $("training-form").elements;
          const target = settings.namedItem("steps");
          if (target.valueAsNumber <= run.checkpoint_step) target.value = String(run.checkpoint_step + 1);
          await api("/api/training/start", {resume: run.id, model: settings.namedItem("model").value,
            device: settings.namedItem("device").value, steps: target.valueAsNumber});
          status("studio-status", `Resume requested through step ${target.value}.`);
        }));
        resume.disabled = run.checkpoint_step >= run.max_steps;
        panel.append(resume);
        if (resume.disabled) panel.append(node("p", "This run reached its configured optimizer step limit."));
      }
      if (run.log) {
        const detail = node("details");
        detail.append(node("summary", "Local run log"), node("pre", run.log));
        panel.append(detail);
      }
      list.append(panel);
    }
    if (!data.runs.length) list.append(node("p", "Studio has no recorded training runs."));
  }
}

function trainingForm(content) {
  const form = node("form", "", "card form-grid");
  form.id = "training-form";
  const model = node("select");
  model.name = "model";
  chooseModels(model);
  const device = node("select");
  device.name = "device";
  for (const value of ["cpu", "cuda"]) {
    const item = node("option", value.toUpperCase());
    item.value = value;
    device.append(item);
  }
  const steps = node("input");
  steps.name = "steps";
  steps.type = "number";
  steps.min = "1";
  steps.max = "24";
  steps.value = "3";
  steps.required = true;
  const source = node("input");
  source.placeholder = "step_000018";
  source.pattern = "step_[0-9]{6}";
  const launch = node("button", "Start bounded run", "primary");
  form.append(ask("Model configuration, dataset and tokenizer", model), ask("Device", device),
    ask("Stop at optimizer step", steps), ask("Fork approved generation (optional)", source), launch,
    action("Graceful stop", () => studioAction(async () => {
      await api("/api/training/stop", {});
      status("studio-status", "Stop requested at the next committed step.");
    })));
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    studioAction(async () => {
      const run = await api("/api/training/start", {model: model.value, device: device.value,
        steps: steps.valueAsNumber, source: source.value || null});
      status("studio-status", "Started " + run.id);
    });
  });
  const list = node("div");
  list.id = "training-runs";
  content.append(form, list);
}

function tokenizerPanel(content) {
  const form = node("div", "", "card form-grid");
  const model = node("select");
  chooseModels(model);
  const input = node("textarea");
  input.rows = 4;
  const result = node("pre");
  form.append(ask("Approved tokenizer", model), ask("Text or numeric token IDs", input),
    action("Encode and verify round trip", () => studioAction(async () => {
      const data = await api("/api/tokenize", {model: model.value, text: input.value});
      result.textContent = JSON.stringify(data, null, 2);
    }), "primary"),
    action("Decode token IDs", () => studioAction(async () => {
      const ids = JSON.parse(input.value);
      const data = await api("/api/tokenize", {model: model.value, ids});
      result.textContent = JSON.stringify(data, null, 2);
    })), result);
  content.append(form);
}

function workerPanel(content, data, hosts = false) {
  if (!data.cluster) {
    content.append(card(hosts ? "Host management" : "Worker network", "No cluster selected", "Select a managed run in cluster.json."));
    return;
  }
  const cluster = data.cluster;
  const info = node("dl");
  fields(info, {Cluster: cluster.cluster_id, Coordinator: cluster.coordinator,
    Epoch: cluster.epoch, Round: cluster.round, "Model version": cluster.model_version,
    Checkpoint: cluster.checkpoint_status, "Communication bytes": data.bytes,
    "Assigned slots": cluster.current_work.assigned, "Completed slots": cluster.current_work.completed,
    "Last training loss": cluster.last_round?.loss, Scheduling: cluster.stopped ? "Stopped" : cluster.paused ? "Paused" : "Active"});
  content.append(info);
  const topology = node("div", "", "topology");
  const members = cluster.members.filter((member) => hosts ? member.role !== "worker" : true);
  for (const member of members) {
    const worker = cluster.workers.find((item) => item.node === member.node);
    const work = cluster.worker_work.find((item) => item.node === member.node);
    const coordinator = member.node === cluster.coordinator;
    const role = member.role === "admin" ? "Founder administrator" : coordinator ? "Coordinator" :
      member.role === "worker" ? "Compute worker" : data.mode === "local" ? "Local standby" : "Registered host slot";
    const detail = node("details", "", "card topology-node");
    detail.append(node("summary", `${role} · ${member.node}`));
    const fieldsList = node("dl");
    fields(fieldsList, {Status: worker?.connected ? "Online" : worker ? "Offline" :
      member.role === "worker" ? "Awaiting registration" : coordinator ? "Assigned authority" : undefined,
    "Last heartbeat": worker ? new Date(worker.last_seen * 1000).toLocaleString() : undefined,
    Device: worker?.device.toUpperCase(), "Resource availability": undefined, "Assigned jobs": work?.assigned,
    "Committed updates": work?.committed, "Model version": coordinator ? cluster.model_version : undefined,
    "Eligibility": member.role === "host" ? (data.mode === "local" ? "Same-machine transfer" : "Physical transfer disabled") : undefined});
    detail.append(fieldsList);
    topology.append(detail);
  }
  content.append(topology, action("Refresh topology", () => studioAction(renderStudio)));
  if (hosts) {
    const physical = action("Transfer to a physical host", () => {});
    physical.disabled = true;
    content.append(card("Planned transfer", cluster.pending_target ? `Pending activation by ${cluster.pending_target}` :
      cluster.paused ? "Scheduling paused" : "Scheduling active", "Physical transfer requires durable cross-host authority."), physical);
  }
  if (cluster.stopped) return;
  const controls = node("div", "", "card form-grid");
  const adjust = (operation, values) => studioAction(async () => {
    const result = await api("/api/cluster/" + operation, values);
    if (result.invitation) {
      const dialog = node("dialog");
      dialog.append(node("h2", "One-time worker invitation"), node("pre", result.invitation),
        action("Close", () => dialog.close()));
      dialog.addEventListener("close", () => dialog.remove());
      document.body.append(dialog);
      dialog.showModal();
      return;
    }
    await renderStudio();
  });
  if (!cluster.pending_target) {
    controls.append(action(cluster.paused ? "Resume scheduling" : "Pause scheduling",
      () => adjust(cluster.paused ? "resume" : "pause", {})));
  }
  controls.append(action("Stop cluster", () => {
    if (confirm("Stop cluster " + cluster.cluster_id + "?")) adjust("stop", {confirm: true});
  }));
  if (hosts && data.mode === "local" && cluster.round > 0 && !cluster.pending_target) {
    const target = cluster.coordinator === "host_a" ? "host_b" : "host_a";
    const transfer = action("Request local host transfer", () => {
      if (confirm("Transfer to " + target + " after committed round " + cluster.round + " in epoch " + cluster.epoch + "?")) {
        adjust("transfer", {target, epoch: cluster.epoch, round: cluster.round, confirm: true});
      }
    });
    transfer.disabled = !cluster.paused;
    controls.append(transfer);
  } else if (!hosts && data.mode === "private") {
    const slot = node("select");
    for (const value of ["worker_a", "worker_b"]) slot.append(node("option", value));
    const ip = node("input");
    ip.maxLength = 15;
    controls.append(ask("Worker slot", slot), ask("Approved overlay address", ip),
      action("Generate one-time invitation", () => adjust("invite", {node: slot.value, peer: ip.value})),
      action("Revoke worker", () => {
        if (confirm("Revoke the worker assigned to " + slot.value + "?")) {
          adjust("revoke", {node: slot.value, confirm: true});
        }
      }));
  }
  content.append(controls);
}

async function connectPanel(content) {
  const data = await api("/api/connect");
  if (tab !== "Connect") return;
  const panel = card("Connect New Computer", data.enabled ? data.health : "Onboarding service is off");
  content.append(panel);
  if (!data.enabled) {
    panel.append(node("p", "Start Studio with a Connect pilot run to create invitations."));
    return;
  }

  const form = node("form");
  const device = node("input");
  device.required = true;
  device.maxLength = 48;
  device.placeholder = "e.g. Research laptop";
  const selector = (options) => {
    const select = node("select");
    for (const [value, text] of options) {
      const option = node("option", text);
      option.value = value;
      select.append(option);
    }
    return select;
  };
  const number = (min, max, value) => {
    const input = node("input");
    input.type = "number";
    input.min = min;
    input.max = max;
    input.value = value;
    input.required = true;
    return input;
  };
  const audience = selector([["local", "This computer"], ["peer", "Approved HTTPS gateway"]]);
  audience.options[1].disabled = !data.remote_ready;
  if (data.remote_ready) audience.value = "peer";
  const slot = selector([["worker_a", "Worker A"], ["worker_b", "Worker B"]]);
  const mode = selector(data.native_package ? [["browser", "Browser"], ["native", "Windows launcher"]]
    : [["browser", "Browser"]]);
  const workload = selector([["linear_fp64", "Linear regression (FP64)"]]);
  const expires = number(1, 60, 15);
  const duty = number(10, 100, 25);
  const seconds = number(30, 240, 120);
  const inputs = node("div");
  inputs.className = "connect-fields";
  for (const [name, input] of [["Device name", device], ["Access route", audience], ["Training slot", slot],
    ["Compute mode", mode], ["Permitted workload", workload], ["Link expires in minutes", expires],
    ["Maximum scheduling target (%)", duty], ["Maximum session (seconds)", seconds]]) {
    const label = node("label", name);
    label.append(input);
    inputs.append(label);
  }
  const create = node("button", "Create invitation");
  create.type = "submit";
  const share = node("div");
  form.append(inputs, create, share);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    studioAction(async () => {
      const result = await api("/api/connect/create", {node: slot.value, label: device.value.trim(),
        mode: mode.value, audience: audience.value, workload: workload.value,
        expires: Number(expires.value) * 60, duty: Number(duty.value), seconds: Number(seconds.value)});
      const link = node("input");
      link.readOnly = true;
      link.value = result.link;
      link.setAttribute("aria-label", "One-time invitation link");
      share.replaceChildren(link, action("Copy invitation link", () => studioAction(async () => {
        await navigator.clipboard.writeText(result.link);
        status("studio-status", "Invitation copied.");
      })));
      await refreshDevices();
    });
  });
  const diagnostics = node("p");
  const controls = node("div", "", "card form-grid");
  const overview = node("div");
  const list = node("div");
  const samples = [];
  const openDetails = new Set();
  let refreshing = false;
  async function refreshDevices() {
    if (refreshing) return;
    refreshing = true;
    try {
      const [snapshot, local] = await Promise.all([api("/api/connect"), api("/api/studio")]);
      if (!content.isConnected || tab !== "Connect") return;
      diagnostics.textContent = snapshot.remote_ready ? `Gateway connected · ${snapshot.remote_origin}`
        : (snapshot.remote_origin ? "Gateway unavailable. Check HTTPS and coordinator credentials."
          : "Configure an approved HTTPS gateway to invite a remote computer.");
      audience.options[1].disabled = !snapshot.remote_ready;
      if (!snapshot.remote_ready && audience.value === "peer") audience.value = "local";
      controls.replaceChildren();
      if (snapshot.gateway_enabled !== null) controls.append(action(snapshot.gateway_enabled ? "Stop gateway link" : "Start gateway link",
        () => change("gateway", null, {enabled: !snapshot.gateway_enabled})));
      controls.append(action(snapshot.paused ? "Resume shared run" : "Pause shared run",
        () => change("pause_run", null, {paused: !snapshot.paused})), action("Open local ARJUN training", () => {
        tab = "Training";
        return studioAction(renderStudio);
      }));
      networkDashboard(overview, snapshot, local, samples);
      if (list.contains(document.activeElement) && document.activeElement.tagName === "INPUT") return;
      list.replaceChildren();
      for (const row of snapshot.devices) {
        const item = card(row.label, row.connection_state);
        item.append(node("p", `${row.mode === "browser" ? "Browser Web Worker · FP64" : "Windows CPU · FP64"} · ${row.audience === "local" ? "Loopback" : "Private HTTPS enrollment"}`));
        if (row.status === "pending") item.append(action("Approve device", () => change("approve", row.id)));
        if (row.status === "approved") item.append(action(row.founder_paused ? "Allow compute" : "Pause device",
          () => change("pause_device", row.id, {paused: !row.founder_paused})));
        if (row.renewable) item.append(action("Renew access", () => change("renew", row.id)));
        if (row.renewable || ["issued", "pending", "approved"].includes(row.status)) item.append(action("Revoke", () => {
          if (confirm("Revoke this invitation and disconnect the device?")) change("revoke", row.id);
        }));
        if (row.device_id) {
          const detail = deviceDetails(row);
          detail.open = openDetails.has(row.id);
          detail.ontoggle = () => detail.open ? openDetails.add(row.id) : openDetails.delete(row.id);
          const alias = node("input");
          alias.maxLength = 48;
          alias.value = row.label;
          detail.append(ask("Device alias", alias), action("Save alias", () => change("rename", row.id, {name: alias.value.trim()})));
          item.append(detail);
        }
        list.append(item);
      }
    } finally {
      refreshing = false;
    }
  }
  function change(operation, id, extras = {}) {
    studioAction(async () => {
      await api("/api/connect/" + operation, id ? {id, ...extras} : extras);
      share.replaceChildren();
      await refreshDevices();
    });
  }
  panel.append(diagnostics, form);
  content.append(node("h2", "Network and Compute"), controls, overview,
    action("Refresh devices", () => studioAction(refreshDevices)), list);
  await refreshDevices();
  if (tab === "Connect") refresh = setInterval(() => studioAction(refreshDevices), 2500);
}

function deviceDetails(row) {
  const detail = node("details");
  detail.append(node("summary", "Device details"));
  const info = node("dl");
  const hardware = row.hardware || {};
  const work = row.contribution || {};
  fields(info, {"Device ID": row.device_id, "Telemetry source": hardware.source || "Unavailable",
    Hostname: hardware.hostname || "Unavailable", "CPU model": hardware.cpu_model || "Unavailable",
    "Logical threads": hardware.logical_cpus ?? "Unavailable", "System RAM (MiB)": hardware.ram_total_mib ?? "Unavailable",
    "Available system RAM (MiB)": hardware.ram_available_mib ?? "Unavailable", "CPU utilization (%)": hardware.cpu_percent ?? "Unavailable",
    "GPU model": hardware.gpu_model ?? "Unavailable", "GPU utilization (%)": hardware.gpu_percent ?? "Unavailable",
    "Device-wide VRAM in use (MiB)": hardware.vram_used_mib ?? "Unavailable",
    "Device-wide VRAM available (MiB)": hardware.vram_available_mib ?? "Unavailable",
    "GPU temperature (°C)": hardware.gpu_temperature_c ?? "Unavailable",
    "GPU VRAM allocated by worker process": "Unavailable", "Valid training tokens": "Unavailable for FP64 linear workload",
    "Committed samples": work.samples ?? 0, "Assigned jobs": work.assigned ?? 0, "Accepted updates": work.accepted ?? 0,
    "Pending jobs or updates": work.pending ?? 0, "Committed updates": work.committed ?? 0, "Rejected submissions": row.rejected,
    "Duplicate receipts": row.duplicates, "Reported committed compute (ms)": work.compute_ms_reported?.toFixed(2) ?? 0,
    "Last heartbeat": row.last_heartbeat ? new Date(row.last_heartbeat * 1000).toLocaleString() : "Unavailable",
    "Application round-trip (ms)": hardware.rtt_ms ?? "Unavailable", "Uploaded JSON bytes": row.upload,
    "Downloaded JSON bytes": row.download, "Current session uptime (s)": row.uptime_seconds?.toFixed(1) ?? "Offline"});
  detail.append(info);
  const rounds = Object.entries(work.by_round || {});
  const accepted = Object.entries(work.accepted_by_round || {});
  const days = Object.entries(work.daily || {});
  cardGrid(detail, chart("Committed samples by round", rounds.map(([, count]) => count), "samples", rounds.map(([round]) => Number(round))),
    chart("Accepted updates by round", accepted.map(([, count]) => count), "updates", accepted.map(([round]) => Number(round))),
    chart("Daily committed samples (UTC)", days.map(([, count]) => count), "samples"));
  if (days.length) detail.append(node("p", days.map(([day, count]) => `${day} · ${count.toLocaleString()}`).join(" | ")));
  return detail;
}

function networkDashboard(target, shared, local, samples) {
  const now = performance.now();
  const last = samples.at(-1);
  const connected = shared.devices.filter((row) => row.connected).length;
  const computing = shared.devices.filter((row) => row.connection_state === "Computing").length;
  const resources = local.resources;
  const traffic = last ? (shared.bytes - last.bytes) / ((now - last.time) / 1000) : null;
  samples.push({time: now, bytes: shared.bytes, traffic, connected, ...resources});
  if (samples.length > 48) samples.shift();
  const round = shared.history.at(-1);
  const prior = shared.history.at(-2);
  const throughput = prior?.committed && round?.committed > prior.committed
    ? `${(round.count / (round.committed - prior.committed)).toFixed(0)} committed samples/s` : "Waiting for two timed commits";
  target.replaceChildren();
  cardGrid(target, card("Registered devices", String(shared.devices.filter((row) => row.device_id).length),
    `${connected} online · ${computing} with pending work`),
  card("Active coordinator", shared.coordinator, `Epoch ${shared.epoch} · No eligible physical standby`),
  card("Shared FP64 run", shared.run, `${shared.round}/${shared.rounds} committed optimizer steps and rounds`),
  card("Shared throughput", throughput, round ? `Last round loss ${round.loss.toFixed(6)}` : "Waiting for a committed round"),
  card("Shared checkpoint", shared.checkpoint.slice(0, 12), shared.paused ? "Paused" : shared.health),
  card("Training traffic", `${shared.bytes.toLocaleString()} bytes`, Number.isFinite(traffic) ? `${traffic.toFixed(0)} JSON bytes/s` : "Sampling"));
  const run = local.runs.find((item) => item.id === local.activity.training) || local.runs[0];
  if (run) cardGrid(target, card("Local ARJUN Transformer", run.id,
    `Step ${run.metrics.step ?? "pending"} · checkpoint ${run.checkpoint || "pending"}`),
  card("Local losses and throughput", `Train ${run.metrics.train_loss?.toFixed(4) ?? "pending"} · Validation ${run.validation.at(-1)?.loss?.toFixed(4) ?? "pending"}`,
    `${run.metrics.tokens_per_sec ?? "Pending"} tokens/s · ${run.metrics.valid_tokens_processed ?? "Pending"} valid token exposures`));
  const host = node("dl");
  fields(host, {"Coordinator CPU (device-wide)": resources.cpu_model || "Unavailable", "Logical threads": resources.logical_cpus,
    GPU: resources.gpu?.name || "Unavailable", "GPU temperature (°C)": resources.gpu?.temperature_c,
    "System RAM available (MiB)": resources.ram_available_mib.toFixed(0), "System RAM total (MiB)": resources.ram_total_mib.toFixed(0),
    "Device VRAM available (MiB)": resources.gpu?.vram_free_mb, "Studio process RSS (MiB)": resources.server_rss_mib.toFixed(0)});
  target.append(host);
  cardGrid(target, chart("Shared loss by committed round", shared.history.map((item) => item.loss), "", shared.history.map((item) => item.round)),
    chart("Connected workers", samples.map((item) => item.connected), "workers"),
    chart("Coordinator CPU utilization", samples.map((item) => item.cpu_percent), "%"),
    chart("Coordinator GPU utilization", samples.map((item) => item.gpu?.utilization_percent), "%"),
    chart("Coordinator RAM in use", samples.map((item) => item.ram_total_mib - item.ram_available_mib), "MiB"),
    chart("Coordinator VRAM in use", samples.map((item) => item.gpu?.vram_used_mb), "MiB"),
    chart("Training network throughput", samples.map((item) => item.traffic), "JSON bytes/s"));
  if (run) cardGrid(target, chart("Local ARJUN tokens per second", run.history.map((item) => item.tokens_per_sec), "tokens/s",
    run.history.map((item) => item.step)));
}

async function renderStudio() {
  clearInterval(refresh);
  const selected = tab;
  for (const button of $("studio-nav").querySelectorAll("button")) {
    button.setAttribute("aria-selected", String(button.dataset.tab === selected));
  }
  const content = $("studio-content");
  content.replaceChildren();
  if (selected === "Overview" || selected === "Training") {
    if (selected === "Training") trainingForm(content);
    await telemetryPanel(content, selected);
    refresh = setInterval(() => studioAction(() => telemetryPanel(content, selected)), 3000);
  } else if (selected === "Tokenizer") {
    tokenizerPanel(content);
  } else if (selected === "Models") {
    await models();
    for (const item of catalog) {
      const panel = card(item.display_name + " · " + item.id, item.available ? item.checkpoint : "Unavailable");
      const info = node("dl");
      fields(info, {Architecture: item.architecture, Parameters: item.parameters, Context: item.context,
        Device: item.device, Tokenizer: item.tokenizer, Status: item.status});
      panel.append(info);
      content.append(panel);
    }
  } else if (selected === "Workers" || selected === "Hosts") {
    const network = await api("/api/cluster");
    if (tab === selected) workerPanel(content, network, selected === "Hosts");
  } else if (selected === "Connect") {
    await connectPanel(content);
  } else if (selected === "Settings") {
    content.append(card("Local access", "Loopback only", "Sign out from the header to end the current session."),
      card("Display", document.documentElement.dataset.theme === "dark" ? "Dark mode" : "Light mode"));
  } else {
    const data = await api("/api/artifacts");
    if (selected === "Datasets") {
      for (const item of data.datasets) {
        const panel = card(item.name + " · " + item.version, item.manifest);
        const info = node("dl");
        fields(info, {Fingerprint: item.dataset, Tokenizer: item.tokenizer});
        panel.append(info);
        if (item.statistics) panel.append(node("pre", JSON.stringify(item.statistics, null, 2)));
        const sources = node("ul");
        for (const source of item.sources) {
          sources.append(node("li", source.source_id + " · " + source.license_id + " · " + source.split));
        }
        panel.append(sources);
        content.append(panel);
      }
      if (!data.datasets.length) content.append(node("p", "No approved datasets are available."));
    } else {
      for (const [phase, report] of Object.entries(data.reports)) {
        const panel = card(phase, "Historical evidence");
        panel.append(node("pre", JSON.stringify(report, null, 2)));
        content.append(panel);
      }
      if (!Object.keys(data.reports).length) content.append(node("p", "Local experiment summaries are unavailable."));
    }
  }
}

async function studioAction(operation) {
  try { await operation(); } catch (error) { status("studio-status", error.message, true); }
}

async function guarded(operation) {
  try { await operation(); } catch (error) { status("chat-status", error.message, true); }
}

function route() {
  if (!csrf) return;
  const studio = location.hash === "#studio";
  $("studio-view").hidden = !studio;
  $("chat-view").hidden = studio;
  $("nav-studio").toggleAttribute("aria-current", studio);
  $("nav-chat").toggleAttribute("aria-current", !studio);
  if (studio) studioAction(renderStudio);
  else clearInterval(refresh);
}

async function enter() {
  $("login").hidden = true;
  $("workspace").hidden = false;
  $("logout").hidden = false;
  await models();
  await loadHistory();
  route();
  scheduleContext();
}

theme(localStorage.getItem("arjun-theme") === "light" ? "light" : "dark");
toggleHistory(!compact.matches);
compact.addEventListener("change", (event) => toggleHistory(!event.matches));
$("history-panel").addEventListener("keydown", (event) => {
  if (event.key === "Escape" && compact.matches) {
    toggleHistory(false);
    $("history-toggle").focus();
  }
});
$("theme").addEventListener("click", () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
addEventListener("hashchange", route);
$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const field = event.currentTarget.elements.secret;
  try {
    csrf = (await api("/api/login", {secret: field.value})).csrf;
    field.value = "";
    await enter();
  } catch (error) {
    status("login-error", error.message, true);
  }
});
$("history-toggle").addEventListener("click", () => toggleHistory($("history-panel").hidden));
$("new-chat").addEventListener("click", () => guarded(newChat));
for (const id of ["prompt", "models", "context-mode", "tokens"]) $(id).addEventListener("input", scheduleContext);
$("logout").addEventListener("click", () => guarded(async () => {
  if (streaming) throw new Error("Stop generation before signing out.");
  await api("/api/logout", {});
  location.reload();
}));
$("bootstrap").addEventListener("click", async () => {
  $("bootstrap").disabled = true;
  status("login-error", "");
  try {
    const {code, expires_in} = await api("/api/bootstrap/start", {});
    status("bootstrap-status", `Type ${code} in the launcher and press Enter.`);
    const expires = Date.now() + expires_in * 1000;
    while (Date.now() < expires && !csrf) {
      await new Promise((resolve) => setTimeout(resolve, 1200));
      if (csrf) return;
      const session = await api("/api/bootstrap/redeem", {});
      if (session.csrf) {
        csrf = session.csrf;
        await enter();
        return;
      }
    }
    if (!csrf) throw new Error("Local approval expired. Request another code or sign in with the key.");
  } catch (error) {
    status("login-error", error.message, true);
  } finally {
    status("bootstrap-status", "");
    $("bootstrap").disabled = false;
  }
});
$("search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => guarded(loadHistory), 200);
});
$("information").addEventListener("click", () => guarded(async () => { await models(); displayModel(); }));
$("settings").addEventListener("click", () => $("settings-dialog").showModal());
$("prompt").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  guarded(() => runGeneration());
});
$("regenerate").addEventListener("click", () => guarded(() => runGeneration(true)));
$("stop").addEventListener("click", () => guarded(async () => {
  await api("/api/generate/stop", {id: active});
  status("chat-status", "Stopping generation…");
}));
$("studio-nav").addEventListener("click", (event) => {
  if (!event.target.dataset.tab) return;
  tab = event.target.dataset.tab;
  status("studio-status", "");
  studioAction(renderStudio);
});
api("/api/session").then((session) => { csrf = session.csrf; return enter(); }).catch(() => {});
api("/api/bootstrap").then((result) => { $("bootstrap").hidden = !result.available; }).catch(() => {});

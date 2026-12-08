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

function chart(title, values, unit) {
  const panel = node("article", "", "card chart");
  panel.append(node("h2", title));
  const observations = values.filter(Number.isFinite);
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
  observations.forEach((value, index) => {
    const x = 8 + index * 464 / Math.max(1, observations.length - 1);
    const y = span ? 88 - (value - bottom) * 72 / span : 52;
    if (!index) drawing.moveTo(x, y);
    else drawing.lineTo(x, y);
  });
  drawing.stroke();
  if (observations.length === 1) drawing.fillRect(8, 50, 4, 4);
  panel.append(node("p", `${latest.toFixed(2)} ${unit} · ${observations.length} samples`), figure);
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
      fields(info, {"Train loss": run.metrics.train_loss, "Validation loss": run.metrics.val_loss,
        "Tokens/s": run.metrics.tokens_per_sec, Checkpoint: run.checkpoint ? "Recorded" : "Pending"});
      panel.append(info);
      if (run.history.length) cardGrid(panel, chart("Training loss", run.history.map((row) => row.train_loss), ""),
        chart("Validation loss", run.history.map((row) => row.val_loss), ""));
      if (run.checkpoint) {
        panel.append(action("Resume verified checkpoint", () => studioAction(async () => {
          const settings = $("training-form").elements;
          await api("/api/training/start", {resume: run.id, model: settings.namedItem("model").value,
            device: settings.namedItem("device").value, steps: settings.namedItem("steps").valueAsNumber});
          status("studio-status", "Resume requested.");
        })));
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
  const launch = node("button", "Start bounded run", "primary");
  form.append(ask("Model configuration, dataset and tokenizer", model), ask("Device", device),
    ask("Stop at optimizer step", steps), launch,
    action("Graceful stop", () => studioAction(async () => {
      await api("/api/training/stop", {});
      status("studio-status", "Stop requested at the next committed step.");
    })));
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    studioAction(async () => {
      const run = await api("/api/training/start", {model: model.value, device: device.value, steps: steps.valueAsNumber});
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
  const audience = selector(data.remote_ready
    ? [["peer", "Approved private peer"], ["local", "This computer"]]
    : [["local", "This computer"]]);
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
  const list = node("div");
  async function refreshDevices() {
    const snapshot = await api("/api/connect");
    diagnostics.textContent = `Round ${snapshot.round}/${snapshot.rounds} · Epoch ${snapshot.epoch} · ${snapshot.bytes} training JSON bytes · ${snapshot.health}`;
    list.replaceChildren();
    for (const row of snapshot.devices) {
      const item = card(row.label, row.connected ? "Connected" : row.status);
      item.append(node("p", `${row.node} · ${row.mode} · ${row.audience} · ${row.duty}% scheduling target · ${row.seconds}s max`));
      if (row.status === "pending") item.append(action("Approve device", () => change("approve", row.id)));
      if (["issued", "pending", "approved"].includes(row.status)) {
        item.append(action("Revoke", () => {
          if (confirm("Revoke this invitation and disconnect the device?")) change("revoke", row.id);
        }));
      }
      list.append(item);
    }
  }
  function change(operation, id) {
    studioAction(async () => {
      await api("/api/connect/" + operation, {id});
      share.replaceChildren();
      await refreshDevices();
    });
  }
  panel.append(node("p", data.remote_ready
    ? "Private HTTPS is configured. Confirm the approved peer can open the worker page."
    : "This worker page is reachable on this computer. Configure private HTTPS for a friend."),
    form, diagnostics, action("Refresh devices", () => studioAction(refreshDevices)), list);
  await refreshDevices();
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

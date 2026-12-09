import {themeSelect} from "./dropdown.js";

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
const numberText = (value) => Number.isFinite(value) ? value.toLocaleString(undefined, {maximumFractionDigits: 5}) : "Unavailable";
const clockTime = (value) => new Date(value).toLocaleTimeString();
function throughput(history, unit) {
  const latest = history.at(-1);
  const previous = history.at(-2);
  return previous?.committed && latest?.committed > previous.committed
    ? `${Math.round(latest.count / (latest.committed - previous.committed)).toLocaleString()} ${sharedUnit({unit})}/s`
    : "Waiting for two timed commits";
}

let streaming = false;
let tab = "Overview";
let refresh;
let searchTimer;
let currentMessages = [];
let contextTimer;
let contextRequest = 0;
const liveResources = [];
let studioRender = 0;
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
  localStorage.setItem("rudra-theme", value);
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
  if (input instanceof HTMLSelectElement) themeSelect(input, field);
  return label;
}

function chart(title, values, unit, axis = values.map((_, index) => index + 1), xLabel = "Measurement", xFormat = String) {
  const panel = node("article", "", "card chart");
  panel.append(node("h2", title));
  const points = values.map((value, index) => ({value, x: axis[index]}))
    .filter((point) => Number.isFinite(point.value) && Number.isFinite(point.x));
  const observations = points.map((point) => point.value);
  if (!observations.length) {
    panel.append(node("p", "No samples available."));
    return panel;
  }
  const latest = observations.at(-1);
  const figure = node("canvas");
  figure.width = 480;
  figure.height = 128;
  figure.setAttribute("role", "img");
  figure.setAttribute("aria-label", `${title}, latest ${latest.toFixed(2)} ${unit}, ${observations.length} samples`);
  const drawing = figure.getContext("2d");
  const colors = getComputedStyle(document.documentElement);
  const bottom = Math.min(...observations);
  const span = Math.max(...observations) - bottom;
  const topMargin = 14;
  const bottomLine = 112;
  const plotHeight = bottomLine - topMargin;
  drawing.strokeStyle = colors.getPropertyValue("--border");
  const format = (value) => value.toLocaleString(undefined, {maximumFractionDigits: 3, notation: "compact"});
  const ticks = span ? [[topMargin, bottom + span], [63, bottom + span / 2], [bottomLine, bottom]] : [[63, bottom]];
  const yLabels = node("div", "", span ? "chart-y" : "chart-y flat");
  yLabels.setAttribute("aria-hidden", "true");
  for (const [line, value] of ticks) {
    yLabels.append(node("span", format(value)));
    drawing.beginPath(); drawing.moveTo(4, line); drawing.lineTo(472, line); drawing.stroke();
  }
  drawing.strokeStyle = colors.getPropertyValue("--accent-secondary");
  drawing.fillStyle = drawing.strokeStyle;
  drawing.lineWidth = 3;
  drawing.beginPath();
  points.forEach(({value, x: point}, index) => {
    const x = 4 + (point - points[0].x) * 468 / (points.at(-1).x - points[0].x || 1);
    const y = span ? bottomLine - (value - bottom) * plotHeight / span : 63;
    if (!index) drawing.moveTo(x, y);
    else drawing.lineTo(x, y);
  });
  drawing.stroke();
  if (observations.length === 1) drawing.fillRect(2, 61, 5, 5);
  const plot = node("div", "", "chart-plot");
  plot.append(yLabels, figure);
  const labels = node("div", "", "chart-axis");
  labels.append(node("span", `${xLabel} · ${xFormat(points[0].x)}`));
  if (points.length > 1) labels.append(node("span", xFormat(points.at(-1).x)));
  panel.append(node("p", `${format(latest)} ${unit} · ${observations.length} measurements`), plot, labels);
  return panel;
}

async function telemetryPanel(content, selected) {
  const data = await api("/api/studio");
  if (!content.isConnected || tab !== selected || $("studio-view").hidden) return;
  const resources = data.resources;
  if (selected === "Overview") {
    const shared = await api("/api/connect");
    if (!content.isConnected || tab !== selected || $("studio-view").hidden) return;
    content.replaceChildren();
    const run = data.runs.find((item) => item.id === data.activity.training) || data.runs[0];
    const model = catalog.find((item) => item.available);
    const round = shared.history?.at(-1);
    const online = shared.devices?.filter((row) => row.connected) || [];
    const activeWorkers = online.filter((row) => row.connection_state === "Computing");
    const pilot = node("section", "", "studio-section");
    pilot.append(node("h2", "Shared training · " + sharedWorkload(shared)));
    if (shared.internet_pilot) {
      const controls = $("studio-actions");
      controls.hidden = false;
      internetButton(controls, shared.internet_pilot, (enabled) => studioAction(async () => {
        status("studio-status", "");
        await api("/api/connect/internet", {enabled});
        await telemetryPanel(content, selected);
      }));
      updateButton(controls, "connect", "Open Connect", () => {
        tab = "Connect";
        status("studio-status", "");
        return studioAction(renderStudio);
      });
      pilot.append(node("p", pilotMessage(shared.internet_pilot)));
    }
    if (shared.enabled) {
      const runStatus = shared.round >= shared.rounds ? "Complete" : shared.health;
      cardGrid(pilot, card("Training run", shared.run, `${shared.parameters} parameters · ${runStatus}`),
        card("Connected devices", String(online.length), `${activeWorkers.length} computing`),
        card("Coordinator", shared.coordinator, `Epoch ${shared.epoch}`),
        card("Committed rounds", `${shared.round} / ${shared.rounds}`, shared.paused ? "Scheduling paused" : "Optimizer updates"),
        card("Training loss", numberText(round?.loss), throughput(shared.history, shared.unit)),
        ...(shared.unit === "tokens" ? [card("Validation loss", numberText(round?.validation_loss))] : []),
        card("Network traffic", `${shared.bytes.toLocaleString()} B`, "Connect application payload"),
        card("Checkpoint", shared.checkpoint ? "Recorded" : "Pending", shared.checkpoint?.slice(0, 12)));
      pilot.lastChild.classList.add("summary-cards");
    } else {
      pilot.append(card("Connect", "No shared run configured"));
    }
    const transformer = node("section", "", "studio-section");
    transformer.append(node("h2", "Local training · ARJUN Transformer"));
    const running = data.activity.training && data.activity.exit_code === null;
    cardGrid(transformer, card(running ? "Active run" : "Latest Studio run", run?.id ?? "No training run",
      model ? `ARJUN · ${numberText(run?.parameters ?? model.parameters)} parameters` : "No approved checkpoint available"),
      card("Training loss", numberText(run?.metrics.train_loss), `Step ${run?.metrics.step ?? "pending"}`),
      card("Validation loss", numberText(run?.validation.at(-1)?.loss), "Latest recorded validation"),
      card("Throughput", numberText(run?.metrics.tokens_per_sec), "tokens/s"),
      card("Checkpoint", run?.checkpoint ?? "Pending"));
    transformer.lastChild.classList.add("summary-cards");
    const system = node("section", "", "studio-section");
    system.append(node("h2", "Workstation resources"));
    cardGrid(system, card("CPU", `${resources.cpu_percent.toFixed(1)}%`, `${resources.logical_cpus ?? "Unknown"} logical threads`),
      card("Available RAM", `${resources.ram_available_mib.toFixed(0)} MiB`, `of ${resources.ram_total_mib.toFixed(0)} MiB`),
      card("GPU", resources.gpu?.name ?? "Unavailable"),
      card("Studio process", `${resources.server_rss_mib.toFixed(1)} MiB`, "Resident memory"));
    system.lastChild.classList.add("summary-cards");
    content.append(pilot, transformer, system);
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
        chart("Training loss by step", run.history.map((row) => row.train_loss), "", run.history.map((row) => row.step), "Optimizer step"),
        chart("Validation loss by step", run.validation.map((row) => row.loss), "", run.validation.map((row) => row.step), "Optimizer step"),
        chart("Tokens per second by step", run.history.map((row) => row.tokens_per_sec), "tokens/s", run.history.map((row) => row.step), "Optimizer step"),
        chart("Training process RAM", run.history.map((row) => row.resources?.process_rss_mb), "MiB", run.history.map((row) => row.step), "Optimizer step"),
        chart("Training process peak allocated VRAM", run.history.map((row) => row.resources?.peak_vram_allocated_mb), "MiB", run.history.map((row) => row.step), "Optimizer step"));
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

const sessionChoices = [30, 60, 120, 240, 300, 600, 900, 1200, 1800, 3600];
const durationLabel = (seconds) => seconds % 60 ? seconds + " seconds" :
  seconds / 60 + (seconds === 60 ? " minute" : " minutes");

function durationChoices(select, choices, maximum, chosen) {
  select.replaceChildren(...[...new Set([...choices, chosen])].sort((a, b) => a - b)
    .filter((seconds) => seconds <= maximum).map((seconds) => new Option(durationLabel(seconds), seconds)));
  select.value = chosen <= maximum ? chosen : maximum;
}

function countdown(seconds) {
  if (!Number.isFinite(seconds)) return "Unavailable";
  const whole = Math.max(0, Math.ceil(seconds));
  return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
}

const recordedAt = (seconds) => seconds == null ? "Unavailable" : new Date(seconds * 1000).toLocaleString();
const workerSlot = (slot) => slot === "worker_a" ? "Worker A" : "Worker B";

async function connectPanel(content) {
  const data = await api("/api/connect");
  if (!content.isConnected) return;
  const panel = card("Connect New Computer", data.enabled ? data.run : "Onboarding service is off");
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
  const slot = selector(data.slots.map(({node: name}) => [name, workerSlot(name)]));
  const mode = selector(data.local_decoder_worker ? [["browser", "Browser"], ["native", "Local PyTorch worker"]]
    : data.native_package ? [["browser", "Browser"], ["native", "Windows launcher"]]
    : [["browser", "Browser"]]);
  const workload = selector([[data.workload, sharedWorkload(data)], ["gated", "705K ARJUN · numerical gate failed"]]);
  workload.options[1].disabled = true;
  const expires = node("select");
  durationChoices(expires, [120, 300, 600, 900, 1200, 1800, 3600], 3600, 900);
  const duty = number(10, 100, 25);
  const seconds = node("select");
  durationChoices(seconds, sessionChoices, data.session_limits[mode.value], 120);
  const inputs = node("div");
  inputs.className = "connect-fields";
  for (const [name, input] of [["Device name", device], ["Access route", audience], ["Training slot", slot],
    ["Compute mode", mode], ["Permitted workload", workload], ["Invitation expires after", expires],
    ["Maximum scheduling target (%)", duty], ["Maximum compute session", seconds]]) {
    inputs.append(ask(name, input));
  }
  const durationHint = node("p", "Invitation expiry covers enrollment and approval. Worker authorization starts after approval. Participants choose and consent to each compute session.");
  durationHint.id = "session-limit-hint";
  seconds.setAttribute("aria-describedby", durationHint.id);
  const warning = node("p");
  warning.setAttribute("role", "status");
  let gatewayRemaining = data.internet_pilot?.remaining_seconds;
  const showWarning = () => {
    if (data.local_decoder_worker && mode.options[1]) {
      mode.options[1].disabled = audience.value === "peer";
      if (mode.options[1].disabled && mode.value === "native") {
        mode.value = "browser";
        mode.dispatchEvent(new Event("change"));
      }
    }
    const message = audience.value === "peer" && Number.isFinite(gatewayRemaining) &&
      Number(seconds.value) > gatewayRemaining ? "The chosen compute limit exceeds the remaining gateway window." : "";
    if (warning.textContent !== message) warning.textContent = message;
  };
  mode.addEventListener("change", () => {
    durationChoices(seconds, sessionChoices, data.session_limits[mode.value], Number(seconds.value));
    showWarning();
  });
  seconds.addEventListener("change", showWarning);
  audience.addEventListener("change", showWarning);
  const create = node("button", "Create invitation", "primary");
  create.type = "submit";
  const share = node("div");
  let sharedInvitation;
  function showInvitation({id, link}, replacement = false) {
    sharedInvitation = {id, origin: new URL(link).origin};
    const field = node("input");
    field.readOnly = true;
    field.value = link;
    share.replaceChildren(ask(replacement ? "Replacement invitation · expires in 5 minutes" : "One-time invitation link", field),
      action("Copy invitation link", () => studioAction(async () => {
        await navigator.clipboard.writeText(link);
        status("studio-status", "Invitation copied.");
      })));
  }
  form.append(inputs, durationHint, warning, create, share);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    studioAction(async () => {
      const result = await api("/api/connect/create", {node: slot.value, label: device.value.trim(),
        mode: mode.value, audience: audience.value, workload: workload.value,
        expires: Number(expires.value), duty: Number(duty.value), seconds: Number(seconds.value)});
      showInvitation(result);
      status("studio-status", "Invitation created.");
      await refreshDevices(true);
    });
  });
  const diagnostics = node("p");
  diagnostics.setAttribute("role", "status");
  const controls = node("div", "", "actions");
  const slots = node("div", "", "device-list");
  const list = node("div", "", "device-list");
  let refreshing = false;
  async function refreshDevices(force = false) {
    if (refreshing) return;
    refreshing = true;
    try {
      const snapshot = await api("/api/connect");
      if (!panel.isConnected) return;
      const message = snapshot.internet_pilot ? pilotMessage(snapshot.internet_pilot) : (snapshot.remote_ready
        ? `Gateway connected · ${snapshot.remote_origin}` : snapshot.remote_origin
          ? "Gateway unavailable. Check HTTPS and coordinator credentials."
          : "Configure an approved HTTPS gateway to invite a remote computer.");
      if (diagnostics.textContent !== message) diagnostics.textContent = message;
      if (sharedInvitation && !snapshot.devices.some((row) => row.id === sharedInvitation.id && row.status === "issued" &&
        sharedInvitation.origin === (row.audience === "local" ? snapshot.local_origin : snapshot.remote_origin))) {
        share.replaceChildren();
        sharedInvitation = null;
      }
      const wasDisabled = audience.options[1].disabled;
      if (wasDisabled === snapshot.remote_ready) {
        audience.options[1].disabled = !snapshot.remote_ready;
        if (snapshot.remote_ready) audience.value = "peer";
        else if (audience.value === "peer") audience.value = "local";
      }
      const pilot = snapshot.internet_pilot;
      gatewayRemaining = pilot?.remaining_seconds;
      showWarning();
      if (pilot) {
        internetButton(controls, pilot, (enabled) => change("internet", null, {enabled}));
      } else if (snapshot.gateway_enabled !== null) {
        updateButton(controls, "gateway", snapshot.gateway_enabled ? "Stop gateway link" : "Start gateway link",
          () => change("gateway", null, {enabled: !snapshot.gateway_enabled}));
      }
      updateButton(controls, "pause", snapshot.paused ? "Resume shared run" : "Pause shared run",
        () => change("pause_run", null, {paused: !snapshot.paused}));
      updateButton(controls, "stop-sessions", "Stop All Sessions", () => {
        if (confirm("Disconnect all Connect workers and stop Internet Pilot? Accepted updates and checkpoints are kept.")) {
          change("stop_sessions", null, {confirm: true});
        }
      }, pilot?.state === "stopping");
      const owners = new Map(snapshot.slots.map(({node: name, owner_id}) => [name, owner_id]));
      for (const option of slot.options) option.disabled = Boolean(owners.get(option.value));
      if (!slot.value || owners.get(slot.value)) {
        const previous = slot.value;
        slot.value = [...slot.options].find((option) => !option.disabled)?.value ?? "";
        if (slot.value !== previous) slot.dispatchEvent(new Event("change"));
      }
      create.disabled = !slot.value;
      if (!force && (list.contains(document.activeElement) || slots.contains(document.activeElement))) return;
      const devices = new Map(snapshot.devices.map((row) => [row.id, row]));
      const record = (row, isOwner) => {
        const slotName = workerSlot(row.node);
        const state = row.status === "approved" ? (row.connected ? `Active · ${row.connection_state}` :
          row.founder_paused ? "Disconnected · Founder paused" : "Disconnected")
          : row.route_retired && row.status === "revoked" ? "Previous route retired" : row.connection_state;
        const item = card(isOwner ? slotName : row.label, isOwner ? row.label : slotName, state);
        const route = row.audience === "local" ? "Loopback" : "HTTPS";
        const expiry = row.enrolled_until && ["approved", "expired"].includes(row.status)
          ? "Authorization " + (row.status === "expired" ? "expired " : "until ") + recordedAt(row.enrolled_until)
          : ["issued", "pending", "expired"].includes(row.status)
            ? "Invitation " + (row.status === "expired" ? "expired " : "expires ") + recordedAt(row.expires) : "";
        item.append(node("p", expiry ? `${route} · ${expiry}` : route));
        const actions = node("div", "", "actions");
        if (row.status === "issued") actions.append(action("Cancel invitation", () => change("cancel", row.id)));
        if (row.status === "pending") {
          actions.append(action("Approve device", () => change("approve", row.id), "primary"),
            action("Decline approval", () => {
              if (confirm(`Decline ${row.label}'s approval and free ${slotName}?`)) change("revoke", row.id);
            }));
        }
        if (!owners.get(row.node) || isOwner) {
          const routeReady = row.audience === "local" || snapshot.remote_ready;
          if (routeReady && row.renewable && !row.connected) {
            actions.append(action("Reconnect", () => change("reconnect", row.id)));
          }
          if (routeReady && row.reinvite_eligible) {
            actions.append(action("Re-invite", () => {
              if (confirm(`Re-invite ${row.label}? Any existing access ends and the participant must request approval again.`)) {
                change("reinvite", row.id);
              }
            }));
          }
          if (!routeReady && row.reinvite_eligible) {
            item.append(node("p", "Start the approved HTTPS route to reconnect or re-invite this device."));
          }
        }
        if (row.status === "approved" && isOwner) {
          actions.append(action("Release slot", () => {
            if (confirm(`Release ${slotName} from ${row.label}? Device access ends. Contribution history, accepted updates and checkpoints are kept.`)) {
              change("release_slot", row.id, {confirm: true});
            }
          }));
        }
        if (actions.childElementCount) item.append(actions);
        return item;
      };
      slots.replaceChildren(...snapshot.slots.map(({node: name, owner_id}) => owner_id
        ? record(devices.get(owner_id), true) : card(workerSlot(name), "Available")));
      list.replaceChildren(...snapshot.devices.filter((row) => owners.get(row.node) !== row.id).map((row) => record(row, false)));
      if (!list.children.length) {
        list.append(node("p", "No past invitations or enrollments."));
      }
    } finally {
      refreshing = false;
    }
  }
  async function change(operation, id, extras = {}) {
    await studioAction(async () => {
      const result = await api("/api/connect/" + operation, id ? {id, ...extras} : extras);
      status("studio-status", "");
      if (operation === "reinvite") showInvitation(result, true);
      if (operation === "reconnect") {
        const link = node("a", "Open participant page");
        link.href = result.link;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        sharedInvitation = null;
        share.replaceChildren(node("p", "On the enrolled device, reopen its participant page and start a new session with consent."), link);
      }
      if (operation === "stop_sessions") {
        status("studio-status", `${result.disconnected} worker sessions disconnected.` +
          (result.internet_pilot?.state === "stopping" ? " Internet Pilot is stopping." : ""));
      }
      await refreshDevices(true);
    });
  }
  panel.append(diagnostics, controls, form);
  content.append(node("h2", "Worker slots"), slots, node("h2", "Past invitations and enrollments"), list);
  await refreshDevices();
  return refreshDevices;
}

function updateButton(group, key, label, handler, disabled = false) {
  let button = group.querySelector(`[data-control="${key}"]`);
  if (!button) {
    button = node("button");
    button.type = "button";
    button.dataset.control = key;
    group.append(button);
  }
  button.textContent = label;
  button.onclick = handler;
  button.disabled = disabled;
}

function internetButton(group, pilot, change) {
  const active = !["idle", "failed"].includes(pilot.state);
  const label = pilot.state === "failed" ? "Retry Connection" : active ? "Stop Internet Pilot" : "Start Internet Pilot";
  updateButton(group, "internet", label,
    () => change(!active), pilot.state === "stopping");
}

function pilotMessage(pilot) {
  const states = {idle: "Stopped", starting: "Starting", connector_registered: "Connector registered",
    dns_resolving: "DNS resolving", https_verifying: "HTTPS verifying", ready: "Ready", failed: "Failed", stopping: "Stopping"};
  const edge = pilot.edge_registered && ["dns_resolving", "https_verifying"].includes(pilot.state)
    ? "Connector registered · " : "";
  const remaining = !["idle", "failed", "stopping"].includes(pilot.state) && Number.isFinite(pilot.remaining_seconds)
    ? " Gateway remaining " + countdown(pilot.remaining_seconds) + "." : "";
  return `${edge}${states[pilot.state]} · ${pilot.message}${remaining}`;
}


async function exportConnectReport(device) {
  const query = device ? "?device=" + encodeURIComponent(device) : "";
  const report = await api("/api/connect/report" + query);
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2) + "\n"], {type: "application/json"}));
  const link = node("a");
  link.href = url;
  link.download = "rudra-" + report.run + (device ? "-" + device : "") + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function devicesPanel(content, root) {
  const heading = node("div", "", "actions");
  heading.append(node("h2", "Remote Worker Live View"));
  const exportRun = action("Export run JSON", () => studioAction(() => exportConnectReport()));
  heading.append(exportRun);
  const list = node("div", "", "device-list");
  const summary = node("p");
  const dialog = node("dialog");
  dialog.id = "device-dialog";
  dialog.setAttribute("aria-labelledby", "live-worker-name");
  content.append(heading, summary, list, dialog);
  const labels = ["Overview", "Hardware", "Session", "Contribution", "Connection Details"];
  let selectedId = "";
  let selectedView = "Overview";
  let snapshot;
  let sharedOrigin;
  let refreshing = false;
  const change = (operation, id, extras = {}) => studioAction(async () => {
    await api("/api/connect/" + operation, {id, ...extras});
    await refreshDevices(true);
  });
  function show(row) {
    selectedId = row.id;
    selectedView = "Overview";
    sharedOrigin = null;
    const title = node("h2", row.label);
    title.id = "live-worker-name";
    const titleRow = node("div", "", "worker-dialog-heading");
    const close = action("Close", () => dialog.close());
    close.setAttribute("aria-label", "Close device details");
    titleRow.append(title, close);
    const live = node("p", "", "worker-live");
    const navigation = node("div", "", "actions");
    navigation.setAttribute("role", "group");
    navigation.setAttribute("aria-label", "Worker details views");
    const detail = node("section");
    detail.setAttribute("aria-label", "Live worker details");
    for (const label of labels) {
      const button = action(label, () => {
        selectedView = label;
        render();
      });
      navigation.append(button);
    }
    const controls = node("div", "", "actions");
    const replacement = node("div", "", "form-grid");
    const alias = node("input");
    alias.maxLength = 48;
    alias.value = row.label;
    const form = node("form", "", "form-grid");
    form.append(ask("Device alias", alias), node("button", "Save alias"));
    form.onsubmit = (event) => {
      event.preventDefault();
      change("rename", row.id, {name: alias.value.trim()});
    };
    const duration = node("select");
    const duty = node("input");
    duty.type = "number";
    duty.min = 10;
    duty.max = 100;
    duty.required = true;
    const edit = node("form", "", "form-grid");
    const limits = row.offered_policy || row;
    durationChoices(duration, sessionChoices, row.max_session_seconds, limits.seconds);
    duty.value = limits.duty;
    edit.append(ask("Maximum compute session", duration), ask("Maximum scheduling target (%)", duty),
      node("button", "Update session policy", "primary"));
    const warning = node("p");
    warning.setAttribute("role", "status");
    edit.append(warning);
    edit.onsubmit = (event) => {
      event.preventDefault();
      change("policy", row.id, {duty: Number(duty.value), seconds: Number(duration.value)});
    };
    const liveTime = node("p");
    function renderClock() {
      const current = snapshot.devices.find((item) => item.id === selectedId);
      if (!current) return;
      const age = Math.max(0, (Date.now() - snapshot.updated_at * 1000) / 1000);
      const reachable = current.audience === "local" || snapshot.remote_ready;
      const left = current.session_remaining == null || age > 12 ? null : current.session_remaining - age;
      const gateway = snapshot.internet_pilot?.remaining_seconds;
      const adjusted = Number.isFinite(gateway) ? Math.max(0, gateway - age) : null;
      const gateways = current.audience === "peer" && reachable && adjusted != null && age <= 12
        ? " · Gateway remaining " + countdown(adjusted) : "";
      liveTime.textContent = "Session remaining " + countdown(left) + gateways;
      const message = gateways && Number(duration.value) > adjusted
        ? "This compute limit exceeds the remaining gateway window." : "";
      if (warning.textContent !== message) warning.textContent = message;
      live.dataset.connected = String(current.connected && reachable && age <= 12);
      live.textContent = current.connection_state + (age > 12 ? " · Live data stale" : "") +
        " · Last updated " + recordedAt(snapshot.updated_at);
    }
    function render() {
      const current = snapshot.devices.find((item) => item.id === selectedId);
      if (!current) return;
      title.textContent = current.label;
      for (const button of navigation.children) {
        button.setAttribute("aria-pressed", String(button.textContent === selectedView));
      }
      deviceDetails(detail, current, snapshot, selectedView);
      edit.hidden = selectedView !== "Session" || current.status !== "approved" || !snapshot.monitoring_version;
      form.hidden = selectedView !== "Overview";
      const routeOrigin = current.audience === "local" ? snapshot.local_origin : snapshot.remote_origin;
      if (sharedOrigin && (routeOrigin !== sharedOrigin || current.status !== "issued")) {
        replacement.replaceChildren();
        sharedOrigin = null;
      }
      updateButton(controls, "pause", current.founder_paused ? "Request resume" : "Pause worker",
        () => change("pause_device", current.id, {paused: !current.founder_paused}), current.status !== "approved");
      updateButton(controls, "disconnect", "Disconnect worker", () => change("disconnect", current.id),
        !current.connected || !snapshot.monitoring_version);
      updateButton(controls, "renew", "Renew authorization", () => change("renew", current.id), !current.renewable);
      updateButton(controls, "revoke", "Revoke access", () => {
        if (confirm("Revoke this enrollment and disconnect the device?")) change("revoke", current.id);
      }, !["pending", "approved"].includes(current.status) && !current.renewable);
      updateButton(controls, "export", "Export device JSON", () => studioAction(() => exportConnectReport(current.id)),
        !snapshot.monitoring_version);
      const slotOwner = snapshot.slots.find((slot) => slot.node === current.node)?.owner_id;
      if ((!slotOwner || slotOwner === current.id) && (current.audience === "local" || snapshot.remote_ready) && current.reinvite_eligible) {
        updateButton(controls, "reinvite", "Re-invite on current route", () => {
          if (!confirm(`Re-invite ${current.label}? Any existing access ends and the participant must request approval again.`)) return;
          return studioAction(async () => {
            const {link} = await api("/api/connect/reinvite", {id: current.id});
            sharedOrigin = new URL(link).origin;
            const field = node("input");
            field.readOnly = true;
            field.value = link;
            replacement.replaceChildren(ask("Replacement invitation · expires in 5 minutes", field),
              action("Copy invitation link", () => studioAction(() => navigator.clipboard.writeText(link))));
            await refreshDevices(true);
          });
        });
      } else controls.querySelector('[data-control="reinvite"]')?.remove();
      renderClock();
    }
    duration.addEventListener("change", renderClock);
    dialog.replaceChildren(titleRow, live, liveTime, navigation, detail, edit, form, controls, replacement);
    dialog.showModal();
    render();
    const timer = setInterval(() => {
      if (!dialog.open || !dialog.isConnected) clearInterval(timer);
      else renderClock();
    }, 1000);
    dialog.onclose = () => {
      clearInterval(timer);
      list.querySelector('[data-device="' + selectedId + '"]')?.focus();
    };
    renderDetail = render;
    studioAction(() => refreshDevices());
  }
  let renderDetail;
  async function refreshDevices(force = false) {
    if (refreshing || document.hidden) return;
    refreshing = true;
    try {
      snapshot = await api("/api/connect" + (dialog.open ? "?device=" + selectedId : ""));
      snapshot.updated_at ??= Date.now() / 1000;
      if (!root.isConnected) return;
      exportRun.disabled = !snapshot.monitoring_version;
      summary.textContent = snapshot.enabled
        ? snapshot.round + " / " + snapshot.rounds + " rounds committed" +
          (snapshot.training_complete ? " · Training complete" : "") +
          (snapshot.internet_pilot ? " · " + pilotMessage(snapshot.internet_pilot) : "")
        : "Start Studio with a Connect run to view workers.";
      if (dialog.open) return renderDetail();
      if (!force && list.contains(document.activeElement)) return;
      list.replaceChildren();
      for (const row of (snapshot.devices || []).filter((item) => item.device_id)) {
        const state = row.route_retired && row.status === "revoked" ? "Previous route retired" : row.connection_state;
        const item = card(row.label, state, sharedBackend(row));
        item.append(node("p", (row.contribution.samples ?? 0).toLocaleString() + " committed " +
          sharedUnit(snapshot) + " · " +
          (row.contribution.accepted ?? 0) + " accepted updates"));
        const button = action("View device details", () => show(row));
        button.dataset.device = row.id;
        item.append(button);
        list.append(item);
      }
      if (!list.children.length) list.append(card("Registered devices", "No enrolled devices", "Create an invitation from Connect."));
    } finally {
      refreshing = false;
    }
  }
  await refreshDevices();
  return refreshDevices;
}

function deviceDetails(target, row, snapshot, view) {
  const hardware = row.hardware || {};
  const work = row.contribution;
  const browser = row.mode === "browser";
  const backend = sharedBackend(row);
  const latest = work.latest_accepted;
  const yesNo = (value) => value == null ? "Unavailable" : value ? "Supported" : "Unavailable";
  const reachability = row.connected ? "Reachable at last worker heartbeat" :
    row.audience === "peer" && !snapshot.remote_ready ? "Gateway unavailable" : "Unconfirmed while worker is offline";
  const fieldsByView = {
    Overview: {"Device ID": row.device_id, Workload: backend, "Worker status": row.connection_state,
      Coordinator: reachability, "Assigned round": work.assigned_round, "Latest accepted assignment": latest
        ? "Round " + latest.round + ", slot " + (latest.slot + 1) + ", attempt " + latest.attempt : null,
      "Latest reported compute (ms)": latest ? numberText(latest.compute_ms) : null,
      "Assigned model version": latest?.model_version,
      "Training status": snapshot.training_complete ? "Training complete" : snapshot.paused ? "Training paused" :
        snapshot.round + " / " + snapshot.rounds + " rounds committed"},
    Hardware: {"Telemetry source": hardware.source, "Last telemetry update": recordedAt(row.telemetry_at),
      "Measurement freshness": !row.hardware ? "Unavailable" : row.telemetry_stale ? "Stale · last reported values" : "Current",
      "Logical processors": hardware.logical_cpus, "Estimated device memory (GiB)": hardware.estimated_memory_gib,
      "Web Worker": yesNo(hardware.web_worker), "WebGPU": yesNo(hardware.webgpu),
      "WebGPU adapter": [hardware.webgpu_vendor, hardware.webgpu_architecture].filter(Boolean).join(" / ") || null,
      "Fallback WebGPU adapter": hardware.webgpu_fallback == null ? null : hardware.webgpu_fallback ? "Yes" : "No",
      "WebGPU timestamp queries": yesNo(hardware.webgpu_timestamps), "WebGPU storage binding (bytes)": hardware.webgpu_max_binding_bytes,
      ...(browser ? {} : {"Native CPU model": hardware.cpu_model, "Native GPU model": hardware.gpu_model,
        "System RAM (MiB)": hardware.ram_total_mib, "Available system RAM (MiB)": hardware.ram_available_mib}),
      "CPU utilization (%)": hardware.cpu_percent, "GPU utilization (%)": hardware.gpu_percent,
      "Device-wide VRAM in use (MiB)": hardware.vram_used_mib, "GPU temperature (°C)": hardware.gpu_temperature_c},
    Session: {"Session state": row.connected ? "Active" : row.connection_state,
      "Invitation expiry": recordedAt(row.expires), "Worker authorization expiry": recordedAt(row.enrolled_until),
      "Approved maximum compute session": durationLabel(row.seconds), "Approved scheduling target": row.duty + "%",
      "Selected participant session": row.session_seconds == null ? null : durationLabel(row.session_seconds),
      "Current scheduling target": row.session_duty == null ? null : row.session_duty + "%",
      "Session elapsed": countdown(row.uptime_seconds), "Last session ended": row.session_reason,
      "Global round limit": snapshot.rounds, "Policy version": row.policy_version,
      "Awaiting participant consent": row.offered_policy ? durationLabel(row.offered_policy.seconds) +
        " at " + row.offered_policy.duty + "%" : "No policy increase pending"},
    Contribution: {"Accepted updates": work.accepted, "Committed updates": work.committed,
      "Pending accepted updates": snapshot.monitoring_version ? work.pending : null,
      "Previously accepted, uncommitted updates": work.uncommitted_previous,
      [snapshot.unit === "tokens" ? "Committed valid tokens" : "Committed samples"]: work.samples,
      "Assigned jobs": work.assigned, "Rejected submissions": row.rejected,
      "Duplicate receipts": row.duplicates, "Reported compute (ms)": numberText(work.compute_ms),
      "Reported transfer (ms)": work.transfer_ms == null ? null : numberText(work.transfer_ms),
      "Reported serialization (ms)": work.serialize_ms == null ? null : numberText(work.serialize_ms),
      "Compute throughput": work.compute_ms_reported > 0
        ? `${numberText(work.samples * 1000 / work.compute_ms_reported)} ${sharedUnit(snapshot)}/s` : null},
    "Connection Details": {Coordinator: reachability, "Last heartbeat": recordedAt(row.last_heartbeat),
      "Reported request latency (ms)": hardware.rtt_ms == null ? null : hardware.rtt_ms + (row.telemetry_stale ? " · stale" : ""),
      "Uploaded payload bytes": row.upload, "Downloaded payload bytes": row.download, "Connection error": row.connection_error},
  };
  const info = node("dl");
  fields(info, fieldsByView[view]);
  target.replaceChildren(info);
  if (view === "Hardware" && browser) target.append(node("p", "Shared training runs on the browser CPU. The experimental WebGPU comparison uses a separate FP32 fixture."));
  if (view === "Contribution") {
    const points = work.history || [];
    cardGrid(target, chart("Committed " + sharedUnit(snapshot) + " by round", points.map((point) => point.samples), sharedUnit(snapshot),
      points.map((point) => point.round), "Round"),
    chart("Accepted updates by round", points.map((point) => point.accepted), "updates", points.map((point) => point.round), "Round"));
  }
  if (view === "Session" || view === "Connection Details") {
    const events = view === "Session"
      ? (row.sessions || []).slice(-5).map((item) => recordedAt(item.started) + " · " + durationLabel(item.seconds) +
        " at " + item.duty + "% · " + (item.reason || "Active"))
      : (row.events || []).slice(-8).map((item) => recordedAt(item.recorded) + " · " + item.event);
    const list = node("ul");
    list.append(...events.reverse().map((event) => node("li", event)));
    target.append(node("h3", view === "Session" ? "Recent sessions" : "Recent connection events"),
      events.length ? list : node("p", "No recorded history."));
    if (view === "Connection Details") {
      const latency = row.latency || [];
      target.append(chart("Reported request latency", latency.map((item) => item.rtt_ms),
        "ms", latency.map((item) => item.recorded * 1000), "Local time", clockTime));
    }
  }
}

function sharedWorkload(run) {
  return run.workload === "causal_decoder_fp32" ? "Debug Transformer" : "Linear regression (FP64)";
}

function sharedUnit(run) {
  return run.unit === "tokens" ? "valid tokens" : "samples";
}

function sharedBackend(row) {
  if (row.workload !== "causal_decoder_fp32") {
    return row.mode === "browser" ? "Browser CPU · FP64 linear regression" : "Windows CPU · FP64 linear regression";
  }
  const label = {browser_cpu: "Browser CPU", torch_cpu: "PyTorch CPU", torch_cuda: "PyTorch CUDA"}[row.backend];
  return label ? `${label} · Debug Transformer` : "Debug Transformer";
}

let localBrowserInvite;

function sharedRunForm(target) {
  if (target.querySelector("form")) return;
  const panel = card("Shared training", "Open a loopback coordinator");
  const form = node("form");
  const name = node("input");
  name.required = true;
  name.maxLength = 48;
  const rounds = node("input");
  rounds.type = "number";
  rounds.min = 1;
  rounds.max = 120;
  rounds.value = 5;
  rounds.required = true;
  const workload = node("select");
  workload.append(new Option("Debug Transformer · pinned corpus and tokenizer", "causal_decoder_fp32"),
    new Option("Linear FP64", "linear_fp64"));
  const gated = new Option("705K ARJUN · original pooled FP32 gate failed", "gated");
  gated.disabled = true;
  workload.append(gated);
  const scheduling = node("select");
  scheduling.append(new Option("Dynamic · one or two participants", "dynamic"), new Option("Fixed slots", "fixed"));
  const operation = node("select");
  operation.append(new Option("Create new run", "create"), new Option("Resume existing run", "resume"));
  const start = node("button", "Open local coordinator", "primary");
  start.type = "submit";
  form.append(ask("Shared run name", name), ask("Operation", operation), ask("Verified workload", workload),
    ask("Shared optimizer steps", rounds), ask("Shared scheduling", scheduling),
    node("p", "Enter the original workload, step limit and scheduler when resuming."), start);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    studioAction(async () => {
      start.disabled = true;
      try {
        await api("/api/connect/open_local_run", {run: name.value.trim(), rounds: Number(rounds.value),
          workload: workload.value, dynamic: scheduling.value === "dynamic", resume: operation.value === "resume"});
        sharedTrainingControls(target, await api("/api/connect"));
      } finally {
        start.disabled = false;
      }
    });
  });
  panel.append(form);
  target.replaceChildren(panel);
}

function sharedTrainingControls(target, run) {
  if (!run.enabled) {
    localBrowserInvite = null;
    sharedRunForm(target);
    return;
  }
  const latest = run.history.at(-1);
  const panel = card("Shared training", sharedWorkload(run),
    `${run.round} / ${run.rounds} committed optimizer steps`);
  const info = node("dl");
  const localDevices = run.devices.filter((device) => device.audience === "local" &&
    run.slots.some((slot) => slot.owner_id === device.id));
  const localOwner = localDevices.find((device) => device.connected) || localDevices[0];
  const freeSlot = run.slots.find((slot) => !slot.owner_id);
  fields(info, {
    "Checkpoint SHA-256": run.checkpoint,
    "Dataset fingerprint": run.model_identity?.dataset_fingerprint,
    "Tokenizer fingerprint": run.model_identity?.tokenizer_fingerprint,
    "Training loss": latest ? numberText(latest.loss) : null,
    "Validation loss": latest?.validation_loss == null ? null : numberText(latest.validation_loss),
    "Available shared presets": "Linear FP64 and Debug Transformer via the Connect launcher",
    "705K ARJUN": "Unavailable for shared training while the original pooled FP32 gate is failed",
  });
  const inspect = node("details");
  inspect.open = Boolean(target.querySelector("details")?.open);
  inspect.append(node("summary", "Inspect shared checkpoint and artifacts"), info);
  const actions = node("div", "", "actions");
  const pause = action(run.paused ? "Resume shared scheduling" : "Pause shared scheduling", () => studioAction(async () => {
    await api("/api/connect/pause_run", {paused: !run.paused});
    sharedTrainingControls(target, await api("/api/connect"));
  }));
  pause.disabled = run.training_complete;
  actions.append(pause, action("Open Connect", () => {
    tab = "Connect";
    return studioAction(renderStudio);
  }));
  if (run.studio_managed) actions.append(action("Close local coordinator", () => {
    if (!confirm("Pause this shared run and disconnect its workers? The ledger and checkpoints will be kept.")) return;
    return studioAction(async () => {
      await api("/api/connect/close_local_run", {confirm: true});
      sharedTrainingControls(target, await api("/api/connect"));
    });
  }));
  const localWorker = node("div", "", "actions");
  if (localBrowserInvite?.id !== localOwner?.id || localOwner?.status !== "issued") localBrowserInvite = null;
  const workerLink = localBrowserInvite?.link || (localOwner?.status === "approved" && localOwner.mode === "browser"
    && !localOwner.connected ? run.local_origin : null);
  if (!run.training_complete && workerLink) {
    const link = node("a", "Open local browser worker");
    link.href = workerLink;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    localWorker.append(link);
  } else if (!run.training_complete && !localOwner && freeSlot) {
    const prepare = action("Prepare local browser worker", () => studioAction(async () => {
      prepare.disabled = true;
      try {
        localBrowserInvite = await api("/api/connect/create", {node: freeSlot.node, label: "Coordinator browser",
          mode: "browser", audience: "local", workload: run.workload, expires: 300, duty: 25,
          seconds: Math.min(120, run.session_limits.browser)});
        sharedTrainingControls(target, await api("/api/connect"));
      } finally {
        prepare.disabled = run.health !== "Ready";
      }
    }));
    prepare.disabled = run.health !== "Ready";
    localWorker.append(prepare);
  }
  if (!run.training_complete && !localOwner?.connected) {
    const message = run.health !== "Ready" ? run.health : localOwner?.status === "pending"
      ? "Approve the local device in Connect, then consent in the worker tab."
      : localOwner && !workerLink ? "Manage the existing local slot in Connect."
      : !freeSlot && !workerLink ? "Both worker slots are reserved. Review slots in Connect."
      : "The browser worker starts after approval and compute consent in its own tab.";
    localWorker.append(node("p", message));
  }
  panel.append(node("p", localOwner?.connected ? "Coordinator plus local compute worker" : "Coordinator only"),
    actions, localWorker, inspect);
  target.replaceChildren(panel);
}

function networkDashboard(target, shared, local) {
  target.replaceChildren();
  const now = Date.now();
  const previous = liveResources.at(-1);
  const connected = shared.devices?.filter((row) => row.connected).length;
  const resources = local.resources;
  const traffic = previous && shared.bytes >= previous.bytes && now > previous.time
    ? (shared.bytes - previous.bytes) * 1000 / (now - previous.time) : null;
  liveResources.push({time: now, bytes: shared.bytes, traffic, connected, ...resources});
  if (liveResources.length > 48) liveResources.shift();
  const times = liveResources.map((item) => item.time);
  const history = shared.history || [];
  const rounds = history.map((item) => item.round);
  const rates = history.map((item, index) => {
    const prior = history[index - 1];
    return prior?.committed && item.committed > prior.committed ? item.count / (item.committed - prior.committed) : null;
  });
  const liveChart = (title, field, unit) => chart(title, liveResources.map(field), unit, times, "Local time", clockTime);
  target.append(node("h2", "Gateway and workstation telemetry"));
  if (shared.enabled) cardGrid(target,
    card("Coordinator", shared.coordinator, `Leadership epoch ${shared.epoch}`),
    card("Remote route", shared.remote_ready ? "Ready" : "Unavailable",
      shared.internet_pilot?.tunnel_rss_mib == null ? shared.internet_pilot?.message
        : `${numberText(shared.internet_pilot.tunnel_rss_mib)} MiB tunnel process RSS`),
    card("Connect traffic", `${shared.bytes.toLocaleString()} B`, "Application payload"));
  cardGrid(target, chart("Shared training loss", history.map((item) => item.loss), "loss", rounds, "Committed round"),
    ...(shared.unit === "tokens" ? [chart("Validation loss", history.map((item) => item.validation_loss), "loss", rounds,
      "Committed round"), chart("Coordinator update time", history.map((item) => item.coordinator_ms), "ms", rounds,
      "Committed round")] : []),
    chart(shared.unit === "tokens" ? "Valid tokens per second" : "Samples per second",
      rates, sharedUnit(shared) + "/s", rounds, "Committed round"),
    liveChart("Connected workers", (item) => item.connected, "workers"),
    liveChart("CPU utilization", (item) => item.cpu_percent, "%"),
    liveChart("GPU utilization", (item) => item.gpu?.utilization_percent, "%"),
    liveChart("RAM in use", (item) => item.ram_total_mib - item.ram_available_mib, "MiB"),
    liveChart("VRAM in use", (item) => item.gpu?.vram_used_mb, "MiB"),
    liveChart("Network throughput", (item) => item.traffic, "payload bytes/s"));
}
async function renderStudio() {
  clearInterval(refresh);
  const selected = tab;
  const render = ++studioRender;
  $("studio-heading").textContent = selected === "Tokenizer" ? "Tokenizer Lab" : selected;
  $("studio-actions").hidden = true;
  for (const button of $("studio-nav").querySelectorAll("button")) {
    if (button.dataset.tab === selected) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  const content = node("div");
  $("studio-content").replaceChildren(content);
  let poll;
  if (selected === "Overview" || selected === "Training") {
    let shared;
    if (selected === "Training") {
      shared = node("section");
      content.append(shared);
      sharedTrainingControls(shared, await api("/api/connect"));
      trainingForm(content);
    }
    await telemetryPanel(content, selected);
    poll = async () => {
      if (shared?.isConnected && !shared.contains(document.activeElement)) {
        sharedTrainingControls(shared, await api("/api/connect"));
      }
      await telemetryPanel(content, selected);
    };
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
  } else if (selected === "Network") {
    const network = node("section");
    content.append(network);
    const topology = await api("/api/cluster");
    if (topology.cluster) {
      for (const [title, hosts] of [["Worker topology", false], ["Host management", true]]) {
        const section = node("details", "", "card");
        section.append(node("summary", title));
        workerPanel(section, topology, hosts);
        content.append(section);
      }
    }
    poll = async () => {
      const [shared, local] = await Promise.all([api("/api/connect"), api("/api/studio")]);
      if (network.isConnected) networkDashboard(network, shared, local);
    };
    await poll();
  } else if (selected === "Devices") {
    poll = await devicesPanel(content, content);
  } else if (selected === "Connect") {
    poll = await connectPanel(content);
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
  if (poll && render === studioRender && !$("studio-view").hidden) {
    let polling = false;
    refresh = setInterval(async () => {
      if (polling || render !== studioRender) return;
      polling = true;
      try { await studioAction(poll); } finally { polling = false; }
    }, 3000);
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
  else { studioRender++; clearInterval(refresh); }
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

theme(localStorage.getItem("rudra-theme") === "dark" ? "dark" : "light");
function toggleStudioMenu(open) {
  $("studio-nav").hidden = !open;
  $("studio-menu").setAttribute("aria-expanded", String(open));
  $("studio-menu").textContent = open ? "Hide navigation" : "Show navigation";
  $("studio-view").classList.toggle("menu-collapsed", !open);
}
toggleStudioMenu(!compact.matches);
compact.addEventListener("change", (event) => toggleStudioMenu(!event.matches));
$("studio-menu").addEventListener("click", () => toggleStudioMenu($("studio-nav").hidden));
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
for (const id of ["models", "context-mode"]) themeSelect($(id));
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
  if (compact.matches) toggleStudioMenu(false);
  status("studio-status", "");
  studioAction(renderStudio);
});
api("/api/session").then((session) => { csrf = session.csrf; return enter(); }).catch(() => {});
api("/api/bootstrap").then((result) => { $("bootstrap").hidden = !result.available; }).catch(() => {});

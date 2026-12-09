import {checksum, hex} from "./compute.js";
import {themeSelect} from "./dropdown.js";
import {describeGPU} from "./webgpu.js";
import {capability, decoderTask, trainDecoder} from "./tensor-client.js";

const $ = (id) => document.getElementById(id);
function theme(value) {
  document.documentElement.dataset.theme = value;
  localStorage.setItem("rudra-theme", value);
  $("theme").textContent = value === "dark" ? "Light mode" : "Dark mode";
}
theme(localStorage.getItem("rudra-theme") === "dark" ? "dark" : "light");
$("theme").addEventListener("click", () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
const random = () => hex(crypto.getRandomValues(new Uint8Array(32)));
const secretPattern = /^[a-f0-9]{64}$/;
const storageKey = "rudra-connect-enrollment-v1";
const jobFields = ["round", "epoch", "version", "slot", "attempt"];
const invitationURL = new URLSearchParams(location.hash.slice(1));
let invitation = invitationURL.get("invite");
if (location.hash) history.replaceState(null, "", location.pathname);
window.addEventListener("hashchange", () => {
  const replacement = new URLSearchParams(location.hash.slice(1)).get("invite");
  if (secretPattern.test(replacement)) location.reload();
});
let token = invitation ? "" : sessionStorage.getItem(storageKey) || localStorage.getItem(storageKey) || "";
let device;
let participation;
let gpuExperiment;
let approvalTimer;
let codeTimer;
let stopRequest;
let completed = false;
let founderPaused = false;
let resumable = false;
let checkingProgress = false;
let gatewayDeadline;
let gatewayWarning = false;
let monitoringVersion;
let workload;
let unit = "samples";
let browserTelemetry = {web_worker: typeof Worker === "function"};
const syncDuration = themeSelect($("seconds"));
const ordinarySessionLimit = 240;

function status(message) {
  $("status").textContent = message;
}

async function api(route, {body, credential = token, signal, binary = false, keepalive = false,
  mime = "application/json"} = {}) {
  const deadline = AbortSignal.timeout(binary ? 35000 : 4500);
  const request = {credentials: "omit", cache: "no-store", redirect: "error", referrerPolicy: "no-referrer",
    signal: signal ? AbortSignal.any([signal, deadline]) : deadline, keepalive};
  if (body !== undefined) {
    request.method = "POST";
    request.headers = {"Content-Type": mime};
    if (credential) request.headers.Authorization = "Bearer " + credential;
    request.body = mime === "application/json" ? JSON.stringify(body) : body;
  }
  let response;
  try {
    response = await fetch("/api/v1/" + route, request);
  } catch (error) {
    if (signal?.aborted) throw error;
    const unavailable = new Error("Network or coordinator unavailable.", {cause: error});
    unavailable.network = true;
    throw unavailable;
  }
  if (!response.ok) {
    const details = await response.json().catch(() => ({}));
    const error = new Error(details.error || "Connect request failed.");
    error.status = response.status;
    error.code = details.code;
    throw error;
  }
  return binary ? response.arrayBuffer() : response.json();
}

function startWorker() {
  const worker = new Worker("/compute.js", {type: "module"});
  let cancel;
  return {
    run: (message) => new Promise((resolve, reject) => {
      cancel = reject;
      worker.onmessage = ({data}) => {
        cancel = null;
        if (data.error) reject(new Error(data.error));
        else resolve(data);
      };
      worker.onerror = () => reject(new Error("The browser compute worker failed."));
      worker.postMessage(message);
    }),
    stop: () => {
      worker.terminate();
      cancel?.(new DOMException("Compute stopped", "AbortError"));
      cancel = null;
    },
  };
}

function wait(milliseconds, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason);
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, milliseconds);
    signal.addEventListener("abort", abort, {once: true});
  });
}

function updateDuty() {
  $("duty-value").textContent = $("duty").value + "%";
}

function updateDuration() {
  $("extended").hidden = Number($("seconds").value) <= ordinarySessionLimit;
  $("extended-consent").checked = false;
  updateGateway();
}

function durationText(seconds) {
  return seconds % 60 ? seconds + " seconds" : seconds / 60 + (seconds === 60 ? " minute" : " minutes");
}

function applyPolicy(current) {
  const changed = current.policy_version !== device?.policy_version ||
    Boolean(current.offered_policy) !== Boolean(device?.offered_policy);
  device = {...device, ...current};
  if (changed) $("policy-consent").checked = false;
  const offer = device.offered_policy;
  $("policy-offer").hidden = !offer;
  $("policy-offer-text").textContent = offer ? "I approve the proposed maximum of " + durationText(offer.seconds) +
    " per session at a " + offer.duty + "% scheduling target." : "";
  $("authorization-expiry").textContent = device.enrolled_until
    ? new Date(device.enrolled_until * 1000).toLocaleString() : "Unavailable";
  $("session-policy").textContent = "Current maximum " + durationText(device.seconds) +
    " per compute session at up to " + device.duty + "%. Starting a session requires your consent.";
  if (!participation && (changed || !$("seconds").options.length)) updatePolicyChoices(!$("seconds").options.length);
}

function updatePolicyChoices(initial = false) {
  const limits = ($("policy-consent").checked && device.offered_policy) || device;
  const prior = Number($("seconds").value);
  const choices = [...new Set([30, 60, 120, 240, 300, 600, 900, 1200, 1800, 3600, limits.seconds])]
    .filter((seconds) => seconds <= limits.seconds).sort((a, b) => a - b);
  $("duty").max = limits.duty;
  if (initial) $("duty").value = limits.duty;
  $("seconds").replaceChildren(...choices.map((seconds) => new Option(durationText(seconds), seconds)));
  $("seconds").value = initial ? limits.seconds : choices.includes(prior) ? prior : limits.seconds;
  syncDuration();
  updateDuration();
  updateDuty();
}

function setGateway(seconds) {
  if (Number.isFinite(seconds)) gatewayDeadline = performance.now() + seconds * 1000;
  updateGateway();
}

function updateGateway() {
  if (gatewayDeadline === undefined) return;
  const remaining = Math.max(0, Math.ceil((gatewayDeadline - performance.now()) / 1000));
  $("gateway-remaining").textContent = remaining ? clock(remaining) : "Time limit reached";
  const exceeds = remaining < (participation
    ? Math.ceil((participation.deadline - performance.now()) / 1000) : Number($("seconds").value));
  if (exceeds !== gatewayWarning) {
    gatewayWarning = exceeds;
    $("gateway-warning").hidden = !exceeds;
    $("gateway-warning").textContent = exceeds ? "This compute session exceeds the remaining gateway window. " +
      "The temporary gateway will stop first." : "";
  }
}

function setControls(running) {
  $("start").disabled = running || completed || founderPaused;
  $("start").textContent = resumable ? "Resume" : "Connect";
  $("pause").disabled = !running;
  $("disconnect").disabled = !(running || resumable);
  for (const id of ["duty", "seconds", "consent", "extended-consent", "policy-consent"]) $(id).disabled = running || completed;
  $("gpu-test").disabled = running || Boolean(gpuExperiment);
}

function clock(seconds) {
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function updateClock(active, ended = false) {
  const now = performance.now();
  const elapsed = Math.min(active.seconds, Math.floor((now - active.started) / 1000));
  $("elapsed").textContent = clock(elapsed);
  $("remaining").textContent = ended ? "0:00" : clock(Math.max(0, Math.ceil((active.deadline - now) / 1000)));
}

function renderGraph(id, history, field, format) {
  const graph = $(id);
  if (!history.length) {
    const empty = document.createElement("p");
    empty.textContent = "Waiting for accepted work.";
    graph.replaceChildren(empty);
    return;
  }
  const peak = Math.max(1e-6, ...history.map((point) => point[field]));
  graph.setAttribute("role", "img");
  graph.setAttribute("aria-label", history.map((point) => `Round ${point.round}: ${format(point[field])}`).join(". "));
  graph.replaceChildren(...history.map((point) => {
    const bar = document.createElement("i");
    bar.style.setProperty("--bar-height", `${100 * point[field] / peak}%`);
    bar.title = `Round ${point.round} · ${format(point[field])}`;
    return bar;
  }));
}

function renderProgress(progress) {
  if (!progress) return;
  completed = progress.round === progress.rounds;
  founderPaused = progress.device_paused;
  const {contribution: total} = progress;
  $("round").textContent = `${progress.round} / ${progress.rounds} committed`;
  $("committed-samples").textContent = total.samples.toLocaleString();
  $("accepted-updates").textContent = total.accepted.toLocaleString();
  $("committed-updates").textContent = total.committed_assignments.toLocaleString();
  $("pending-updates").textContent = (total.pending ?? 0).toLocaleString();
  $("completed-assignments").textContent = total.completed_assignments.toLocaleString();
  $("compute-total").textContent = `${total.compute_ms.toFixed(2)} ms`;
  renderGraph("sample-history", total.history, "samples", (value) => `${value.toLocaleString()} ${unit}`);
  renderGraph("compute-history", total.history, "compute_ms", (value) => `${value.toFixed(2)} ms`);
  setControls(Boolean(participation));
}

async function refreshProgress() {
  if (!device?.progress || participation || document.hidden || checkingProgress) return;
  checkingProgress = true;
  const sent = performance.now();
  try {
    const current = await api("device", {body: {}});
    if (participation) return;
    const wasPaused = founderPaused;
    applyPolicy(current);
    setGateway(current.gateway_remaining);
    renderProgress(current.progress);
    $("connection").textContent = "Reachable · compute stopped";
    $("latency").textContent = `${Math.round(performance.now() - sent)} ms`;
    if (completed) status("Training complete. The coordinator committed all rounds.");
    else if (founderPaused) status("Computation paused by the founder for this device.");
    else if (wasPaused || current.progress?.device_state === "Resume requested") {
      resumable = true;
      setControls(false);
      status("The founder requested that you resume. Select Resume to contribute.");
    }
  } catch (error) {
    if (!participation) showError(error);
  } finally {
    checkingProgress = false;
  }
}

function stop(message, resume, reason = "disconnect") {
  const active = participation;
  participation = null;
  resumable = resume;
  if (active) {
    clearTimeout(active.timer);
    clearInterval(active.clock);
    updateClock(active, true);
    active.abort.abort();
    active.worker.stop();
    const payload = reason === "expired" ? {expired: true} : reason === "paused" ? {paused: true} :
      reason === "network" ? {connection_lost: true} : {};
    stopRequest = api("worker/stop", {body: {nonce: active.nonce, payload}, keepalive: true}).catch(() => {});
  }
  $("connection").textContent = reason === "network" ? "Unavailable · retry needed" : "Compute stopped";
  if (reason === "network") $("latency").textContent = "Unavailable";
  setControls(false);
  $("policy-consent").checked = false;
  if (device?.mode === "browser") updatePolicyChoices();
  if (message) status(message);
}

async function run() {
  const seconds = Number($("seconds").value);
  const duty = Number($("duty").value);
  if (!$("consent").checked) return status("Confirm compute consent before connecting.");
  const extended = seconds > ordinarySessionLimit;
  if (extended && !$("extended-consent").checked) return status("Confirm consent for the selected longer session.");
  if (document.hidden || gpuExperiment) return status("Keep this page visible and finish any WebGPU check first.");
  if (!$("seconds").reportValidity()) return;
  if (participation || completed || founderPaused) return;
  const abort = new AbortController();
  const started = performance.now();
  const active = {nonce: random(), abort, worker: startWorker(), started, seconds, deadline: started + seconds * 1000};
  participation = active;
  resumable = false;
  setControls(true);
  status("Connecting to the persistent coordinator…");
  $("connection").textContent = "Connecting";
  const expire = () => {
    $("extended-consent").checked = false;
    stop("Session time limit reached. Select Resume to start another session with this approval.", true, "expired");
  };
  active.timer = setTimeout(expire, seconds * 1000);
  active.clock = setInterval(() => updateClock(active), 250);
  updateClock(active);
  const call = (operation, payload = {}) => api("worker/" + operation, {
    body: {nonce: active.nonce, payload}, signal: abort.signal,
  });
  try {
    await stopRequest;
    abort.signal.throwIfAborted();
    const threads = browserTelemetry.logical_cpus;
    const telemetry = monitoringVersion ? {...browserTelemetry} : threads ? {logical_cpus: threads} : {};
    const sent = performance.now();
    const transformer = workload === decoderTask;
    const registration = await call("start", {mode: "browser", workload, consent: true,
      ...(transformer ? {capability} : {}),
      seconds, duty, telemetry, ...(extended ? {extended_consent: true} : {}),
      ...(device.policy_version === undefined ? {} : {policy_version: device.policy_version}),
      ...($("policy-consent").checked ? {policy_consent: true} : {})});
    setGateway(registration.gateway_remaining);
    const report = {...telemetry, rtt_ms: Math.round(performance.now() - sent)};
    if (transformer ? registration.decoder?.wire !== capability.wire : registration.config?.task !== "linear_fp64") {
      throw new Error("The workload is incompatible with this browser.");
    }
    status("Connected. Waiting for an assigned batch.");
    $("connection").textContent = "Connected";
    $("latency").textContent = `${report.rtt_ms} ms`;
    let lastReport = 0;
    let pendingRound = 0;
    const reportProgress = async () => {
      const sent = performance.now();
      const info = await call("status", monitoringVersion ? {...report, ...browserTelemetry} : report);
      setGateway(info.gateway_remaining);
      if (info.policy) applyPolicy(info.policy);
      report.rtt_ms = Math.round(performance.now() - sent);
      $("latency").textContent = `${report.rtt_ms} ms`;
      if (Number.isFinite(info.session_remaining)) {
        active.deadline = Math.min(active.deadline, performance.now() + info.session_remaining * 1000);
        clearTimeout(active.timer);
        active.timer = setTimeout(expire, Math.max(0, active.deadline - performance.now()));
      }
      lastReport = performance.now();
      renderProgress(info);
      if (pendingRound && info.round >= pendingRound) {
        $("receipt").textContent = `Round ${pendingRound} committed by the coordinator.`;
        pendingRound = 0;
      }
      if (!completed) {
        if (info.paused) status("Shared training is paused. Waiting for the coordinator to resume scheduling.");
        else if (info.health !== "Ready") status(`Coordinator is waiting · ${info.health}`);
        else status("Connected. Waiting for an assigned batch.");
      }
    };
    while (!abort.signal.aborted) {
      if (performance.now() - lastReport > 2000 || lastReport === 0) await reportProgress();
      if (completed) {
        stop("Training complete. The coordinator committed all rounds.", false);
        return;
      }
      const {job, finished} = await call("claim");
      if (finished) {
        await reportProgress();
        stop("Training complete. The coordinator committed all rounds.", false);
        return;
      }
      if (!job) {
        await wait(350, abort.signal);
        continue;
      }
      status(`Computing round ${job.round} · ${job.count.toLocaleString()} assigned ${unit} on browser CPU.`);
      const reference = Object.fromEntries(jobFields.map((key) => [key, job[key]]));
      const computed = transformer
        ? await trainDecoder({call, api, active, registration, job, reference})
        : await trainLinear(call, active, registration, job, reference);
      const {ack} = computed;
      if (!secretPattern.test(ack.update_id) || typeof ack.duplicate !== "boolean") throw new Error("Missing coordinator receipt.");
      pendingRound = job.round;
      $("receipt").textContent = `Round ${job.round} · ${job.count.toLocaleString()} ${unit} acknowledged · ` +
        computed.elapsed.toFixed(2) + " ms CPU compute" +
        (Number.isFinite(computed.communicationMs) ? ` · ${computed.communicationMs.toFixed(1)} ms transfer.` : ".");
      lastReport = 0;
      await wait(Math.max(200, computed.elapsed * (100 / duty - 1)), abort.signal);
    }
  } catch (error) {
    if (participation !== active) return;
    if (error.code === "session_expired") expire();
    else if (error.code === "policy_changed") {
      stop("Session limits changed. Review the latest policy before resuming.", true);
      await refreshProgress();
    }
    else if (error.code === "device_paused") {
      founderPaused = true;
      stop(error.message, true, "paused");
    } else if (error.code === "approval_expired" || error.code === "approval_unavailable") {
      stop(error.message, false);
      $("start").disabled = true;
      $("refresh").hidden = false;
    } else if (error.code === "session_inactive") {
      $("consent").checked = false;
      $("extended-consent").checked = false;
      stop(`${error.message} Confirm compute consent and select Resume to reconnect.`, true);
    } else if (error.network || error.status >= 500) {
      stop("Network or coordinator unavailable. Select Resume when the connection returns.", true, "network");
    } else stop(`${error.message} Select Resume to try again.`, true);
  }
}

async function trainLinear(call, active, registration, job, reference) {
  const {checkpoint} = await call("model", reference);
  const computed = await active.worker.run({operation: "linear_fp64", registration, job, checkpoint});
  active.abort.signal.throwIfAborted();
  const contribution = {...reference, ...computed.result};
  try {
    computed.ack = await call("submit", contribution);
  } catch (error) {
    if (error.status || active.abort.signal.aborted) throw error;
    computed.ack = await call("submit", contribution);
  }
  return computed;
}

async function checkDevice() {
  clearTimeout(approvalTimer);
  const current = await api("device", {body: {}});
  if (current.mode === "browser" && current.status === "approved") applyPolicy(current);
  else device = current;
  setGateway(device.gateway_remaining);
  $("enrollment").hidden = true;
  $("refresh").hidden = device.status !== "pending";
  $("browser").hidden = device.status !== "approved" || device.mode !== "browser";
  $("native").hidden = device.status !== "approved" || device.mode !== "native";
  $("invitation-expiry").hidden = device.status !== "pending";
  if (device.status === "pending") {
    $("invitation-expiry").textContent = "Invitation expires " + new Date(device.expires * 1000).toLocaleString() + ".";
    status(device.label + " is awaiting founder approval.");
    approvalTimer = setTimeout(() => checkDevice().catch(showError), 2500);
    return;
  }
  status(device.label + " approved · " + (device.mode === "browser" ? "Browser CPU" : "Windows native") + ".");
  renderProgress(device.progress);
  if (device.progress) {
    $("connection").textContent = "Reachable · compute stopped";
    if (completed) status("Training complete. The coordinator committed all rounds.");
    else if (founderPaused) status("Computation paused by the founder for this device.");
    else if (device.progress.device_state === "Session expired") {
      resumable = true;
      setControls(false);
      status("Session time limit reached. Select Resume to start another session with this approval.");
    }
  }
  $("download").disabled = !device.native_package;
  $("pair").disabled = !device.native_package && !device.local_decoder_worker;
  $("download").hidden = Boolean(device.local_decoder_worker);
  updateDuty();
}

async function enroll() {
  const name = $("device-name").value.trim();
  if (!name) return $("device-name").reportValidity();
  $("enroll").disabled = true;
  token = random();
  try {
    await api("redeem", {body: {invitation, device: token, name, consent: true}, credential: ""});
  } catch (error) {
    if (error.status) throw error;
    await api("device", {body: {}});
  } finally {
    $("enroll").disabled = false;
  }
  invitation = null;
  sessionStorage.setItem(storageKey, token);
  localStorage.setItem(storageKey, token);
  await checkDevice();
}

async function download() {
  $("download").disabled = true;
  try {
    const bytes = await api("native", {body: {}, binary: true});
    if (bytes.byteLength !== device.native_package.bytes || await checksum(bytes) !== device.native_package.sha256) {
      throw new Error("The Windows launcher failed integrity verification.");
    }
    const blob = URL.createObjectURL(new Blob([bytes], {type: "application/octet-stream"}));
    const link = document.createElement("a");
    link.href = blob;
    link.download = "RUDRA-Connect.exe";
    link.click();
    setTimeout(() => URL.revokeObjectURL(blob), 5000);
    status("Launcher verified. Open the download and generate a pairing code when prompted.");
  } finally {
    $("download").disabled = false;
  }
}

async function pair() {
  const {code} = await api("pair", {body: {}});
  $("pair-code").value = location.origin + "/#pair=" + code;
  $("pair-field").hidden = $("copy-code").hidden = false;
  clearTimeout(codeTimer);
  codeTimer = setTimeout(() => {
    $("pair-code").value = "";
    $("pair-field").hidden = $("copy-code").hidden = true;
  }, 120000);
  status("Pairing code ready. It expires after two minutes.");
}

function addCapability(label, value) {
  const name = document.createElement("dt");
  const description = document.createElement("dd");
  name.textContent = label;
  description.textContent = value;
  $("capabilities").append(name, description);
}

async function capabilities() {
  const threads = navigator.hardwareConcurrency;
  const memory = navigator.deviceMemory;
  if (Number.isInteger(threads) && threads >= 1 && threads <= 4096) browserTelemetry.logical_cpus = threads;
  if (Number.isFinite(memory) && memory >= 0.125 && memory <= 1024) browserTelemetry.estimated_memory_gib = memory;
  addCapability("Web Worker", typeof Worker === "function" ? "Available" : "Unavailable");
  addCapability("Browser-reported logical processors", navigator.hardwareConcurrency || "Unavailable");
  addCapability("Estimated device memory", navigator.deviceMemory ? navigator.deviceMemory + " GiB" : "Unavailable");
  const gpu = await describeGPU().catch(() => null);
  browserTelemetry.webgpu = Boolean(gpu);
  addCapability("WebGPU", gpu ? (gpu.fallback ? "Fallback adapter" : "Adapter available") : "Unavailable · CPU available");
  if (!gpu) return;
  browserTelemetry = {...browserTelemetry, webgpu_fallback: gpu.fallback === true,
    webgpu_timestamps: gpu.features.includes("timestamp-query")};
  const storage = gpu.limits.maxStorageBufferBindingSize;
  if (Number.isSafeInteger(storage) && storage >= 1 && storage <= 2 ** 40) browserTelemetry.webgpu_max_binding_bytes = storage;
  for (const field of ["vendor", "architecture"]) {
    if (gpu[field] && /^[ -~]{1,96}$/.test(gpu[field])) browserTelemetry["webgpu_" + field] = gpu[field];
  }
  if (gpu.vendor || gpu.architecture) addCapability("Adapter information", [gpu.vendor, gpu.architecture, gpu.device].filter(Boolean).join(" / "));
  addCapability("Maximum storage binding", gpu.limits.maxStorageBufferBindingSize.toLocaleString() + " bytes");
  addCapability("Timestamp measurements", gpu.features.includes("timestamp-query") ? "Supported" : "Unavailable");
  $("gpu-test").hidden = false;
}

async function gpuCheck() {
  if (participation || document.hidden || gpuExperiment) return;
  const experiment = startWorker();
  gpuExperiment = experiment;
  $("gpu-test").disabled = true;
  $("gpu-result").textContent = "Running the packaged WebGPU comparison…";
  try {
    const {result} = await experiment.run({operation: "gpu"});
    const time = result.gpuMs === null ? "queue " + result.dispatchMs.toFixed(2) : "GPU " + result.gpuMs.toFixed(3);
    $("gpu-result").textContent = (result.pass ? "Passed" : "Failed") + " · " + time + " ms · upload " +
      result.uploadMs.toFixed(2) + " ms · readback " + result.downloadMs.toFixed(2) + " ms · max error " +
      Math.max(...result.errors).toExponential(2) + " · allocated buffers " + result.bufferBytes.toLocaleString() + " bytes.";
  } catch (error) {
    $("gpu-result").textContent = error.message + " Browser CPU remains available.";
  } finally {
    experiment.stop();
    gpuExperiment = null;
    $("gpu-test").disabled = Boolean(participation);
  }
}

function showError(error) {
  const network = error.network || error.status >= 500;
  if (network) {
    $("connection").textContent = "Unavailable · retry needed";
    $("latency").textContent = "Unavailable";
  }
  status(network ? "Network or coordinator unavailable. Check the connection and try again." : error.message);
  if (error.status === 403 && !invitation) {
    $("start").disabled = true;
    $("refresh").hidden = false;
  }
}

$("enroll").onclick = () => enroll().catch(showError);
$("refresh").onclick = () => checkDevice().catch(showError);
$("duty").oninput = updateDuty;
$("seconds").onchange = updateDuration;
$("policy-consent").onchange = () => updatePolicyChoices();
$("start").onclick = () => run().catch(showError);
$("pause").onclick = () => stop("Compute paused. Select Resume to continue.", true, "paused");
$("disconnect").onclick = () => {
  stop("Disconnected. Start again to contribute.", false);
  $("consent").checked = false;
};
$("download").onclick = () => download().catch(showError);
$("pair").onclick = () => pair().catch(showError);
$("copy-code").onclick = () => navigator.clipboard.writeText($("pair-code").value).catch(showError);
$("gpu-test").onclick = gpuCheck;
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return;
  if (participation) stop("Compute paused because this page was hidden. Select Resume to continue.", true, "paused");
  gpuExperiment?.stop();
});
window.addEventListener("pagehide", () => {
  if (participation) stop("", false);
  gpuExperiment?.stop();
});

async function initialize() {
  const info = await api("info");
  workload = info.workload;
  if (workload === decoderTask) {
    unit = "valid tokens";
    $("worker-workload").textContent = "Debug Transformer · Browser CPU";
    $("worker-intro").textContent = "Compute causal language model gradients in a browser worker. Keep this tab visible.";
    $("committed-label").textContent = "Committed valid tokens";
    $("contribution-chart-label").textContent = "Committed valid tokens by round";
  }
  monitoringVersion = info.monitoring_version;
  setGateway(info.gateway_remaining);
  if (info.protocol !== 1) throw new Error("This coordinator requires a newer version of Connect.");
  $("inviter").textContent = "Invited by " + info.inviter;
  if (!isSecureContext || !crypto.subtle) throw new Error("Open the approved HTTPS invitation in a supported browser.");
  if (secretPattern.test(invitation)) {
    status("Request access. Your inviter must approve this device before compute can start.");
    $("enrollment").hidden = false;
  } else if (secretPattern.test(token)) {
    await checkDevice();
  } else {
    status("Open the complete invitation link from your inviter.");
  }
}
capabilities().catch(() => {});
initialize().catch(showError);
setInterval(refreshProgress, 4000);
setInterval(updateGateway, 1000);

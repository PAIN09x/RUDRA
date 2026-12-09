import {checksum, hex} from "./compute.js";
import {describeGPU} from "./webgpu.js";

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
let token = invitation ? "" : sessionStorage.getItem(storageKey) || localStorage.getItem(storageKey) || "";
let device;
let participation;
let gpuExperiment;
let approvalTimer;
let codeTimer;

function status(message) {
  $("status").textContent = message;
}

async function api(route, {body, credential = token, signal, binary = false, keepalive = false} = {}) {
  const deadline = AbortSignal.timeout(binary ? 35000 : 4500);
  const request = {credentials: "omit", cache: "no-store", redirect: "error", referrerPolicy: "no-referrer",
    signal: signal ? AbortSignal.any([signal, deadline]) : deadline, keepalive};
  if (body !== undefined) {
    request.method = "POST";
    request.headers = {"Content-Type": "application/json"};
    if (credential) request.headers.Authorization = "Bearer " + credential;
    request.body = JSON.stringify(body);
  }
  const response = await fetch("/api/v1/" + route, request);
  if (!response.ok) {
    const error = new Error((await response.json().catch(() => ({}))).error || "Connect request failed.");
    error.status = response.status;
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

function setControls(running, canResume = false) {
  $("start").disabled = running;
  $("start").textContent = canResume ? "Resume" : "Connect";
  $("pause").disabled = !running;
  $("disconnect").disabled = !(running || canResume);
  for (const id of ["duty", "seconds", "consent", "gpu-test"]) $(id).disabled = running;
}

function stop(message, resume) {
  const active = participation;
  participation = null;
  if (active) {
    clearTimeout(active.timer);
    active.abort.abort();
    active.worker.stop();
    api("worker/stop", {body: {nonce: active.nonce, payload: resume ? {paused: true} : {}}, keepalive: true}).catch(() => {});
  }
  setControls(false, resume);
  if (message) status(message);
}

async function run() {
  const seconds = Number($("seconds").value);
  const duty = Number($("duty").value);
  if (!$("consent").checked) return status("Confirm compute consent before connecting.");
  if (document.hidden || gpuExperiment) return status("Keep this page visible and finish any WebGPU check first.");
  if (!$("seconds").reportValidity()) return;
  const abort = new AbortController();
  const active = {nonce: random(), abort, worker: startWorker()};
  participation = active;
  setControls(true);
  status("Connecting to the persistent coordinator…");
  active.timer = setTimeout(() => stop("Session ended at its time limit.", true), seconds * 1000);
  const call = (operation, payload = {}) => api("worker/" + operation, {
    body: {nonce: active.nonce, payload}, signal: abort.signal,
  });
  try {
    const threads = navigator.hardwareConcurrency;
    const telemetry = threads >= 1 && threads <= 4096 ? {logical_cpus: threads} : {};
    const started = performance.now();
    const registration = await call("start", {mode: "browser", workload: "linear_fp64", consent: true,
      seconds, duty, telemetry});
    const report = {...telemetry, rtt_ms: Math.round(performance.now() - started)};
    if (registration.config?.task !== "linear_fp64") throw new Error("The workload is incompatible with this browser.");
    status("Connected. Waiting for an assigned batch.");
    let lastReport = 0;
    let pendingRound = 0;
    while (!abort.signal.aborted) {
      if (performance.now() - lastReport > 2000 || lastReport === 0) {
        const sent = performance.now();
        const info = await call("status", report);
        report.rtt_ms = Math.round(performance.now() - sent);
        lastReport = performance.now();
        if (pendingRound && info.round >= pendingRound) {
          $("receipt").textContent = `Round ${pendingRound} committed by the coordinator.`;
          pendingRound = 0;
        }
      }
      const {job, finished} = await call("claim");
      if (finished) {
        if (pendingRound) $("receipt").textContent = `Round ${pendingRound} committed by the coordinator.`;
        stop("Pilot complete. The coordinator committed all rounds.", false);
        return;
      }
      if (!job) {
        await wait(350, abort.signal);
        continue;
      }
      const reference = Object.fromEntries(jobFields.map((key) => [key, job[key]]));
      const {checkpoint} = await call("model", reference);
      const computed = await active.worker.run({operation: "linear_fp64", registration, job, checkpoint});
      abort.signal.throwIfAborted();
      const contribution = {...reference, ...computed.result};
      let ack;
      try {
        ack = await call("submit", contribution);
      } catch (error) {
        if (error.status || abort.signal.aborted) throw error;
        ack = await call("submit", contribution);
      }
      if (!secretPattern.test(ack.update_id) || typeof ack.duplicate !== "boolean") throw new Error("Missing coordinator receipt.");
      pendingRound = job.round;
      $("receipt").textContent = "Round " + job.round + ": " + job.count.toLocaleString() + " samples acknowledged · " +
        computed.elapsed.toFixed(2) + " ms CPU compute.";
      await wait(Math.max(200, computed.elapsed * (100 / duty - 1)), abort.signal);
    }
  } catch (error) {
    if (participation === active) stop(error.message + " Select Resume to reconnect.", true);
  }
}

async function checkDevice() {
  clearTimeout(approvalTimer);
  device = await api("device", {body: {}});
  $("enrollment").hidden = true;
  $("refresh").hidden = device.status !== "pending";
  $("browser").hidden = device.status !== "approved" || device.mode !== "browser";
  $("native").hidden = device.status !== "approved" || device.mode !== "native";
  if (device.status === "pending") {
    status(device.label + " is awaiting founder approval.");
    approvalTimer = setTimeout(() => checkDevice().catch(showError), 2500);
    return;
  }
  status(device.label + " approved · " + (device.mode === "browser" ? "Browser CPU" : "Windows native") + ".");
  $("duty").max = device.duty;
  $("duty").value = device.duty;
  $("seconds").max = device.seconds;
  $("seconds").value = device.seconds;
  $("download").disabled = !device.native_package;
  $("pair").disabled = !device.native_package;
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
  addCapability("Web Worker", typeof Worker === "function" ? "Available" : "Unavailable");
  if (navigator.hardwareConcurrency) addCapability("Logical processors exposed", navigator.hardwareConcurrency);
  if (navigator.deviceMemory) addCapability("Approximate memory reported", navigator.deviceMemory + " GiB");
  const gpu = await describeGPU().catch(() => null);
  addCapability("WebGPU", gpu ? (gpu.fallback ? "Fallback adapter" : "Adapter available") : "Unavailable · CPU available");
  if (!gpu) return;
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
  status(error.message);
  if (error.status === 403 && !invitation) {
    $("refresh").hidden = false;
  }
}

$("enroll").onclick = () => enroll().catch(showError);
$("refresh").onclick = () => checkDevice().catch(showError);
$("duty").oninput = updateDuty;
$("start").onclick = () => run().catch(showError);
$("pause").onclick = () => stop("Compute paused. Select Resume to continue.", true);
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
  if (participation) stop("Paused because this page was hidden.", true);
  gpuExperiment?.stop();
});
window.addEventListener("pagehide", () => {
  if (participation) stop("", false);
  gpuExperiment?.stop();
});

async function initialize() {
  const info = await api("info");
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

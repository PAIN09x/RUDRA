// Real Chrome worker verification with a disposable Studio and run.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {randomBytes} from "node:crypto";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {freemem} from "node:os";
import {resolve} from "node:path";
import {setTimeout as wait} from "node:timers/promises";

const require = createRequire(import.meta.url);
const {chromium} = require(resolve(process.env.RUDRA_QA_PLAYWRIGHT));
const output = resolve(process.argv[2]);
const useStudioWorker = process.argv.includes("--studio-local-worker");
const studioManaged = process.argv.includes("--studio-managed-run");
const comparison = process.argv.find((arg) => arg.startsWith("--download-concurrency="));
const downloadConcurrency = comparison ? Number(comparison.split("=")[1]) : 2;
const simulatedWan = process.argv.includes("--simulated-wan");
assert([1, 2].includes(downloadConcurrency) && !(comparison && useStudioWorker) && (!simulatedWan || comparison));
const startUp = performance.now();
const hostRamAtStartup = freemem();
const run = "phase06_browser_" + randomBytes(5).toString("hex");
const state = resolve("runs", run + "_studio");
const connectArgs = studioManaged ? [] : ["--connect-run", run, "--connect-rounds", "5", "--connect-debug-transformer"];
const trainer = spawn(resolve(".venv/Scripts/python.exe"), [
  "-m", "indian_ai_lab.web.server", "--port", "0", "--connect-port", "0",
  "--state-root", state, ...connectArgs,
], {stdio: ["ignore", "pipe", "pipe"]});
let startup = "", failure = "", url, browser;
trainer.stdout.on("data", (bytes) => { startup = (startup + bytes.toString()).slice(-4000); });
trainer.stderr.on("data", (bytes) => { failure = (failure + bytes.toString()).slice(-3000); });
await mkdir(output, {recursive: true});

async function until(check, label, timeout = 30000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    const value = await check();
    if (value) return value;
    await wait(200);
  }
  throw new Error("Timed out waiting for " + label);
}

try {
  const launch = await until(() => {
    if (trainer.exitCode !== null) throw new Error(failure);
    return startup.match(/ARJUN Chat and RUDRA Studio at (http:\/\/127\.0\.0\.1:\d+)\s+Local sign-in key: ([\w-]+)/);
  }, "Studio", 90000);
  const studioReadyMs = performance.now() - startUp;
  url = launch[1];
  browser = await chromium.launch({headless: true, executablePath: process.env.RUDRA_QA_CHROME, chromiumSandbox: true});
  const admin = await browser.newPage({viewport: {width: 1280, height: 900}});
  const errors = [];
  admin.on("pageerror", (error) => errors.push(error.message));
  await admin.goto(url + "/#studio");
  await admin.getByLabel("Sign-in key").fill(launch[2]);
  await admin.getByRole("button", {name: "Sign in with key"}).click();
  await admin.locator("#studio-heading").waitFor();
  const csrf = await admin.evaluate(async () => (await (await fetch("/api/session")).json()).csrf);
  const api = (path, body) => admin.evaluate(async ({path, body, csrf}) => {
    const response = await fetch(path, body ? {method: "POST",
      headers: {"Content-Type": "application/json", "X-CSRF-Token": csrf}, body: JSON.stringify(body)} : {});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    return data;
  }, {path: "/api/connect" + path, body, csrf});
  const snapshot = () => api("");
  const choose = async (title) => {
    const toggle = admin.locator("#studio-menu");
    if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
    await admin.locator("#studio-nav").getByRole("button", {name: title, exact: true}).click();
    await admin.getByRole("heading", {name: title, exact: true}).waitFor();
  };
  const openManaged = async (operation) => {
    await choose("Training");
    await admin.getByLabel("Shared run name").fill(run);
    await admin.getByRole("combobox", {name: "Operation", exact: true}).click();
    await admin.getByRole("option", {name: operation === "create" ? "Create new run" : "Resume existing run", exact: true}).click();
    await admin.getByRole("combobox", {name: "Shared scheduling", exact: true}).click();
    await admin.getByRole("option", {name: "Fixed slots", exact: true}).click();
    await admin.getByRole("button", {name: "Open local coordinator"}).click();
    await admin.getByRole("button", {name: "Close local coordinator"}).waitFor();
  };
  if (studioManaged) {
    assert.equal((await snapshot()).enabled, false);
    await openManaged("create");
    await admin.screenshot({path: resolve(output, "studio-shared-coordinator.png")});
    await choose("Overview");
  }
  await api("/pause_run", {paused: true});
  const pages = [];
  const transfer = [];
  let simulatedOutage = false, simulatedReconnect = false;
  const simulated = {rtt_ms: 100, jitter_ms: 20, per_request_mbps: 10, binary_requests: 0};
  for (const [index, node] of ["worker_a", "worker_b"].entries()) {
    let invitation;
    if (useStudioWorker && index === 0) {
      await choose("Training");
      await admin.getByText("Coordinator only", {exact: true}).waitFor();
      await admin.getByRole("button", {name: "Prepare local browser worker"}).click();
      const link = await admin.getByRole("link", {name: "Open local browser worker"}).getAttribute("href");
      const issued = (await snapshot()).devices.find((row) => row.node === node);
      assert.equal(issued.status, "issued");
      assert.equal(issued.connected, false);
      invitation = {id: issued.id, link};
    } else {
      invitation = await api("/create", {node, label: "Local QA worker " + (index + 1), mode: "browser",
        audience: "local", workload: "causal_decoder_fp32", expires: 300, duty: 80, seconds: 120});
    }
    const page = await browser.newPage({viewport: {width: 1120, height: 900}});
    if (comparison) await page.route("**/tensor-client.js", async (route) => {
      const response = await route.fetch();
      const code = await response.text();
      const fixedSetting = "const downloadConcurrency = 2;";
      assert(code.includes(fixedSetting));
      await route.fulfill({response, body: code.replace(fixedSetting,
        `const downloadConcurrency = ${downloadConcurrency};`)});
    });
    if (simulatedWan) await page.route("**/api/v1/worker/tensor_*", async (route) => {
      const download = new URL(route.request().url()).pathname.endsWith("tensor_get");
      const upload = new URL(route.request().url()).pathname.endsWith("tensor_put");
      if (!(download || upload)) return route.continue();
      const sequence = simulated.binary_requests++;
      if (index === 0 && download && !simulatedOutage) {
        simulatedOutage = true;
        return route.abort("connectionreset");
      }
      const jitter = ((sequence % 5) - 2) * simulated.jitter_ms / 4;
      const oneWay = simulated.rtt_ms / 2 + jitter;
      const sendBytes = route.request().postDataBuffer()?.byteLength || 0;
      await wait(oneWay + sendBytes * 0.008 / simulated.per_request_mbps);
      const response = await route.fetch();
      const receiveBytes = (await response.body()).byteLength;
      await wait(oneWay + receiveBytes * 0.008 / simulated.per_request_mbps);
      await route.fulfill({response});
    });
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("response", async (response) => {
      const job = new URL(response.url()).pathname.split("/").at(-1);
      if (!["tensor_get", "tensor_put"].includes(job) || response.status() !== 200) return;
      const timing = response.request().timing();
      transfer.push({worker: index + 1, operation: job,
        bytes: Number(job === "tensor_get" ? response.headers()["content-length"] :
          response.request().postDataBuffer().byteLength), duration_ms: timing.responseEnd});
    });
    await page.goto(invitation.link);
    await page.getByLabel("Device display name").fill("Local QA worker " + (index + 1));
    await page.getByRole("button", {name: "Request access"}).click();
    await page.getByText("awaiting founder approval", {exact: false}).waitFor();
    await api("/approve", {id: invitation.id});
    await page.locator("#consent").check();
    await page.locator("#start").click();
    pages.push(page);
  }
  await until(async () => (await snapshot()).devices.filter((row) => row.connected).length === 2,
    "two consented workers");
  if (useStudioWorker) {
    await admin.getByText("Coordinator plus local compute worker", {exact: true}).waitFor();
    await admin.screenshot({path: resolve(output, "studio-local-worker.png")});
    await choose("Overview");
  }
  assert.equal(await pages[0].evaluate(() => document.visibilityState), "visible");
  assert.equal(await pages[1].evaluate(() => document.visibilityState), "visible");
  const resumeState = comparison ? await snapshot() : null;
  const hostRamAtResume = freemem();
  const started = performance.now();
  await api("/pause_run", {paused: false});
  const result = await until(async () => {
    if (simulatedOutage && !simulatedReconnect && (await pages[0].getByText(
      "Network or coordinator unavailable. Select Resume when the connection returns.", {exact: true},
    ).isVisible())) {
      await pages[0].locator("#start").click();
      simulatedReconnect = true;
    }
    const shared = await snapshot();
    return shared.training_complete ? shared : null;
  }, "five committed Transformer rounds", comparison ? 90000 : 45000);
  const elapsed = performance.now() - started;
  assert.deepEqual(errors, []);
  assert.equal(result.parameters, 22624);
  assert.equal(result.round, 5);
  assert.equal(result.unit, "tokens");
  assert.equal(result.devices.length, 2);
  const workers = result.devices.map(({contribution, backend, upload, download}) => {
    assert.equal(backend, "browser_cpu");
    if (simulatedWan) assert(contribution.committed > 0);
    else {
      assert.equal(contribution.committed, 5);
      assert.deepEqual(Object.keys(contribution.by_round), ["1", "2", "3", "4", "5"]);
    }
    return {valid_tokens: contribution.samples, compute_ms: contribution.compute_ms,
      transfer_ms: contribution.transfer_ms, serialize_ms: contribution.serialize_ms,
      committed: contribution.committed, upload_bytes: upload, download_bytes: download, history: contribution.history};
  });
  assert.equal(workers.reduce((total, worker) => total + worker.valid_tokens, 0),
    result.history.reduce((total, round) => total + round.count, 0));
  assert.equal(workers.reduce((total, worker) => total + worker.committed, 0), 10);
  if (simulatedWan) assert(simulatedOutage && simulatedReconnect);
  await admin.getByRole("heading", {name: "Shared training · Debug Transformer"}).waitFor();
  await admin.screenshot({path: resolve(output, "studio-overview.png")});
  await choose("Devices");
  await admin.getByText("committed valid tokens", {exact: false}).first().waitFor();
  await admin.screenshot({path: resolve(output, "studio-devices.png")});
  await pages[0].screenshot({path: resolve(output, "participant.png")});
  if (studioManaged) {
    await choose("Training");
    admin.once("dialog", (dialog) => dialog.accept());
    await admin.getByRole("button", {name: "Close local coordinator"}).click();
    await admin.getByRole("button", {name: "Open local coordinator"}).waitFor();
    await openManaged("resume");
    const reopened = await snapshot();
    assert.equal(reopened.checkpoint, result.checkpoint);
    assert.equal(reopened.round, result.round);
  }
  const evidence = {run, chrome: browser.version(), physical_computers: 1, route: "loopback",
    elapsed_ms: elapsed, workers, rounds: result.history, checkpoint: result.checkpoint,
    modeled_payload_bytes: result.bytes, tensor_requests: transfer};
  if (useStudioWorker) evidence.studio_local_worker = true;
  if (studioManaged) evidence.studio_managed_create_reopen = true;
  if (comparison) evidence.controlled_comparison = {download_concurrency: downloadConcurrency, worker_count: 2,
    duty_target_percent: 80, backend: "browser_cpu", startup_to_server_ready_ms: studioReadyMs,
    startup_to_scheduler_resume_ms: started - startUp, starting_checkpoint: resumeState.checkpoint,
    starting_model_identity: resumeState.model_identity, host_free_ram_startup_bytes: hostRamAtStartup,
    host_free_ram_resume_bytes: hostRamAtResume};
  if (simulatedWan) evidence.simulated_wan = {...simulated, single_download_interruption: simulatedOutage,
    resumed_after_interruption: simulatedReconnect};
  await writeFile(resolve(output, "browser.json"), JSON.stringify(evidence, null, 2));
  console.log("Chrome committed five debug Transformer rounds with both loopback workers.");
} finally {
  await browser?.close();
  if (url && trainer.exitCode === null) {
    const control = JSON.parse(await readFile(resolve(state, "control.secret"), "utf8"));
    await fetch(url + "/control/shutdown", {method: "POST", headers: {Authorization: "Bearer " + control.token}});
    await until(() => trainer.exitCode !== null, "Studio shutdown", 15000);
  } else if (trainer.exitCode === null) {
    trainer.kill();
  }
}

// Run against the installed Chromium binary using a separately installed playwright-core.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {randomBytes, createHash} from "node:crypto";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {setTimeout as delay} from "node:timers/promises";

const require = createRequire(import.meta.url);
const {chromium} = require(resolve(process.env.RUDRA_QA_PLAYWRIGHT));
const output = resolve(process.argv[2]);
const launcher = resolve(process.argv[3]);
const chrome = process.env.RUDRA_QA_CHROME;
const gateway = process.env.RUDRA_QA_GATEWAY;
const python = resolve(".venv/Scripts/python.exe");
const run = process.env.RUDRA_QA_CONNECT_RUN || "connect_qa_" + randomBytes(5).toString("hex");
await mkdir(output, {recursive: true});

function capture(args, input) {
  return new Promise((success, failure) => {
    const child = spawn(python, args, {windowsHide: true});
    let stdout = "", stderr = "";
    child.stdout.on("data", (chunk) => { stdout += chunk; });
    child.stderr.on("data", (chunk) => { stderr += chunk; });
    child.on("error", failure);
    child.on("exit", (code) => {
      if (code) failure(new Error(stderr || "QA process exited with " + code));
      else success(JSON.parse(stdout));
    });
    child.stdin.end(input || "");
  });
}

async function until(check, timeout = 20000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
    await delay(250);
  }
  throw new Error("Timed out waiting for " + check.name);
}

const studioProcess = spawn(python, ["-m", "indian_ai_lab.web.server", "--port", "0", "--connect-port", "0",
  "--state-root", resolve(process.env.RUDRA_QA_STUDIO_STATE || `runs/${run}_studio`),
  "--connect-run", run, "--connect-package", launcher, ...(gateway ? ["--connect-gateway", gateway] : [])],
{windowsHide: true, stdio: ["ignore", "pipe", "pipe"]});
let startup = "", diagnostics = "";
studioProcess.stdout.on("data", (chunk) => { startup += chunk; });
studioProcess.stderr.on("data", (chunk) => { diagnostics += chunk; });
let browser;
let studio;
let latestPage;
const pageErrors = [];
try {
  const [, studioUrl, adminKey] = await until(function startupReady() {
    if (studioProcess.exitCode !== null) throw new Error("Studio launch failed " + diagnostics);
    return startup.match(/ARJUN Chat and RUDRA Studio at (http:\/\/127\.0\.0\.1:\d+)\s+Local sign-in key: ([\w-]+)/);
  });
  browser = await chromium.launch({headless: true, executablePath: chrome, chromiumSandbox: true,
    args: gateway ? [`--ignore-certificate-errors-spki-list=${process.env.RUDRA_QA_SPKI}`] : []});
  const browserVersion = browser.version();
  const adminSession = await browser.newContext({viewport: {width: 1366, height: 900}});
  studio = await adminSession.newPage();
  await studio.goto(studioUrl + "/#studio");
  await studio.evaluate(async (secret) => {
    const response = await fetch("/api/login", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({secret})});
    if (!response.ok) throw new Error("Studio sign-in failed");
  }, adminKey);
  await studio.reload();
  await studio.getByRole("button", {name: "Connect", exact: true}).click();
  await studio.getByRole("heading", {name: "Connect New Computer"}).waitFor();
  if (gateway) await until(async function gatewayReady() { return (await snapshot()).remote_ready; });
  await studio.screenshot({path: resolve(output, "studio-connect.png"), fullPage: true});

  async function invite(name, slot, mode) {
    await studio.getByLabel("Device name").fill(name);
    if (gateway) {
      await studio.getByRole("combobox", {name: "Access route"}).click();
      await studio.getByRole("option", {name: "Approved HTTPS gateway"}).click();
    }
    await studio.getByRole("combobox", {name: "Training slot"}).click();
    await studio.getByRole("option", {name: slot === "worker_a" ? "Worker A" : "Worker B", exact: true}).click();
    await studio.getByRole("combobox", {name: "Compute mode"}).click();
    await studio.getByRole("option", {name: mode === "browser" ? "Browser" : "Windows launcher", exact: true}).click();
    await studio.getByLabel("Maximum scheduling target").fill("80");
    await studio.getByLabel("Maximum session").fill("60");
    await studio.getByRole("button", {name: "Create invitation"}).click();
    const input = studio.getByRole("textbox", {name: "One-time invitation link"});
    await input.waitFor();
    return input.inputValue();
  }
  async function approve() {
    await studio.getByRole("button", {name: "Refresh devices"}).click();
    await studio.getByRole("button", {name: "Approve device"}).click();
  }
  async function snapshot() {
    return studio.evaluate(async () => (await fetch("/api/connect")).json());
  }
  const route = await browser.newContext({viewport: {width: 1280, height: 820}, acceptDownloads: true});
  const nativePage = await route.newPage();
  latestPage = nativePage;
  nativePage.on("pageerror", (error) => pageErrors.push(error.message));
  await nativePage.addInitScript(() => { window.initialInviteLength = location.hash.length; });
  const nativeInvitation = await invite("Native research worker", "worker_a", "native");
  assert.match(new URL(nativeInvitation).hash, /^#invite=[a-f0-9]{64}$/);
  await nativePage.goto(nativeInvitation);
  await nativePage.getByLabel("Device display name").fill("Native research worker");
  await nativePage.getByRole("button", {name: "Request access"}).click({timeout: 12000});
  await nativePage.getByText("awaiting founder approval", {exact: false}).waitFor();
  await approve();
  await nativePage.getByRole("button", {name: "Verify and download"}).waitFor();
  await nativePage.screenshot({path: resolve(output, "native-onboarding.png"), fullPage: true});
  const download = nativePage.waitForEvent("download");
  await nativePage.getByRole("button", {name: "Verify and download"}).click();
  const file = await (await download).path();
  assert.equal(createHash("sha256").update(await readFile(file)).digest("hex"),
    createHash("sha256").update(await readFile(launcher)).digest("hex"));
  await nativePage.getByRole("button", {name: "Generate pairing code"}).click();
  await nativePage.getByLabel("Pairing code and coordinator address").waitFor();
  const pair = await nativePage.getByLabel("Pairing code and coordinator address").inputValue();
  const page = await route.newPage();
  latestPage = page;
  page.on("pageerror", (error) => pageErrors.push(error.message));
  const started = performance.now();
  const invitation = await invite("Browser research worker", "worker_b", "browser");
  await page.goto(invitation);
  await page.getByLabel("Device display name").fill("Browser research worker");
  await page.getByRole("button", {name: "Request access"}).click();
  await page.getByText("awaiting founder approval", {exact: false}).waitFor();
  assert.equal(new URL(page.url()).hash, "");
  await page.screenshot({path: resolve(output, "browser-pending.png"), fullPage: true});
  await approve();
  await page.getByRole("button", {name: "Connect", exact: true}).waitFor();
  const enrollmentMs = performance.now() - started;
  await page.setViewportSize({width: 390, height: 844});
  assert(await page.evaluate(() => document.documentElement.scrollWidth === innerWidth));
  await page.screenshot({path: resolve(output, "browser-mobile.png"), fullPage: true});
  await page.setViewportSize({width: 1280, height: 820});
  assert(await page.evaluate(() => document.documentElement.scrollWidth === innerWidth));

  let gpu;
  const gpuButton = page.getByRole("button", {name: "Run WebGPU comparison"});
  await page.getByText("WebGPU", {exact: true}).waitFor();
  if (await gpuButton.isVisible()) {
    await page.bringToFront();
    await gpuButton.click();
    await page.waitForFunction(() => !document.querySelector("#gpu-test").disabled, {timeout: 12000});
    const result = await page.evaluate(async () => {
      const {describeGPU, gpuComparison} = await import("/webgpu.js");
      const {linearGradient} = await import("/compute.js");
      const adapter = await describeGPU();
      try { return {adapter, experiment: await gpuComparison(linearGradient)}; }
      catch (error) { return {adapter, error: error.message}; }
    });
    gpu = {...result, ui: await page.locator("#gpu-result").innerText()};
    if (gpu.experiment) gpu.deviceLoss = await page.evaluate(async () => {
      const {gpuComparison} = await import("/webgpu.js");
      const {linearGradient} = await import("/compute.js");
      const adapter = await navigator.gpu.requestAdapter();
      const prototype = Object.getPrototypeOf(adapter);
      const original = prototype.requestDevice;
      prototype.requestDevice = async function (options) {
        const device = await original.call(this, options);
        device.destroy();
        return device;
      };
      try { await gpuComparison(linearGradient); }
      catch (error) { return error.message; }
      finally { prototype.requestDevice = original; }
      return "No device-loss error";
    });
    await page.screenshot({path: resolve(output, "browser-webgpu.png"), fullPage: true});
  } else {
    gpu = {availability: "Adapter unavailable in this Chromium session", cpu_fallback: true};
  }

  await page.bringToFront();
  await page.getByRole("button", {name: "Connect", exact: true}).click();
  await page.getByText("Confirm compute consent before connecting.").waitFor();
  await page.getByRole("checkbox", {name: "I agree to contribute compute"}).check();
  let cancelled = false;
  await page.route("**/api/v1/worker/model", async (route) => {
    cancelled = true;
    await route.abort();
  });
  await page.getByRole("button", {name: "Connect", exact: true}).click();
  await until(function interceptedModel() { return cancelled; });
  await page.getByRole("button", {name: "Resume", exact: true}).waitFor();
  await page.unroute("**/api/v1/worker/model");
  await until(async function disconnected() {
    return (await snapshot()).devices?.find((row) => row.node === "worker_b")?.connected === false;
  });
  await page.getByRole("button", {name: "Resume", exact: true}).click();
  await page.getByText("Connected. Waiting for an assigned batch.").waitFor();
  await page.getByRole("button", {name: "Pause", exact: true}).click();
  await page.getByText("Compute paused.").waitFor();
  await until(async function paused() {
    return (await snapshot()).devices?.find((row) => row.node === "worker_b")?.connected === false;
  });
  await page.getByRole("button", {name: "Resume", exact: true}).click();
  await page.getByText("Connected. Waiting for an assigned batch.").waitFor();
  const enrollment = await page.evaluate(() => sessionStorage.getItem("rudra-connect-enrollment-v1"));
  const workerOrigin = new URL(page.url()).origin;
  await page.close({runBeforeUnload: true});
  await until(async function tabClosure() {
    return (await snapshot()).devices?.find((row) => row.node === "worker_b")?.connected === false;
  });
  const reconnect = await route.newPage();
  latestPage = reconnect;
  reconnect.on("pageerror", (error) => pageErrors.push(error.message));
  await reconnect.addInitScript((credential) => sessionStorage.setItem("rudra-connect-enrollment-v1", credential), enrollment);
  await reconnect.goto(workerOrigin);
  await reconnect.bringToFront();
  await reconnect.getByRole("checkbox", {name: "I agree to contribute compute"}).check();
  const localNative = capture(["scripts/verify_rudra_connect.py", "native-local"], pair + "\n");
  localNative.catch(() => {});
  await reconnect.getByRole("button", {name: "Connect", exact: true}).click();
  await reconnect.getByText("Pilot complete. The coordinator committed all rounds.").waitFor({timeout: 60000});
  const native = await localNative;
  const ledger = await capture(["scripts/verify_rudra_connect.py", "ledger", resolve("runs", run)]);
  assert.equal(native.exit, "finished");
  assert.equal(native.receipts.filter((line) => line.includes("samples acknowledged")).length, 5);
  assert.equal(ledger.rounds, 5);
  assert.equal(ledger.updates, 10);
  assert(ledger.parameter_max_abs_diff <= 1e-12);
  assert(ledger.per_update.every((item) => item.gradient_max_abs_diff <= 1e-12 && item.loss_abs_diff <= 1e-12));
  assert.deepEqual(pageErrors, []);
  await reconnect.screenshot({path: resolve(output, "browser-completed.png"), fullPage: true});
  await studio.getByRole("button", {name: "Overview", exact: true}).click();
  await studio.getByText("5 / 5", {exact: true}).waitFor();
  await studio.getByRole("button", {name: "Devices", exact: true}).click();
  const before = (await snapshot()).devices.find((device) => device.node === "worker_b");
  const browserCard = studio.locator("article").filter({has: studio.getByRole("heading", {name: before.label, exact: true})});
  await browserCard.getByRole("button", {name: "View device details"}).click();
  await studio.getByRole("dialog", {name: "Device details"}).getByLabel("Device alias").fill("Browser QA device");
  await studio.getByRole("button", {name: "Save alias"}).click();
  const renamed = await until(async function aliasSaved() {
    const device = (await snapshot()).devices.find((row) => row.device_id === before.device_id);
    return device?.label === "Browser QA device" ? device : null;
  });
  assert.deepEqual(renamed.contribution, before.contribution);
  await studio.getByRole("heading", {name: "Browser QA device", exact: true}).waitFor();
  await studio.screenshot({path: resolve(output, "network-compute.png"), fullPage: true});
  if (gateway) {
    await studio.getByRole("button", {name: "Connect", exact: true}).click();
    await studio.getByRole("button", {name: "Stop gateway link"}).click();
    await until(async function linkStopped() { return !(await snapshot()).gateway_enabled; });
    await studio.getByRole("button", {name: "Start gateway link"}).click();
    await until(async function linkResumed() { return (await snapshot()).remote_ready; });
  }
  if (process.env.RUDRA_QA_STUDIO_STATE) {
    await studio.getByRole("button", {name: "Training", exact: true}).click();
    await studio.getByRole("heading", {name: "Training loss by step"}).first().waitFor();
    await studio.screenshot({path: resolve(output, "local-arjun-training.png"), fullPage: true});
  }
  if (gateway) {
    for (const path of ["/api/connect", "/api/login", "/control/shutdown"]) {
      assert.equal(await reconnect.evaluate(async (path) => (await fetch(path)).status, path), 404);
    }
  }
  const evidence = {scope: gateway ? "one machine, HTTPS gateway and outbound coordinator link" : "one machine, loopback",
    chromium: browserVersion, enrollment_ms: enrollmentMs,
    fragment_removed: true, native_download_verified: true, cancelled_fetch: true, pause_resume: true,
    closed_tab_disconnected: true, same_enrollment_test_reconnect: true, renamed_device: true,
    gateway_controls: Boolean(gateway),
    contribution: (await snapshot()).devices.filter((device) => device.device_id).map(({label, device_id, contribution, hardware}) => {
      const {hostname: _hostname, ...shareable} = hardware || {};
      return {label, device_id, contribution, hardware: shareable};
    }), native, ledger, gpu};
  await writeFile(resolve(output, "chromium-evidence.json"), JSON.stringify(evidence, null, 2) + "\n");
  console.log("Chromium Connect verification complete. Evidence written.");
} catch (error) {
  const workerStatus = await latestPage?.locator("#status").textContent({timeout: 1000}).catch(() => "");
  const fragmentLength = await latestPage?.evaluate(() => window.initialInviteLength).catch(() => undefined);
  if (studio) {
    await studio.getByRole("textbox", {name: "One-time invitation link"}).evaluate(
      (input) => { input.value = ""; }, null, {timeout: 300},
    ).catch(() => {});
    await studio.screenshot({path: resolve(output, "diagnostic-studio.png"), fullPage: true}).catch(() => {});
  }
  throw new Error([error.message, workerStatus, fragmentLength === undefined ? "" : "Initial fragment length " + fragmentLength,
    ...pageErrors].filter(Boolean).join("\n")
    .replace(/[a-f0-9]{64}/gi, "[redacted]"));
} finally {
  try { await browser?.close(); }
  finally { studioProcess.kill(); }
}

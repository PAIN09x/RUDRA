// Verify the production browser and gateway with a dedicated, disposable run.
import assert from "node:assert/strict";
import {spawn, execFileSync} from "node:child_process";
import {randomBytes} from "node:crypto";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {setTimeout as delay} from "node:timers/promises";

const require = createRequire(import.meta.url);
const {chromium} = require(resolve(process.env.RUDRA_QA_PLAYWRIGHT));
const output = resolve(process.argv[2]);
const internet = process.argv.includes("--internet");
const runName = "phase05_4_qa_" + randomBytes(5).toString("hex");
const python = resolve(".venv/Scripts/python.exe");
const state = resolve(process.env.RUDRA_QA_STUDIO_STATE || resolve("runs", runName + "_studio"));
await mkdir(output, {recursive: true});

const studioProcess = spawn(python, ["-m", "indian_ai_lab.web.server", "--port", "0", "--connect-port", "0",
  "--state-root", state, "--connect-run", runName, "--connect-dynamic", "--connect-internet-pilot"],
{windowsHide: true, stdio: ["ignore", "pipe", "pipe"]});
let startup = "";
studioProcess.stdout.on("data", (bytes) => { startup = (startup + bytes.toString()).slice(-4000); });
studioProcess.stderr.resume();
let browser;
let url;
let admin;
let publicOrigin;
const evidence = {internet, run: runName, physical_computers: 1, security: {}, reliability: {}};
const errors = [];

async function until(operation, timeout = 25000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await operation();
    if (value) return value;
    await delay(300);
  }
  throw new Error("Timed out: " + operation.name);
}

async function api(route, body, page = admin) {
  return page.evaluate(async ([route, body, csrf]) => {
    const response = await fetch(route, body == null ? {} : {method: "POST",
      headers: {"Content-Type": "application/json", "X-CSRF-Token": csrf}, body: JSON.stringify(body)});
    const value = await response.json();
    if (!response.ok) throw new Error(value.error);
    return value;
  }, [route, body ?? null, evidenceSession]);
}

let evidenceSession;
const snapshot = () => api("/api/connect");
const choose = async (title) => {
  const toggle = admin.locator("#studio-menu");
  if (await toggle.getAttribute("aria-expanded") === "false") await toggle.click();
  await admin.locator("#studio-nav").getByRole("button", {name: title, exact: true}).click();
  await admin.getByRole("heading", {name: title, exact: true}).waitFor();
};
async function capture(page, name) {
  const dimensions = await page.evaluate(() => ({
    width: innerWidth, height: innerHeight, scroll: document.documentElement.scrollWidth,
    background: getComputedStyle(document.body).backgroundColor,
  }));
  assert(dimensions.scroll <= dimensions.width, name + " overflows the viewport");
  assert.equal(dimensions.background, "rgb(245, 248, 246)");
  await page.screenshot({path: resolve(output, name + ".png"), animations: "disabled", fullPage: name === "studio-training"});
  (evidence.viewports ??= {})[name] = dimensions;
}

async function participant(invitation, alias, context) {
  const page = await context.newPage();
  page.on("pageerror", (error) => errors.push(error.name));
  await page.goto(invitation.link);
  assert.equal(new URL(page.url()).hash, "");
  await page.getByLabel("Device display name").fill(alias);
  await page.getByRole("button", {name: "Request access"}).click();
  await page.getByText("awaiting founder approval", {exact: false}).waitFor();
  return page;
}

async function stopStudio() {
  if (url) {
    const control = JSON.parse(await readFile(resolve(state, "control.secret"), "utf8"));
    await fetch(url + "/control/shutdown", {method: "POST", headers: {Authorization: "Bearer " + control.token}});
    await until(function studioExited() { return studioProcess.exitCode !== null; }, 15000);
  }
}

try {
  const match = await until(function studioAddress() {
    if (studioProcess.exitCode !== null) throw new Error("Studio exited before sign-in.");
    return startup.match(/ARJUN Chat and RUDRA Studio at (http:\/\/127\.0\.0\.1:\d+)\s+Local sign-in key: ([\w-]+)/);
  });
  url = match[1];
  browser = await chromium.launch({headless: true, executablePath: process.env.RUDRA_QA_CHROME, chromiumSandbox: true});
  evidence.chrome = browser.version();
  admin = await browser.newPage({viewport: {width: 1440, height: 1000}});
  admin.on("pageerror", (error) => errors.push(error.name));
  await admin.goto(url + "/#studio");
  if (!internet) await capture(admin, "sign-in");
  await admin.getByLabel("Sign-in key").fill(match[2]);
  await admin.getByRole("button", {name: "Sign in with key"}).click();
  await admin.locator("#studio-heading").waitFor();
  evidenceSession = await admin.evaluate(async () => (await (await fetch("/api/session")).json()).csrf);

  const startPilot = admin.getByRole("button", {name: "Start Internet Pilot", exact: true});
  await startPilot.waitFor();
  if (internet) {
    await startPilot.click();
  }
  await admin.getByRole("button", {name: "Open Connect", exact: true}).click();
  if (internet) {
    const route = await until(async function publicReadiness() {
      const current = (await snapshot()).internet_pilot;
      if (current.state === "failed") throw new Error(current.message);
      return current.origin && current;
    }, 150000);
    publicOrigin = route.origin;
    evidence.tunnel_rss_at_readiness_mib = route.tunnel_rss_mib;
    const originHeaders = {"Origin": publicOrigin, "Content-Type": "application/json"};
    for (const path of ["/", "/api/v1/info", "/theme.css", "/api/studio", "/api/connect", "/api/session",
      "/control/shutdown", "/relay/v1/pull", "/.env", "/checkpoints/model.safetensors"]) {
      const response = await fetch(publicOrigin + path, {redirect: "error", signal: AbortSignal.timeout(8000)});
      const allowed = ["/", "/api/v1/info", "/theme.css"].includes(path);
      assert.equal(response.status, allowed ? 200 : 404, path);
      evidence.security[path] = response.status;
    }
    for (const [label, headers, body, expected, path] of [
      ["bad_origin", {...originHeaders, Origin: "https://example.org"}, "{}", 403, "device"],
      ["bad_json", originHeaders, "{", 400, "device"],
      ["oversized_body", originHeaders, "x".repeat(33000), 400, "device"],
      ["native_route", originHeaders, "{}", 404, "native"],
    ]) {
      const response = await fetch(publicOrigin + "/api/v1/" + path, {method: "POST", headers, body});
      assert.equal(response.status, expected, label);
      evidence.security[label] = response.status;
    }
  }

  await api("/api/connect/pause_run", {paused: true});
  const invite = (node, label, audience) => api("/api/connect/create",
    {node, label, audience, mode: "browser", workload: "linear_fp64", expires: 300, duty: 60, seconds: 120});
  const first = await invite("worker_a", "Founder browser QA", "local");
  await admin.getByLabel("Device name", {exact: true}).fill("Participant browser QA");
  await admin.getByLabel("Training slot").selectOption("worker_b");
  await admin.getByLabel("Access route").selectOption(internet ? "peer" : "local");
  await admin.getByRole("button", {name: "Create invitation"}).click();
  const visibleLink = admin.getByLabel("One-time invitation link");
  await visibleLink.waitFor();
  const second = {link: await visibleLink.inputValue(), id: (await snapshot()).devices.find((row) => row.node === "worker_b").id};
  const laptop = await browser.newContext({viewport: {width: 920, height: 800}});
  const phone = await browser.newContext({viewport: {width: 390, height: 844}, isMobile: true, hasTouch: true});
  const local = await participant(first, "Founder browser QA", laptop);
  let remote = await participant(second, "Participant browser QA", phone);
  if (internet) {
    const join = new URL(second.link);
    const replay = await fetch(join.origin + "/api/v1/redeem", {method: "POST",
      headers: {Origin: join.origin, "Content-Type": "application/json"},
      body: JSON.stringify({invitation: new URLSearchParams(join.hash.slice(1)).get("invite"),
        device: randomBytes(32).toString("hex"), name: "Replay QA", consent: true})});
    assert.equal(replay.status, 403);
    evidence.security.used_invitation_replayed = replay.status;
  }
  for (const item of [first, second]) await api("/api/connect/approve", {id: item.id});
  for (const page of [local, remote]) await page.locator("#consent").check();
  if (!internet) await capture(remote, "worker-mobile");

  const connect = async (page, name = "Connect") => {
    await page.bringToFront();
    await page.getByRole("button", {name, exact: true}).click();
    await page.getByText("Connected. Waiting for an assigned batch.").waitFor();
  };
  await connect(remote);
  await remote.getByRole("button", {name: "Pause", exact: true}).click();
  const remoteRow = async () => (await snapshot()).devices.find((item) => item.id === second.id);
  await until(async function browserPaused() { return !(await remoteRow()).connected; });
  evidence.reliability.pause = true;
  await connect(remote, "Resume");
  await remote.close({runBeforeUnload: true});
  await until(async function browserClosed() { return !(await remoteRow()).connected; });
  evidence.reliability.tab_closure = true;
  remote = await phone.newPage();
  const participantOrigin = internet ? publicOrigin : new URL(second.link).origin;
  await remote.goto(participantOrigin);
  await remote.locator("#consent").check();
  await connect(local);
  const claimRoute = "**/api/v1/worker/claim";
  await remote.route(claimRoute, async (route) => {
    await delay(450);
    await route.abort("internetdisconnected");
  });
  await connect(remote);
  await remote.getByRole("button", {name: "Resume", exact: true}).waitFor();
  await remote.unroute(claimRoute);
  await until(async function disconnectedAfterInterruption() { return !(await remoteRow()).connected; });
  await connect(remote, "Resume");
  evidence.reliability.interrupted_request_reconnected = true;
  assert.equal((await remoteRow()).device_id, second.id);
  evidence.reliability.identity_after_reconnect = true;
  await api("/api/connect/pause_run", {paused: false});
  const complete = await until(async function fiveCommittedRounds() {
    const current = await snapshot();
    return current.round === 5 && current;
  }, 55000);
  const ledger = JSON.parse(execFileSync(python, ["scripts/verify_rudra_connect.py", "ledger", resolve("runs", runName)],
    {windowsHide: true, encoding: "utf8"}));
  assert.equal(ledger.rounds, 5);
  assert.equal(ledger.updates, 10);
  assert(ledger.parameter_max_abs_diff <= 1e-12);
  for (const row of complete.devices) assert(row.contribution.committed > 0);
  evidence.ledger = ledger;
  evidence.contributions = complete.devices.map((row) => ({
    alias: row.label, route: row.audience, accepted: row.contribution.accepted, committed: row.contribution.committed,
    samples: row.contribution.samples, upload: row.upload, download: row.download,
    rounds: Object.keys(row.contribution.by_round).length,
  }));
  await api("/api/connect/rename", {id: second.id, name: "Participant browser QA renamed"});
  const renamed = await remoteRow();
  assert.equal(renamed.device_id, second.id);
  assert.equal(renamed.contribution.samples, complete.devices.find((row) => row.id === second.id).contribution.samples);
  evidence.reliability.alias_preserves_contribution = true;

  if (internet) {
    await api("/api/connect/internet", {enabled: false});
    await until(async function tunnelStopped() { return (await snapshot()).internet_pilot.state === "idle"; });
    const stopped = await until(async function originClosed() {
      try {
        const response = await fetch(publicOrigin + "/api/v1/info", {signal: AbortSignal.timeout(3000)});
        return response.status >= 400 && response.status;
      } catch {
        return "connection unavailable";
      }
    });
    evidence.security.after_shutdown = stopped;
    assert.equal((await remoteRow()).status, "revoked");
  }

  await choose("Devices");
  await admin.getByRole("heading", {name: "Participant browser QA renamed"}).waitFor();
  if (!internet) await capture(admin, "studio-devices");
  await admin.getByRole("button", {name: "View device details"}).first().click();
  await admin.getByRole("heading", {name: "Daily committed samples (UTC)"}).waitFor();
  if (!internet) await capture(admin, "studio-device-detail");
  await admin.getByRole("button", {name: "Close device details"}).click();
  await choose("Network");
  await admin.getByRole("heading", {name: "Network throughput"}).waitFor();
  if (!internet) await capture(admin, "studio-network");
  await choose("Connect");
  await admin.getByRole("button", {name: "Create invitation"}).waitFor();
  if (!internet) await capture(admin, "studio-connect");

  await Promise.all([laptop.close(), phone.close()]);
  if (!internet) {
    await admin.getByRole("link", {name: "ARJUN Chat"}).click();
    await admin.getByRole("heading", {name: "ARJUN", exact: true}).waitFor();
    const prompt = admin.getByLabel("Your prompt");
    await prompt.fill("def sum_values(items):");
    await admin.getByRole("button", {name: "Send", exact: true}).click();
    await admin.locator(".message.model p").filter({hasText: /\S/}).waitFor({timeout: 40000});
    await until(async function generationFinished() { return !(await api("/api/studio")).activity.generation; });
    evidence.inference = {streamed: true, model_characters: (await admin.locator(".message.model p").textContent()).length};
    await capture(admin, "arjun-chat");
    await admin.getByRole("link", {name: "RUDRA Studio"}).click();
  }

  await choose("Training");
  await admin.getByRole("button", {name: "Start bounded run"}).waitFor();
  if (!internet) {
    if (process.env.RUDRA_QA_STUDIO_STATE) {
      await admin.getByRole("heading", {name: "Training loss by step"}).first().waitFor();
    } else {
      await admin.locator("#training-runs").waitFor();
    }
    await capture(admin, "studio-training");
  }
  await choose("Overview");
  await admin.getByRole("heading", {name: "Committed rounds"}).waitFor();
  if (!internet) {
    await capture(admin, "studio-overview");
    await admin.setViewportSize({width: 390, height: 844});
    await choose("Overview");
    await admin.getByRole("heading", {name: "Committed rounds"}).waitFor();
    await capture(admin, "studio-overview-mobile");
    await admin.getByRole("button", {name: "Dark mode"}).click();
    assert.equal(await admin.locator("html").getAttribute("data-theme"), "dark");
  }
  assert.deepEqual(errors, []);
  evidence.result = "passed";
} catch (error) {
  evidence.result = "failed";
  evidence.error = String(error.message).replaceAll(/https:\/\/[a-z0-9-]+\.trycloudflare\.com(?:\/[^\s]*)?/gi, "[temporary origin]");
  process.exitCode = 1;
} finally {
  await browser?.close();
  try { await stopStudio(); } finally {
    if (studioProcess.exitCode === null) studioProcess.kill();
    await writeFile(resolve(output, "evidence.json"), JSON.stringify(evidence, null, 2) + "\n");
    console.log(evidence.result === "passed" ? "Browser evidence captured." : evidence.error);
  }
}

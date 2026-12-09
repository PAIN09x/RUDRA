// Verify the production browser and gateway with a dedicated, disposable run.
import assert from "node:assert/strict";
import {spawn, execFileSync} from "node:child_process";
import {randomBytes} from "node:crypto";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import {request as httpsRequest} from "node:https";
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
let participantBrowser;
let url;
let admin;
let publicOrigin;
let publicAddress;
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
  await page.screenshot({path: resolve(output, name + ".png"), animations: "disabled",
    fullPage: ["studio-training", "hotfix-live-contribution"].includes(name)});
  (evidence.viewports ??= {})[name] = dimensions;
}

async function select(page, label, option) {
  const dropdown = page.getByRole("combobox", {name: label, exact: true});
  await dropdown.click();
  await page.getByRole("option", {name: option, exact: true}).click();
}

async function publicRequest(path, options = {}) {
  if (!publicAddress) return fetch(publicOrigin + path, options);
  return new Promise((resolve, reject) => {
    const headers = {...options.headers};
    if (options.body !== undefined) headers["Content-Length"] = Buffer.byteLength(options.body);
    const request = httpsRequest(publicOrigin + path, {method: options.method, headers,
      signal: options.signal || AbortSignal.timeout(8000), family: 4,
      lookup: (_host, _options, callback) => callback(null, publicAddress, 4)}, (response) => {
      response.resume();
      resolve({status: response.statusCode});
    });
    request.on("error", reject);
    request.end(options.body);
  });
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
  const invite = (node, label, audience) => api("/api/connect/create",
    {node, label, audience, mode: "browser", workload: "linear_fp64", expires: 300, duty: 60, seconds: 120});
  await assert.rejects(invite("worker_b", "Before readiness", "peer"), /HTTPS route is unavailable/);
  evidence.security.invitation_requires_readiness = true;
  if (internet) {
    await startPilot.click();
  }
  await admin.getByRole("button", {name: "Open Connect", exact: true}).click();
  if (internet) {
    let previousState;
    const route = await until(async function publicReadiness() {
      const current = (await snapshot()).internet_pilot;
      const key = `${current.attempt} ${current.state}`;
      if (key !== previousState) {
        console.log(`Internet Pilot ${key}`);
        (evidence.connection_states ??= []).push(key);
        previousState = key;
      }
      evidence.dns = current.dns;
      if (current.state === "failed") throw new Error(current.message);
      return current.origin && current;
    }, 270000);
    publicOrigin = route.origin;
    assert.equal(route.edge_registered, true);
    evidence.dns = route.dns;
    evidence.tunnel_attempt = route.attempt;
    evidence.tunnel_rss_at_readiness_mib = route.tunnel_rss_mib;
    await admin.getByText("Ready · Public HTTPS and certificate verified.", {exact: false}).waitFor();
    await capture(admin, "hotfix-internet-ready");
    if (route.dns.path === "public DNS fallback") {
      const hostname = new URL(publicOrigin).hostname;
      const records = await fetch(`https://dns.google/resolve?name=${hostname}&type=A`, {signal: AbortSignal.timeout(8000)});
      const dns = await records.json();
      publicAddress = dns.Answer?.find((record) => record.type === 1)?.data;
      assert.match(publicAddress || "", /^\d{1,3}(\.\d{1,3}){3}$/);
      // Keep the original HTTPS hostname and certificate checks. This override is scoped to the QA browser.
      participantBrowser = await chromium.launch({headless: true, executablePath: process.env.RUDRA_QA_CHROME,
        chromiumSandbox: true, args: [`--host-resolver-rules=MAP ${hostname} ${publicAddress}`]});
      evidence.public_verification_dns = "Application-local public DNS, TLS certificate identity retained";
    }
    const originHeaders = {"Origin": publicOrigin, "Content-Type": "application/json"};
  for (const path of ["/", "/api/v1/info", "/theme.css", "/dropdown.js", "/api/studio", "/api/connect", "/api/connect/report", "/api/session",
      "/control/shutdown", "/relay/v1/pull", "/.env", "/checkpoints/model.safetensors"]) {
      const response = await publicRequest(path, {redirect: "error", signal: AbortSignal.timeout(8000)});
      const allowed = ["/", "/api/v1/info", "/theme.css", "/dropdown.js"].includes(path);
      assert.equal(response.status, allowed ? 200 : 404, path);
      evidence.security[path] = response.status;
    }
    for (const [label, headers, body, expected, path] of [
      ["bad_origin", {...originHeaders, Origin: "https://example.org"}, "{}", 403, "device"],
      ["bad_json", originHeaders, "{", 400, "device"],
      ["oversized_body", originHeaders, "x".repeat(33000), 400, "device"],
      ["native_route", originHeaders, "{}", 404, "native"],
    ]) {
      const response = await publicRequest("/api/v1/" + path, {method: "POST", headers, body});
      assert.equal(response.status, expected, label);
      evidence.security[label] = response.status;
    }
  }

  await api("/api/connect/pause_run", {paused: true});
  const first = await invite("worker_a", "Founder browser QA", "local");
  await admin.getByLabel("Device name", {exact: true}).fill("Participant browser QA");
  const trainingSlot = admin.getByRole("combobox", {name: "Training slot"});
  await trainingSlot.focus();
  await trainingSlot.press("ArrowDown");
  const selected = admin.getByRole("option", {name: "Worker A", exact: true});
  assert.equal(await selected.evaluate((item) => getComputedStyle(item).backgroundColor), "rgb(227, 243, 233)");
  await trainingSlot.press("ArrowDown");
  await capture(admin, "hotfix-green-dropdown");
  await trainingSlot.press("Escape");
  assert.equal(await trainingSlot.textContent(), "Worker A");
  assert(await trainingSlot.evaluate((item) => item === document.activeElement));
  await trainingSlot.press("ArrowDown");
  await trainingSlot.press("End");
  await trainingSlot.press("Enter");
  assert.equal(await trainingSlot.textContent(), "Worker B");
  evidence.keyboard_dropdown = true;
  await select(admin, "Access route", internet ? "Approved HTTPS gateway" : "This computer");
  await select(admin, "Invitation expires after", "15 minutes");
  await select(admin, "Maximum compute session", "15 minutes");
  await admin.getByRole("button", {name: "Create invitation"}).click();
  const visibleLink = admin.getByLabel("One-time invitation link");
  await visibleLink.waitFor();
  const second = {link: await visibleLink.inputValue(), id: (await snapshot()).devices.find((row) => row.node === "worker_b").id};
  const laptop = await browser.newContext({viewport: {width: 920, height: 800}});
  const phone = await (participantBrowser || browser).newContext({viewport: {width: 390, height: 844}, isMobile: true, hasTouch: true});
  const local = await participant(first, "Founder browser QA", laptop);
  let remote = await participant(second, "Participant browser QA", phone);
  if (internet) {
    const join = new URL(second.link);
    const replay = await publicRequest("/api/v1/redeem", {method: "POST",
      headers: {Origin: join.origin, "Content-Type": "application/json"},
      body: JSON.stringify({invitation: new URLSearchParams(join.hash.slice(1)).get("invite"),
        device: randomBytes(32).toString("hex"), name: "Replay QA", consent: true})});
    assert.equal(replay.status, 403);
    evidence.security.used_invitation_replayed = replay.status;
  }
  for (const item of [first, second]) await api("/api/connect/approve", {id: item.id});
  for (const page of [local, remote]) await page.locator("#consent").check();
  const duration = remote.getByRole("combobox", {name: "Selected compute session"});
  assert.equal(await duration.textContent(), "15 minutes");
  await duration.tap();
  assert.equal(await remote.getByRole("option").count(), 7);
  assert.equal(await duration.evaluate((item) => getComputedStyle(item).webkitTapHighlightColor), "rgba(0, 0, 0, 0)");
  await capture(remote, "hotfix-worker-mobile-dropdown");
  await remote.getByRole("option", {name: "10 minutes", exact: true}).tap();
  await remote.getByRole("button", {name: "Connect", exact: true}).tap();
  await remote.getByText("Confirm consent for the selected longer session.").waitFor();
  await select(remote, "Selected compute session", "15 minutes");
  await remote.locator("#extended-consent").check();
  await remote.locator("#start").click();
  const remoteRow = async () => (await snapshot()).devices.find((item) => item.id === second.id);
  await until(async function fifteenMinuteConsent() { return (await remoteRow()).session_seconds === 900; });
  assert((await remoteRow()).session_remaining > 880);
  evidence.reliability.fifteen_minute_session_seconds = 900;
  await remote.locator("#pause").click();
  await until(async function longSessionStopped() { return !(await remoteRow()).connected; });
  await choose("Devices");
  await admin.locator('[data-device="' + second.id + '"]').click();
  const details = admin.locator("#device-dialog");
  await details.getByRole("button", {name: "Session", exact: true}).click();
  assert.equal(await details.locator(".dropdown-trigger").count(), 1);
  await select(admin, "Maximum compute session", "60 minutes");
  if (internet) await details.getByText("This compute limit exceeds the remaining gateway window.").waitFor();
  await details.getByRole("button", {name: "Update session policy"}).click();
  await details.getByText("60 minutes at 25%", {exact: true}).waitFor();
  await remote.locator("#policy-consent").waitFor();
  assert.equal((await remoteRow()).seconds, 900);
  await details.getByRole("button", {name: "Renew authorization"}).click();
  await until(async function longerAuthorization() { return (await remoteRow()).enrolled_until > Date.now() / 1000 + 3600; });
  await remote.locator("#policy-consent").check();
  await select(remote, "Selected compute session", "60 minutes");
  if (internet) await remote.getByText("This compute session exceeds the remaining gateway window.", {exact: false}).waitFor();
  await remote.locator("#extended-consent").check();
  await remote.getByRole("button", {name: "Resume", exact: true}).click();
  await until(async function approvedIncrease() { return (await remoteRow()).session_seconds === 3600; });
  await details.getByText("60 minutes", {exact: true}).first().waitFor();
  evidence.reliability.policy_review_and_automatic_refresh = true;
  if (internet) await capture(remote, "worker-gateway-warning");
  await capture(admin, "studio-remote-session");
  await details.getByRole("button", {name: "Pause worker"}).click();
  await remote.getByText("Computation paused by the founder for this device.", {exact: true}).waitFor();
  await details.getByRole("button", {name: "Request resume"}).click();
  await remote.getByText("The founder requested that you resume.", {exact: false}).waitFor();
  assert.equal((await remoteRow()).connected, false);
  await details.getByRole("button", {name: "Renew authorization"}).click();
  await details.getByRole("button", {name: "Close device details"}).click();
  await select(remote, "Selected compute session", "2 minutes");
  if (!internet) await capture(remote, "worker-mobile");

  const connect = async (page, name = "Connect") => {
    await page.bringToFront();
    await page.getByRole("button", {name, exact: true}).click();
    await page.getByText("Connected", {exact: true}).waitFor();
  };
  await remote.clock.install();
  await connect(remote, "Resume");
  await remote.clock.fastForward(120_000);
  await remote.getByText("Session time limit reached.", {exact: false}).waitFor();
  assert.equal(await remote.locator("#remaining").textContent(), "0:00");
  evidence.reliability.expiry_manual_resume = true;
  await connect(remote, "Resume");
  await remote.getByRole("button", {name: "Pause", exact: true}).click();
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
  await select(remote, "Selected compute session", "2 minutes");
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
  for (const row of complete.devices) {
    assert.equal(row.contribution.committed, 5);
    assert.equal(Object.keys(row.contribution.by_round).length, 5);
  }
  evidence.ledger = ledger;
  evidence.contributions = complete.devices.map((row) => ({
    alias: row.label, route: row.audience, accepted: row.contribution.accepted, committed: row.contribution.committed,
    samples: row.contribution.samples, upload: row.upload, download: row.download,
    rounds: Object.keys(row.contribution.by_round).length,
  }));
  await remote.getByText("Training complete. The coordinator committed all rounds.").waitFor();
  const remoteTotals = complete.devices.find((row) => row.id === second.id).contribution;
  assert.equal(Number((await remote.locator("#committed-samples").textContent()).replace(/\D/g, "")), remoteTotals.samples);
  assert.equal(Number(await remote.locator("#accepted-updates").textContent()), remoteTotals.accepted);
  assert.equal(Number(await remote.locator("#completed-assignments").textContent()), remoteTotals.accepted);
  assert(await remote.locator("#compute-history i").count() > 0);
  await capture(remote, "hotfix-live-contribution");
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
        const response = await publicRequest("/api/v1/info", {signal: AbortSignal.timeout(3000)});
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
  await admin.locator('[data-device="' + second.id + '"]').click();
  await details.getByRole("button", {name: "Contribution", exact: true}).click();
  await details.getByRole("heading", {name: "Committed samples by round"}).waitFor();
  await capture(admin, "studio-remote-contribution");
  const download = admin.waitForEvent("download");
  await details.getByRole("button", {name: "Export device JSON"}).click();
  const report = JSON.parse(await readFile(await (await download).path(), "utf8"));
  assert.equal(report.devices[0].contribution.samples, remoteTotals.samples);
  assert.equal(report.devices[0].device_id, second.id);
  assert.equal(report.round, 5);
  assert(report.devices[0].sessions.some((session) => session.seconds === 900));
  assert(report.devices[0].latency.length > 0);
  evidence.reliability.sanitized_report = true;
  await details.getByRole("button", {name: "Connection Details", exact: true}).click();
  await details.getByRole("heading", {name: "Reported request latency"}).waitFor();
  await capture(admin, "studio-remote-connection");
  await details.getByRole("button", {name: "Hardware", exact: true}).click();
  await admin.setViewportSize({width: 390, height: 844});
  await capture(admin, "studio-remote-mobile");
  await admin.setViewportSize({width: 1440, height: 1000});
  await details.getByRole("button", {name: "Close device details"}).click();
  await choose("Network");
  await admin.getByRole("heading", {name: "Network throughput"}).waitFor();
  if (!internet) await capture(admin, "studio-network");
  await choose("Connect");
  await admin.getByRole("button", {name: "Create invitation"}).waitFor();
  if (!internet) await capture(admin, "studio-connect");

  await Promise.all([laptop.close(), phone.close()]);
  await admin.getByRole("link", {name: "ARJUN Chat"}).click();
  await admin.getByRole("heading", {name: "ARJUN", exact: true}).waitFor();
  await select(admin, "Input mode", "Include recent turns");
  await admin.getByRole("button", {name: "Dark mode"}).click();
  const contextMode = admin.getByRole("combobox", {name: "Input mode", exact: true});
  await contextMode.click();
  assert.equal(await admin.getByRole("option", {name: "Include recent turns"}).evaluate((item) =>
    getComputedStyle(item).backgroundColor), "rgb(36, 67, 53)");
  await contextMode.press("Escape");
  await admin.getByRole("button", {name: "Light mode"}).click();
  await admin.getByRole("link", {name: "RUDRA Studio"}).click();
  evidence.arjun_dark_dropdown = true;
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
  await participantBrowser?.close();
  await browser?.close();
  try { await stopStudio(); } finally {
    if (studioProcess.exitCode === null) studioProcess.kill();
    await writeFile(resolve(output, "evidence.json"), JSON.stringify(evidence, null, 2) + "\n");
    console.log(evidence.result === "passed" ? "Browser evidence captured." : evidence.error);
  }
}

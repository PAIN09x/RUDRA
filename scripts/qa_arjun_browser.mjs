// Run the production UI against a real checkpoint using Chromium DevTools.
import {spawn, spawnSync} from "node:child_process";
import {existsSync} from "node:fs";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {setTimeout as wait} from "node:timers/promises";

const [executable, destination] = process.argv.slice(2);
if (!executable || !destination || !existsSync(executable)) {
  throw new Error("Supply the Chromium executable and a new directory under runs/.");
}
const output = path.resolve(destination);
await mkdir(output);
const profile = path.join(output, "browser-profile");
await mkdir(profile);
const clusterArg = process.argv.indexOf("--cluster");
if (clusterArg >= 0) {
  const run = process.argv[clusterArg + 1];
  if (!run || !/^[a-zA-Z0-9_/-]+$/.test(run)) throw new Error("Supply a cluster path relative to runs.");
  await mkdir(path.join(output, "server"));
  await writeFile(path.join(output, "server", "cluster.json"), JSON.stringify({mode: "private", run}));
}
const service = spawn(path.resolve(".venv/Scripts/python.exe"), [
  "-m", "indian_ai_lab.web.server", "--project-root", process.cwd(), "--state-root", path.join(output, "server"),
], {windowsHide: true});
let startup = "";
let serviceError = "";
service.stdout.on("data", (bytes) => { startup += bytes.toString(); });
service.stderr.on("data", (bytes) => { serviceError += bytes.toString().slice(0, 3000); });
const control = path.join(output, "server", "control.secret");
let browser;
let ws;

async function until(operation, limit = 18000) {
  const deadline = Date.now() + limit;
  while (Date.now() < deadline) {
    const answer = await operation();
    if (answer) return answer;
    await wait(125);
  }
  throw new Error("Browser QA operation timed out.");
}

try {
  const url = await until(() => {
    if (service.exitCode !== null) throw new Error(serviceError || "Local service did not start.");
    return startup.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  });
  const login = await until(() => startup.match(/Local sign-in key: ([A-Za-z0-9_-]+)/)?.[1]);
  const httpLogin = await fetch(url + "/api/login", {
    method: "POST", headers: {"Content-Type": "application/json", Origin: url},
    body: JSON.stringify({secret: login}),
  });
  if (!httpLogin.ok) throw new Error("QA sign-in failed.");
  const session = await httpLogin.json();
  const cookie = httpLogin.headers.get("set-cookie").split(";", 1)[0];
  const headers = {
    "Content-Type": "application/json", Origin: url, Cookie: cookie, "X-CSRF-Token": session.csrf,
  };
  const read = async (route) => {
    const response = await fetch(url + route, {headers});
    const value = await response.json();
    if (!response.ok) throw new Error(value.error);
    return value;
  };
  const post = async (route, data) => {
    const response = await fetch(url + route, {method: "POST", headers, body: JSON.stringify(data)});
    const value = await response.json();
    if (!response.ok) throw new Error(value.error);
    return value;
  };
  let training = null;
  if (process.argv.includes("--training")) {
    const scheduled = await post("/api/training/start", {model: "phase04_cpu", device: "cpu", steps: 24});
    await post("/api/training/stop", {});
    let peakTree = 0;
    const stopped = await until(async () => {
      const state = await read("/api/studio");
      peakTree = Math.max(peakTree, state.resources.tree_rss_mib);
      if (state.activity.exit_code === null) return null;
      const info = state.runs.find((item) => item.id === scheduled.id);
      if (!info?.checkpoint) throw new Error("Graceful training stop produced no committed checkpoint.");
      return info.metrics.step;
    }, 50000);
    await post("/api/training/start", {
      model: "phase04_cpu", device: "cpu", steps: stopped + 1, resume: scheduled.id,
    });
    const resumed = await until(async () => {
      const state = await read("/api/studio");
      peakTree = Math.max(peakTree, state.resources.tree_rss_mib);
      if (state.activity.exit_code === null) return null;
      const info = state.runs.find((item) => item.id === scheduled.id);
      if (info?.metrics.step !== stopped + 1) throw new Error("Resume did not commit the next step.");
      return {stopped_at: stopped, resumed_to: info.metrics.step, metrics: info.metrics};
    }, 50000);
    training = {...resumed, sampled_peak_tree_rss_mib: peakTree};
  }
  const initial = await fetch(url + "/api/studio", {headers}).then((response) => response.json());
  const prompt = "The village library";
  const chat = await fetch(url + "/api/chat", {method: "POST", headers, body: "{}"}).then((response) => response.json());
  const completion = await fetch(url + "/api/generate", {
    method: "POST", headers,
    body: JSON.stringify({
      id: chat.id, model: "phase04_cpu", prompt, max_new_tokens: 20, temperature: 0, top_k: 0, seed: 101,
    }),
  });
  if (!completion.ok) throw new Error((await completion.json()).error);
  const events = (await completion.text()).trim().split("\n").map(JSON.parse);
  const generated = events.find((event) => event.type === "complete");
  if (!generated || !events.some((event) => event.type === "token")) throw new Error("No actual stream completed.");
  const warm = await fetch(url + "/api/studio", {headers}).then((response) => response.json());
  const history = await post("/api/context", {id: chat.id, model: "phase04_cpu", prompt: "Next", max_new_tokens: 8, mode: "history"});
  if (!(history.history_tokens > 0 && history.output_budget >= 8 && history.prompt_tokens > 0)) {
    throw new Error("Stored turns were not included in the bounded conversation context.");
  }
  const cancelChat = await post("/api/chat", {});
  const pendingGeneration = await fetch(url + "/api/generate", {
    method: "POST", headers,
    body: JSON.stringify({
      id: cancelChat.id, model: "phase04_cpu", prompt, max_new_tokens: 110, temperature: 0, top_k: 0, seed: 101,
    }),
  });
  const streaming = pendingGeneration.body.getReader();
  const chunks = [];
  let sawToken = false;
  while (!sawToken) {
    const piece = await streaming.read();
    if (piece.done) throw new Error("The cancellation probe produced no token.");
    chunks.push(Buffer.from(piece.value));
    sawToken = Buffer.concat(chunks).includes(Buffer.from('"type": "token"'));
  }
  await post("/api/generate/stop", {id: cancelChat.id});
  for (;;) {
    const piece = await streaming.read();
    if (piece.done) break;
    chunks.push(Buffer.from(piece.value));
  }
  const stoppedGeneration = Buffer.concat(chunks).toString("utf8").trim().split("\n").map(JSON.parse)
    .find((event) => event.type === "complete");
  if (!stoppedGeneration?.stopped || stoppedGeneration.tokens < 1 || stoppedGeneration.tokens >= 110) {
    throw new Error("Stop did not cancel generation after streaming a token.");
  }
  await post("/api/chat/delete", {id: cancelChat.id});

  browser = spawn(executable, [
    "--headless=new", "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1",
    "--disable-background-networking", "--disable-extensions", "--mute-audio", "--no-first-run",
    "--no-default-browser-check", "--user-data-dir=" + profile, "about:blank",
  ], {windowsHide: true, stdio: "ignore"});
  const debugPort = await until(async () => {
    if (browser.exitCode !== null) throw new Error("Chromium exited before opening its localhost control socket.");
    try { return (await readFile(path.join(profile, "DevToolsActivePort"), "utf8")).split(/\r?\n/)[0]; }
    catch { return null; }
  });
  const target = await fetch("http://127.0.0.1:" + debugPort + "/json/list").then((response) => response.json());
  ws = new WebSocket(target.find((item) => item.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, {once: true});
    ws.addEventListener("error", reject, {once: true});
  });
  const pending = new Map();
  let sequence = 0;
  ws.addEventListener("message", ({data}) => {
    const message = JSON.parse(data);
    const handler = pending.get(message.id);
    if (handler) {
      pending.delete(message.id);
      if (message.error) handler.reject(new Error(message.error.message));
      else handler.resolve(message.result);
    }
  });
  function cdp(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = ++sequence;
      pending.set(id, {resolve, reject});
      ws.send(JSON.stringify({id, method, params}));
      const timeout = setTimeout(() => {
        if (pending.delete(id)) reject(new Error("DevTools timed out: " + method));
      }, 12000);
      timeout.unref();
    });
  }
  async function evaluate(expression) {
    const value = await cdp("Runtime.evaluate", {expression, awaitPromise: true, returnByValue: true});
    if (value.exceptionDetails) throw new Error("UI assertion failed: " + expression.slice(0, 200));
    return value.result.value;
  }
  await cdp("Page.enable");
  await cdp("Page.navigate", {url});
  await until(() => evaluate("document.readyState === 'complete' && typeof api === 'function'"));
  await evaluate("document.querySelector('[name=secret]').value=" + JSON.stringify(login) +
                 ";document.querySelector('#login-form').requestSubmit()");
  await until(async () => {
    const error = await evaluate("document.querySelector('#login-error').textContent");
    if (error) throw new Error("Browser login: " + error);
    return evaluate("document.querySelectorAll('.history-item').length > 0");
  });
  await evaluate("document.querySelector('.history-item button').click()");
  await until(() => evaluate("document.querySelector('.message.model p')?.textContent.length > 0"));
  await evaluate("document.querySelector('#information').click()");
  await until(() => evaluate("document.querySelector('#model-info').innerText.includes('705408')"));
  await evaluate("document.querySelector('#model-dialog').close()");
  await evaluate("document.querySelector('#settings').click()");
  await until(() => evaluate("document.querySelector('#settings-dialog').open"));
  await evaluate("document.querySelector('#settings-dialog').close()");
  await evaluate("document.querySelector('#new-chat').click()");
  await until(() => evaluate("document.querySelector('#intro') !== null"));
  await evaluate("document.querySelector('#search').value='The village';" +
                 "document.querySelector('#search').dispatchEvent(new Event('input'))");
  await until(() => evaluate("document.querySelectorAll('.history-item').length === 1"));
  await evaluate("document.querySelector('.history-item button').click()");
  await until(() => evaluate("document.querySelector('.message.model p')?.textContent.length > 0"));

  async function screenshot(name, width, height) {
    const mobile = width <= 700;
    await cdp("Emulation.setDeviceMetricsOverride", {width, height, deviceScaleFactor: 1, mobile});
    if (mobile) await evaluate("document.querySelector('#history-panel').hidden=true");
    await wait(250);
    if (await evaluate("document.documentElement.scrollWidth > innerWidth + 1")) throw new Error("Viewport overflow.");
    const image = await cdp("Page.captureScreenshot", {format: "png", captureBeyondViewport: false});
    await writeFile(path.join(output, name + ".png"), Buffer.from(image.data, "base64"));
  }
  await screenshot("arjun-1920x1080", 1920, 1080);
  await evaluate("document.querySelector('#theme').click()");
  await until(() => evaluate("document.documentElement.dataset.theme === 'dark'"));
  await screenshot("arjun-1366x768-dark", 1366, 768);
  await evaluate("document.querySelector('#theme').click()");
  await evaluate("document.querySelector('#nav-studio').click()");
  await until(() => evaluate("document.querySelector('#studio-content').innerText.includes('Available RAM')"));
  await screenshot("studio-tablet-820x1180", 820, 1180);
  if (clusterArg >= 0) {
    await evaluate("document.querySelector('button[data-tab=Network]').click()");
    await until(() => evaluate("Boolean(document.querySelector('#studio-content details'))"));
    await evaluate("document.querySelector('#studio-content details').open=true");
    await until(() => evaluate("document.querySelectorAll('.topology-node').length >= 3"));
    await screenshot("studio-worker-network", 1366, 900);
    await evaluate("[...document.querySelectorAll('#studio-content details > summary')].find(item => item.textContent === 'Host management').parentElement.open=true");
    await until(() => evaluate("document.querySelector('#studio-content button:disabled') !== null"));
    await screenshot("studio-host-management", 1366, 900);
  }
  await evaluate("document.querySelector('button[data-tab=Training]').click()");
  await until(() => evaluate("document.querySelector('#training-runs') !== null"));
  await screenshot("studio-training-center", 1366, 900);
  for (const name of ["Training", "Devices", "Network", "Datasets", "Models", "Research", "Reports"]) {
    await evaluate("document.querySelector('button[data-tab=" + name + "]').click()");
    await until(() => evaluate("Boolean(document.querySelector('#studio-content').children.length)"));
  }
  await evaluate("document.querySelector('button[data-tab=Tokenizer]').click()");
  await until(() => evaluate("Boolean(document.querySelector('#studio-content textarea'))"));
  await evaluate("document.querySelector('#studio-content textarea').value='Hindi हिन्दी';" +
                 "document.querySelector('#studio-content button').click()");
  await until(() => evaluate("document.querySelector('#studio-content pre').innerText.includes('true')"));
  await evaluate("document.querySelector('#nav-chat').click()");
  await screenshot("arjun-mobile-390x844", 390, 844);
  const recordArg = process.argv.indexOf("--record");
  if (recordArg >= 0) {
    const ffmpeg = process.argv[recordArg + 1];
    if (!ffmpeg || !existsSync(ffmpeg)) throw new Error("Provide the installed FFmpeg executable.");
    await cdp("Emulation.setDeviceMetricsOverride", {width: 1100, height: 740, deviceScaleFactor: 1, mobile: false});
    const frames = path.join(output, "walkthrough-frames");
    await mkdir(frames);
    let recording = true;
    const capture = (async () => {
      for (let frame = 0; recording && frame < 90; frame++) {
        const image = await cdp("Page.captureScreenshot", {format: "jpeg", quality: 80});
        await writeFile(path.join(frames, `${String(frame).padStart(3, "0")}.jpg`), Buffer.from(image.data, "base64"));
        await wait(145);
      }
    })();
    try {
      await wait(1100);
      await evaluate("document.querySelector('#theme').click()");
      await wait(1100);
      await evaluate("document.querySelector('#nav-studio').click()");
      for (const name of ["Overview", "Devices", "Network", "Training"]) {
        await evaluate(`document.querySelector('button[data-tab=${name}]').click()`);
        await wait(1250);
      }
    } finally {
      recording = false;
      await capture;
    }
    const encoded = spawnSync(ffmpeg, ["-loglevel", "error", "-framerate", "5", "-i", path.join(frames, "%03d.jpg"),
      "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32", path.join(output, "browser-walkthrough.webm")],
    {windowsHide: true, timeout: 30000});
    if (encoded.status !== 0) throw new Error("Walkthrough encoding failed: " + (encoded.stderr?.toString() || encoded.error));
  }
  let idle = null;
  if (process.argv.includes("--idle")) {
    await wait(61000);
    if (!(await read("/api/models")).every((item) => item.verified_step === undefined)) {
      throw new Error("The model remained resident past the idle deadline.");
    }
    idle = (await read("/api/studio")).resources;
  }
  await writeFile(path.join(output, "browser-qa.json"), JSON.stringify({
    browser: (await cdp("Browser.getVersion")).product, verified_url: url,
    checkpoints: ["sign-in", "history replay", "model information", "theme", "Studio navigation", "tokenizer round trip"],
    prompt, completion: generated.completion, tokens: generated.tokens, cancellation: stoppedGeneration.tokens,
    training,
    before_inference: initial.resources, after_inference: warm.resources, idle, history_context: history,
  }, null, 2));
  console.log("Browser QA passed. Screenshots and measured results saved in " + output);
} finally {
  if (browser?.exitCode === null) browser.kill();
  ws?.close();
  if (service.exitCode === null && existsSync(control)) {
    const state = JSON.parse(await readFile(control, "utf8"));
    if (startup.includes(state.url)) {
      await fetch(state.url + "/control/shutdown", {
        method: "POST", headers: {Authorization: "Bearer " + state.token},
      }).catch(() => {});
    }
  }
  if (service.exitCode === null) {
    await Promise.race([new Promise((resolve) => service.once("exit", resolve)), wait(4000)]);
    if (service.exitCode === null) service.kill();
  }
}

// Compare the registered debug decoder's actual QKV projection on WebGPU.
import assert from "node:assert/strict";
import {createServer} from "node:http";
import {readFile, writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {resolve} from "node:path";

const require = createRequire(import.meta.url);
const {chromium} = require(resolve(process.env.RUDRA_QA_PLAYWRIGHT));
const fixture = JSON.parse(await readFile(process.argv[2], "utf8"));
const operation = process.argv[4] ?? "qkv";
assert(["qkv", "rmsnorm"].includes(operation));
const code = await readFile(resolve("src/indian_ai_lab/connect/assets/decoder-projection-gpu.js"));
const server = createServer((request, response) => {
  if (request.url === "/decoder-projection-gpu.js") {
    response.setHeader("Content-Type", "text/javascript");
    response.end(code);
  } else {
    response.setHeader("Content-Type", "text/html");
    response.end("<!doctype html><title>RUDRA debug decoder WebGPU check</title>");
  }
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
let browser;
try {
  browser = await chromium.launch({headless: true, executablePath: process.env.RUDRA_QA_CHROME, chromiumSandbox: true});
  const page = await browser.newPage();
  await page.goto("http://127.0.0.1:" + server.address().port);
  const measured = await page.evaluate(async ({fixture, operation}) => {
    const {projectionExperiment, rmsNormExperiment} = await import("/decoder-projection-gpu.js");
    const experiment = operation === "rmsnorm" ? rmsNormExperiment : projectionExperiment;
    const controller = new AbortController();
    controller.abort();
    const aborted = await experiment(fixture, controller.signal).then(() => false, (error) => error.name === "AbortError");
    return {...await experiment(fixture, AbortSignal.timeout(30000)), aborted};
  }, {fixture, operation});
  assert(measured.pass && measured.aborted);
  await writeFile(process.argv[3], JSON.stringify({chrome: browser.version(), operation, ...measured}, null, 2));
  console.log(`WebGPU ${operation} forward and both backward gradients passed.`);
} finally {
  await browser?.close();
  server.close();
}

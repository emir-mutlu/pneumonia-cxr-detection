// Time the static demo's in-browser analysis (gate B2 of docs/preregistration_public_rad_dino.md).
//
//   node scripts/time_browser_demo.mjs <chromium.exe> <out.json> <label>=<url> [<label>=<url> ...] [--images 50]
//
// <chromium.exe>: a Chromium browser run headless (Microsoft Edge or Chrome) with a fresh profile
// next to <out.json>. Each <url> is a local static build made by scripts/check_browser_model.py,
// whose valimgs/ folder holds public RSNA validation PNGs and their Python probabilities. Labels are
// "<model>/<mode>", e.g. released/single_thread or candidate/four_threads.
//
// All runs share one browser session, in the order given; each opens its own tab, waits for the
// page's own model initialisation, analyses the first PNG once as a warm-up and then every PNG once.
// The time per image is BrowserEngine.analyse from call to result: decoding, the Pillow-identical
// resize, ONNX Runtime Web and the heat map. Pages are single-threaded unless the server sends the
// cross-origin isolation headers (then ONNX Runtime Web uses up to 4 threads). Writes the per-image
// times and probabilities to <out.json>; no image content.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const args = process.argv.slice(2);
const at = args.indexOf("--images");
const N = at >= 0 ? Number(args.splice(at, 2)[1]) : 50;
const [browserExe, outArg, ...runArgs] = args;
if (!browserExe || !outArg || !runArgs.length) {
  console.error("usage: node scripts/time_browser_demo.mjs <chromium.exe> <out.json> <label>=<url> ... [--images 50]");
  process.exit(2);
}
const outFile = resolve(outArg);
const runs = runArgs.map((a) => {
  const i = a.indexOf("=");
  return { label: a.slice(0, i), url: a.slice(i + 1) };
});
const PORT = 9333;
const BASE = `http://127.0.0.1:${PORT}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

const profile = join(dirname(outFile), "browser-profile");
mkdirSync(profile, { recursive: true });
const proc = spawn(
  browserExe,
  [
    "--headless=new",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${profile}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "about:blank",
  ],
  { stdio: "ignore" },
);

async function getJson(path, method = "GET") {
  for (let i = 0; i < 150; i++) {
    try {
      return await (await fetch(BASE + path, { method })).json();
    } catch {
      await sleep(200);
    }
  }
  throw new Error(`DevTools endpoint did not answer ${path}`);
}

/* One tab, driven through the Chrome DevTools Protocol. */
class Page {
  static async open(url) {
    const page = new Page(await getJson(`/json/new?${url}`, "PUT"));
    await page.connect();
    return page;
  }
  constructor(target) {
    this.target = target;
    this.nextId = 0;
    this.pending = new Map();
  }
  async connect() {
    this.ws = new WebSocket(this.target.webSocketDebuggerUrl);
    await new Promise((ok, fail) => {
      this.ws.onopen = ok;
      this.ws.onerror = fail;
    });
    this.ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      const p = m.id && this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      clearTimeout(p.timer);
      if (m.error) p.reject(new Error(JSON.stringify(m.error)));
      else p.resolve(m.result);
    };
    this.ws.onclose = () => {
      for (const p of this.pending.values()) p.reject(new Error("DevTools socket closed"));
      this.pending.clear();
    };
  }
  send(method, params = {}, timeoutMs = 30000) {
    return new Promise((ok, fail) => {
      const id = ++this.nextId;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        fail(new Error(`${method} timed out`));
      }, timeoutMs);
      this.pending.set(id, { resolve: ok, reject: fail, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async evaluate(expression, timeoutMs = 30000) {
    const r = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, timeoutMs);
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 800));
    return r.result.value;
  }
  async close() {
    try {
      this.ws.close();
    } catch {}
    await fetch(`${BASE}/json/close/${this.target.id}`).catch(() => {});
  }
}

const BENCH = `(async () => {
  const man = await fetch('valimgs/manifest.json', {cache: 'no-store'}).then(r => r.json());
  const blobs = [];
  for (const f of man.files.slice(0, ${N})) {
    blobs.push([f, await fetch('valimgs/' + f.file, {cache: 'no-store'}).then(r => r.blob())]);
  }
  const one = async ([f, blob]) => {
    const file = new File([blob], f.file, {type: 'image/png'});
    const t = performance.now();
    const out = await window.BrowserEngine.analyse(file);
    return {file: f.file, ms: out.inference_ms, wall: performance.now() - t, p: out.probability,
            p_onnx: f.p_onnx, p_torch: f.p_torch};
  };
  const warm = [await one(blobs[0])];
  const res = [];
  for (const b of blobs) res.push(await one(b));
  return {coi: self.crossOriginIsolated, threads: ort.env.wasm.numThreads,
          hardwareConcurrency: navigator.hardwareConcurrency,
          ortVersions: ort.env.versions || null, warm, res};
})()`;

const version = await getJson("/json/version");
const results = { browser: version.Browser, userAgent: version["User-Agent"], n_images: N, runs: [] };
try {
  for (const run of runs) {
    const page = await Page.open(run.url);
    try {
      const t0 = Date.now();
      let phase = null;
      while (phase !== "ready") {
        await sleep(500);
        phase = await page
          .evaluate(`typeof state !== "undefined" && state.engineStatus ? state.engineStatus.phase : null`)
          .catch(() => null);
        if (phase === "failed") throw new Error(`model failed to load: ${run.url}`);
        if (Date.now() - t0 > 600000) throw new Error(`timeout loading ${run.url}`);
      }
      const loadSeconds = (Date.now() - t0) / 1000;
      const bench = await page.evaluate(BENCH, 3600000);
      results.runs.push({ ...run, loadSeconds, ...bench });
      writeFileSync(outFile, JSON.stringify(results, null, 2));
      const w = median(bench.res.map((r) => r.wall));
      console.log(`${run.label}: ${bench.threads} thread(s), median ${w.toFixed(0)} ms per image, load ${loadSeconds} s`);
    } finally {
      await page.close();
    }
  }
} finally {
  proc.kill();
}

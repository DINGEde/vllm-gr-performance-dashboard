// Harness for the sglang comparison series on the vllm-gr dashboard.
//
// sglang.daily.v1 summaries ride the same payload and the same E2E trend charts
// as vllm-gr runs. The property worth pinning is that the two engines remain two
// separate series: the same date and scenario key still draws two markers at
// their own values, the sglang point gets its own legend and marker style, and
// sglang runs never enter the vllm-gr Model Runner picker or the run history.
//
// Synthetic runs on purpose: no dependency on runs/, which grows daily.
//
// Usage: node tests/render_sglang_series.mjs [--js=<path>]

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.join(HERE, "..");
const args = process.argv.slice(2);
const jsArg = args.find((arg) => arg.startsWith("--js="));
const jsPath = jsArg ? jsArg.slice("--js=".length) : path.join(REPO, "docs", "javascripts", "vllm-gr-dashboard.js");
const source = fs.readFileSync(jsPath, "utf8");

let failures = 0;
const check = (label, ok, detail = "") => {
  if (!ok) failures += 1;
  console.log(`  [${ok ? "OK  " : "FAIL"}] ${label}${detail ? `  -- ${detail}` : ""}`);
};

function loadInstrumented(code) {
  const marker = /(\n\}\)\(\);\s*)$/;
  if (!marker.test(code)) throw new Error("the dashboard IIFE no longer ends with `})();` -- update this harness");
  const instrumented = code.replace(
    marker,
    "\n  globalThis.__vgrTrend = { lineChart, initDashboard, isSglang, modelRunner, trendSeriesLabel };\n})();\n",
  );
  const sandbox = {
    document: { readyState: "complete", getElementById: () => null, addEventListener: () => {} },
    window: { location: { href: "https://example.invalid/vllm-gr/" }, innerHeight: 900, setDashboardScenarioOptions() {} },
    ResizeObserver: class { observe() {} },
    URL,
    console,
  };
  const context = vm.createContext(sandbox);
  vm.runInContext(instrumented, context, { filename: path.basename(jsPath) });
  if (!sandbox.__vgrTrend) throw new Error("lineChart was not exported -- harness splice failed");
  sandbox.__vgrTrend.document = sandbox.document;
  return sandbox.__vgrTrend;
}

const trend = loadInstrumented(source);
const META = { key: "e2el", label: "E2E miss", unit: "ms", measurement: "canonical" };
const dist = (mean) => ({ mean, std: 0, p50: mean, p90: mean, p95: mean, p99: mean, unit: "ms" });

const shared = {
  model: { id: "OpenOneRec/OneRec-1.7B" },
  dataset: { name: "OpenOneRec/OpenOneRec-RecIF", kind: "real", task: "video" },
  environment: {
    hardware: "L20",
    gpu: { count: 1, name: "NVIDIA L20", memory_mib: 46068, driver_version: "595.112.07" },
  },
};

const vllmRun = (date, mean) => ({
  ...shared,
  schema_version: "vllm-gr.daily.v1",
  environment: { ...shared.environment, runtime: { vllm_version: "0.34.0" } },
  run: { id: `daily-offline-${date}-2a5c7533-bw128-in1024-c1-mr-v2`, date },
  source: { repository: "vllm-gr", git_sha: "2a5c7533", git_subject: "vllm-gr daily" },
  scenario: {
    key: "bw128-in1024", name: "RecIF video · beam-128 · input-1024 · offline-c1",
    execution_mode: "offline", backend: "vllm-gr-offline", beam_search: true, n: 128,
    input_tokens_target: 1024, batch_size: 1, max_concurrency: 1, num_prompts: 100,
    pipeline_version: "beam-search-v1-async-final-output-pr396",
    server_args: { model_runner: "v2" },
    benchmark_args: { phase_definition: { version: "vllm-gr-canonical-beam-search-v1-e2e-v1" } },
  },
  results: { requests: { completed: 100, failed: 0 }, latency_ms: { e2el: dist(mean), e2el_hit: dist(mean / 2) } },
});

const sglangRun = (date, mean, hit) => ({
  ...shared,
  schema_version: "sglang.daily.v1",
  run: { id: `daily-sglang-${date}-654c3200-bw128-in1024-c1`, date },
  source: { repository: "sglang", git_sha: "654c320071", git_subject: "sglang 1.0.1.dev20261215+g654c320071" },
  environment: { ...shared.environment, runtime: { sglang_version: "1.0.1.dev20261215+g654c320071", torch_version: "2.15.0+cu132" } },
  scenario: {
    key: "bw128-in1024", name: "RecIF video · sglang beam-128 · input-1024 · offline-c1",
    execution_mode: "offline", backend: "sglang-offline", beam_search: true, n: 128,
    input_tokens_target: 1024, batch_size: 1, max_concurrency: 1, num_prompts: 100,
    pipeline_version: "sglang-trie-constrained-beam-v1",
    server_args: { engine: "sglang", max_new_tokens: 3 },
    benchmark_args: { phase_definition: { version: "sglang-trie-e2e-v1" } },
  },
  results: { requests: { completed: 100, failed: 0 }, latency_ms: { e2el: dist(mean), e2el_hit: dist(hit) } },
});

console.log("\n=== helpers ===");
check("isSglang recognises the sglang summary", trend.isSglang(sglangRun("2026-12-16", 140, 175)) === true);
check("isSglang leaves vllm-gr alone", trend.isSglang(vllmRun("2026-12-16", 120)) === false);
check("modelRunner keeps sglang out of v1/v2", trend.modelRunner(sglangRun("2026-12-16", 140, 175)) === "sglang");
check(
  "sglang legend label",
  trend.trendSeriesLabel(sglangRun("2026-12-16", 140, 175)) === "sglang · trie-constrained beam",
  trend.trendSeriesLabel(sglangRun("2026-12-16", 140, 175)),
);

console.log("\n=== chart with both engines on the same date and scenario ===");
const chart = trend.lineChart([vllmRun("2026-12-16", 120), sglangRun("2026-12-16", 140, 175)], "e2el", "mean", META);
check("chart produced", chart.startsWith("<svg"));
check("sglang legend shown", chart.includes("sglang · trie-constrained beam"));
check("sglang series styled", chart.includes("is-sglang"));
check("sglang marker carries the sglang version", chart.includes("sglang 1.0.1.dev20261215"));
check(
  "sglang point uses a square marker",
  chart.includes('<g class="vgr-point is-sglang"><rect '),
  chart.includes('<g class="vgr-point is-sglang"><rect ') ? "" : "sglang point is still a circle",
);
check(
  "sglang value label drawn",
  chart.includes('class="vgr-value-label is-sglang">140.0<'),
  chart.includes('class="vgr-value-label is-sglang">140.0<') ? "" : "sglang value label missing",
);
const titles = [...chart.matchAll(/<title>([^<]*)<\/title>/g)].map((match) => match[1]);
check("vllm-gr point keeps its own value", titles.some((title) => title.includes("vLLM 0.34.0") && title.includes("120.0 ms")), titles.join(" | "));
check("sglang point keeps its own value", titles.some((title) => title.includes("sglang 1.0.1") && title.includes("140.0 ms")), titles.join(" | "));
check("values not merged into one marker", chart.includes(">120.0<") && chart.includes(">140.0<"));

console.log("\n=== two dates draw the sglang line separately ===");
const lines = trend.lineChart([
  vllmRun("2026-12-15", 118), vllmRun("2026-12-16", 120),
  sglangRun("2026-12-15", 138, 175), sglangRun("2026-12-16", 140, 175),
], "e2el", "mean", META);
const segments = [...lines.matchAll(/<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)" class="vgr-trend-line([^"]*)"[^>]*><title>([^<]*)<\/title>/g)];
check("two series, two segments", segments.length === 2, `${segments.length} segments`);
check("one segment is the sglang series", segments.filter((match) => match[5].includes("is-sglang")).length === 1);
check(
  "no segment mixes the engines",
  segments.every((match) => match[6].includes("sglang") === match[5].includes("is-sglang")),
  segments.map((match) => match[6]).join(" | "),
);

console.log("\n=== sglang values remain labeled among several scenarios ===");
const other = vllmRun("2026-12-16", 60);
other.scenario = { ...other.scenario, key: "bw128-in512", name: "RecIF video · beam-128 · input-512 · offline-c1" };
const mixed = trend.lineChart([
  vllmRun("2026-12-16", 120), other,
  sglangRun("2026-12-15", 138, 175), sglangRun("2026-12-16", 140, 175),
], "e2el", "mean", META);
check("sglang labels still drawn when several scenario keys are present", mixed.includes('class="vgr-value-label is-sglang">140.0<'));

console.log("\n=== dashboard wiring ===");
const data = {
  schema_version: "vllm-gr.dashboard.v1",
  runs: [vllmRun("2026-12-16", 120), sglangRun("2026-12-16", 140, 175)],
  scenarios: [{
    key: "bw128-in1024", label: "RecIF video · beam-128 · input-1024 · offline-c1",
    beam_width: 128, input_tokens: 1024,
  }],
  core_metrics: [
    { key: "e2el", label: "E2E miss", unit: "ms", measurement: "canonical" },
    { key: "e2el_hit", label: "E2E hit", unit: "ms", measurement: "canonical" },
  ],
  diagnostic_metrics: [],
  diagnostic_metrics_by_release: {},
  metrics: [],
  percentiles: ["mean", "p50", "p90", "p95", "p99"],
};
const elements = new Map();
trend.document.getElementById = (id) => {
  if (!elements.has(id)) elements.set(id, {
    innerHTML: "", textContent: "", value: "", selectedOptions: [],
    addEventListener(event, callback) { this[event] = callback; },
    querySelector() { return { addEventListener() {}, getAttribute() { return null; }, setAttribute() {} }; },
    querySelectorAll() { return []; },
    getBoundingClientRect() { return { bottom: 80 }; },
  });
  return elements.get(id);
};
trend.initDashboard(data);
const runner = elements.get("vgr-model-runner");
check("runner picker lists only vllm-gr runners", !runner.innerHTML.toLowerCase().includes("sglang") && runner.value === "v2", `${runner.value} ${runner.innerHTML}`);
check("count reports the sglang series", elements.get("vgr-count").textContent.includes("sglang"), elements.get("vgr-count").textContent);
const core = elements.get("vgr-core-trend-grid").innerHTML;
check("core trend draws the vllm-gr series", core.includes("Model Runner V2"));
check("core trend overlays the sglang series", core.includes("is-sglang") && core.includes("sglang · trie-constrained beam"));
check("run history excludes sglang", !elements.get("vgr-run-history").innerHTML.includes("daily-sglang"));
check("selected run stays vllm-gr", elements.get("vgr-latest").innerHTML.includes("RecIF video · beam-128"), elements.get("vgr-latest").innerHTML.slice(0, 200));

console.log(failures ? `\nRESULT: ${failures} FAILED` : "\nRESULT: all checks passed");
process.exit(failures ? 1 : 0);

// Harness for the V1 trend-series start date in the vllm-gr dashboard.
//
// The trend charts drop persistent Beam Search points dated before 2026-09-18: the
// pipeline was measured on 09-17 while its stage definitions were still being
// settled, and every core metric exists on that date, so the point would draw
// as a full series beside the 09-18 caliber and read as movement that never
// happened.
//
// The rule is one predicate that BOTH grids reach through lineChart, so the
// property worth pinning is not "a date appears in the source" but the three
// consequences that fail independently:
//
//   1. the 09-17 V1 marker is gone,
//   2. the 09-17 LEGACY marker survives, and
//   3. the 09-17 axis tick survives because the legacy point still holds it.
//
// A filter that dropped the whole date, or the whole V1 series, would break
// (2) or (3) while still satisfying (1) -- which is exactly the bug a naive
// "no V1 09-17 point" assertion would wave through.
//
// Runs are synthetic on purpose: no dependency on runs/, which grows daily.
//
// Usage: node tests/render_trend_series.mjs [--js=<path>]
//
// Exit code is non-zero when any check fails, so it doubles as the negative
// control: with the start date reverted to 2026-09-17 the V1 marker must come
// back, and this file asserts that it does.

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.join(HERE, "..");

const V1_API = "beam_search_v1";
const BEAM_API = "beam_search";
const PERSISTENT_PIPELINE = "beam-search-v1-async-final-output-pr396";
const START_DATE = "2026-09-18";
// The literal the negative control rewrites in memory. Asserted present so a
// rename fails loudly here instead of silently disarming the control.
const START_DECLARATION = `const PERSISTENT_BEAM_TREND_START_DATE = "${START_DATE}";`;

const args = process.argv.slice(2);
const jsArg = args.find((arg) => arg.startsWith("--js="));
const jsPath = jsArg ? jsArg.slice("--js=".length) : path.join(REPO, "docs", "javascripts", "vllm-gr-dashboard.js");
const source = fs.readFileSync(jsPath, "utf8");

let failures = 0;
const check = (label, ok, detail = "") => {
  if (!ok) failures += 1;
  console.log(`  [${ok ? "OK  " : "FAIL"}] ${label}${detail ? `  -- ${detail}` : ""}`);
};

// --------------------------------------------------------------------------
// Load lineChart + the predicate out of the IIFE against a stub document.
// --------------------------------------------------------------------------
function loadInstrumented(code) {
  const marker = /(\n\}\)\(\);\s*)$/;
  if (!marker.test(code)) {
    throw new Error("the dashboard IIFE no longer ends with `})();` -- update this harness");
  }
  const instrumented = code.replace(
    marker,
    "\n  globalThis.__vgrTrend = { lineChart, initDashboard, trendSampleIsComparable, PERSISTENT_BEAM_TREND_START_DATE };\n})();\n",
  );
  const sandbox = {
    document: { readyState: "complete", getElementById: () => null, addEventListener: () => {} },
    window: {
      location: { href: "https://example.invalid/vllm-gr/" },
      innerHeight: 900,
      setDashboardScenarioOptions() {},
    },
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
check(
  "the start date is the one this harness assumes",
  trend.PERSISTENT_BEAM_TREND_START_DATE === START_DATE,
  `saw ${trend.PERSISTENT_BEAM_TREND_START_DATE}`,
);

// --------------------------------------------------------------------------
// Synthetic runs. Only the fields lineChart actually reads are populated:
// run.date for the axis, pipeline metadata for the series, and the canonical
// latency table for the value.
// --------------------------------------------------------------------------
const runOn = (date, api, mean, scenario = api === V1_API ? { pipeline_version: PERSISTENT_PIPELINE } : {}) => ({
  run: { id: `${date}-${api}`, date },
  scenario: { beam_api: api, ...scenario },
  results: { latency_ms: { e2el: { mean, p50: mean, p90: mean, p99: mean } } },
});

const META = { key: "e2el", label: "E2E miss", unit: "ms", measurement: "canonical" };

const markersOf = (svg) =>
  [...svg.matchAll(/<title>([^<]*)<\/title>/g)]
    .map((match) => match[1])
    .filter((title) => title.includes(" · ") && /^\d{4}-\d{2}-\d{2} · /.test(title));
const draws = (svg, prefix) => markersOf(svg).some((title) => title.startsWith(prefix));
// The marker title carries the runtime version ahead of the pipeline label;
// synthetic runs record no runtime, so the tooltip says so explicitly.
const VERSION_UNRECORDED = "Version unrecorded";
const pointTitle = (date, label) => `${date} · ${VERSION_UNRECORDED} · ${label}`;
const emptyState = (svg) => svg.includes("vgr-empty");

console.log("\n=== the predicate itself ===");
for (const [date, api, expected, scenario] of [
  ["2026-09-17", V1_API, false],
  ["2026-09-16", V1_API, false],
  [START_DATE, V1_API, true],
  ["2026-09-19", V1_API, true],
  ["2026-09-01", BEAM_API, true],
  ["2026-09-17", BEAM_API, true],
  [START_DATE, BEAM_API, true],
  ["2026-09-17", BEAM_API, false, { pipeline_version: PERSISTENT_PIPELINE }],
  ["2026-09-17", BEAM_API, false, { beam_execution_mode: "v1" }],
  [START_DATE, BEAM_API, true, { pipeline_version: PERSISTENT_PIPELINE }],
]) {
  const actual = trend.trendSampleIsComparable(runOn(date, api, 10, scenario));
  check(`${date} ${api} ${scenario ? JSON.stringify(scenario) : ""} -> comparable`, actual === expected, `expected ${expected}, got ${actual}`);
}

// --------------------------------------------------------------------------
// The three consequences, on one chart that carries both pipelines across the
// same three dates.
// --------------------------------------------------------------------------
const runs = [
  runOn("2026-09-16", "beam_search", 60.0),
  runOn("2026-09-17", "beam_search", 61.0),
  runOn(START_DATE, "beam_search", 62.0),
  runOn("2026-09-17", V1_API, 900.0),
  runOn(START_DATE, V1_API, 63.0),
];

console.log("\n=== the drawn chart ===");
const svg = trend.lineChart(runs, "e2el", "mean", META);
check("a chart was produced", !emptyState(svg) && svg.startsWith("<svg"), svg.slice(0, 60));
check("the 09-17 V1 marker is gone", !draws(svg, pointTitle("2026-09-17", "Model Runner V1")));
check("the 09-17 legacy marker survives", draws(svg, pointTitle("2026-09-17", "Legacy beam_search")));
check("the 09-18 V1 marker survives", draws(svg, pointTitle(START_DATE, "Model Runner V1")));
check(
  "the 09-17 axis tick survives",
  svg.includes(">09-17</text>"),
  "the legacy point must keep the date on the axis",
);
check(
  "the 09-17 legacy value is the legacy one, not the V1 one",
  !svg.includes("900.0"),
  "a collapsed V1 value would mean the two series were merged",
);
check(
  "the V1 series draws no segment",
  markersOf(svg).filter((title) => title === `Model Runner V1`).length <= 1,
  "one V1 point cannot make a line",
);

console.log("\n=== a scenario whose only V1 points are all too early ===");
const onlyEarly = [
  runOn("2026-09-17", V1_API, 900.0),
  runOn("2026-09-16", V1_API, 901.0),
];
const earlySvg = trend.lineChart(onlyEarly, "e2el", "mean", META);
check("falls back to the empty state", emptyState(earlySvg), earlySvg.slice(0, 70));
check("draws no marker", markersOf(earlySvg).length === 0);

console.log("\n=== legacy-only history is untouched ===");
const legacyOnly = [
  runOn("2026-09-16", "beam_search", 60.0),
  runOn("2026-09-17", "beam_search", 61.0),
  runOn(START_DATE, "beam_search", 62.0),
];
const legacySvg = trend.lineChart(legacyOnly, "e2el", "mean", META);
check("still draws", !emptyState(legacySvg));
check("keeps all three legacy markers", markersOf(legacySvg).length === 3, `${markersOf(legacySvg).length} markers`);

// --------------------------------------------------------------------------
// Negative control: revert the start date and the V1 point must reappear.
// Without this the checks above could pass on a chart that never had the point
// to begin with.
// --------------------------------------------------------------------------
console.log("\n=== negative control: start date reverted ===");
check("the declaration the control rewrites is still present", source.includes(START_DECLARATION));
const reverted = source.replace(
  START_DECLARATION,
  `const PERSISTENT_BEAM_TREND_START_DATE = "2026-09-17";`,
);
check("the revert actually changed the source", reverted !== source);
const revertedTrend = loadInstrumented(reverted);
const revertedSvg = revertedTrend.lineChart(runs, "e2el", "mean", META);
check(
  "the 09-17 V1 marker comes back",
  draws(revertedSvg, pointTitle("2026-09-17", "Model Runner V1")),
  "if it does not, the checks above were vacuous",
);
check(
  "and the 09-17 V1 value is the one that made this necessary",
  revertedSvg.includes("900.0"),
);

// Each runner must keep one line across the API rename.
const paired = [["2026-11-19", V1_API], ["2026-11-20", BEAM_API]].flatMap(([date, api]) => ["v1", "v2"].map((runner) => {
  const scenario = api === BEAM_API ? { beam_execution_mode: "v1", output_mode: "compact" } : undefined;
  const row = runOn(date, api, runner === "v1" ? 50 : 49, scenario);
  row.scenario.server_args = {model_runner: runner};
  row.results.latency_ms.e2el_hit = {mean: runner === "v1" ? 25 : 24};
  return row;
}));
for (const metric of ["e2el", "e2el_hit"]) {
  const svg = trend.lineChart(paired, metric, "mean", META);
  check(`${metric}: both runner legends`, svg.includes("Model Runner V1") && svg.includes("Model Runner V2"));
  check(`${metric}: four independent markers`, markersOf(svg).length === 4);
  check(`${metric}: renamed point keeps its V1 label`, draws(svg, pointTitle("2026-11-20", "Model Runner V1")));
  check(`${metric}: renamed point keeps its V2 label`, draws(svg, pointTitle("2026-11-20", "Model Runner V2")));
  check(`${metric}: renamed points introduce no legacy line`, !svg.includes("Legacy beam_search"));
  const segments = [...svg.matchAll(/<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)" class="vgr-trend-line[^>]*><title>/g)];
  check(`${metric}: two temporal segments`, segments.length === 2);
  check(`${metric}: unchanged measurement version keeps a solid line`, !svg.includes("stroke-dasharray"));
  check(`${metric}: no cross-runner connection`, segments.every(m => m[1] !== m[3] && m[2] === m[4]));
}
check("V2 E2E-only does not invent stage values", emptyState(trend.lineChart(paired.filter(r => r.scenario.server_args.model_runner === "v2"), "prefill", "mean", {...META, measurement: "stage"})));

// The first day with a comparison must not connect back to a constrained point.
for (const metric of ["e2el", "e2el_hit"]) {
  const rows = ["20", "21", "22"].map((day, i) => {
    const row = runOn("2026-12-" + day, V1_API, 50);
    row.environment = {hardware: "L20", runtime: {vllm_version: "0.36.0rc0"}};
    row.results.latency_ms[metric] = {p95: 50};
    if (i) row.results.latency_ms[metric + "_unconstrained"] = {p95: 33};
    return row;
  });
  const chart = trend.lineChart(rows, metric, "p95", META);
  check(metric + ": paired mode labels", chart.includes("Constrained") && chart.includes("Unconstrained"));
  check(metric + ": no invented history", markersOf(chart).length === 5);
  check(metric + ": separate mode segments", (chart.match(/class="vgr-trend-line[^"]*"><title>/g) || []).length === 3);
  check(metric + ": one blue segment", (chart.match(/class="vgr-trend-line is-unconstrained"><title>/g) || []).length === 1);
  rows[2].environment.runtime.vllm_version = "0.37.0";
  check(metric + ": no cross-release comparison line",
    !trend.lineChart(rows, metric, "p95", META).includes('class="vgr-trend-line is-unconstrained"><title>'));
}

// Exercise V2 as the default and verify that V1 history remains selectable.
const data = JSON.parse(fs.readFileSync(path.join(REPO, "docs", "vllm-gr-dashboard-data.json"), "utf8"));
// Include a newer V2 result even when the checked-in generated JSON predates
// collection. Keep its stage fields to verify explicit routing, not nulls.
for (const scenario of data.scenarios) {
  const original = data.runs.filter(run => run.scenario.key === scenario.key).at(-1);
  if (!original) continue;
  const v2 = structuredClone(original);
  v2.run.id += "-overlay-test-v2";
  v2.run.date = "2026-11-20";
  v2.scenario.beam_api = BEAM_API;
  v2.scenario.output_mode = "compact";
  v2.scenario.pipeline_version = PERSISTENT_PIPELINE;
  v2.scenario.server_args = {...v2.scenario.server_args, model_runner: "v2"};
  data.runs.push(v2);
}
const elements = new Map();
trend.document.getElementById = (id) => {
  if (!elements.has(id)) elements.set(id, {
    innerHTML: "", textContent: "", value: "", selectedOptions: [],
    addEventListener(event, callback) { this[event] = callback; },
    querySelector() { return { addEventListener() {} }; },
    querySelectorAll() { return []; },
    getBoundingClientRect() { return { bottom: 80 }; },
  });
  return elements.get(id);
};
trend.initDashboard(data);
const coreCards = elements.get("vgr-core-trend-grid").innerHTML.split('<article class="vgr-trend-card">').slice(1);
check("page keeps six core charts", coreCards.length === 6);
check("V2 is the default", elements.get("vgr-model-runner").value === "v2");
for (const id of ["vgr-diagnostic-trend-grid", "vgr-latest", "vgr-run-history"]) {
  check(`${id}: shows V2 results`, elements.get(id).innerHTML.includes("Model Runner V2"));
}
check("selected configuration is V2", /Model Runner<\/dt><dd>v2<\/dd>/i.test(elements.get("vgr-config").innerHTML));
check("selected configuration shows the actual renamed API", elements.get("vgr-config").innerHTML.includes("Beam API</dt><dd>beam_search</dd>"));
check("selected configuration shows the output mode", elements.get("vgr-config").innerHTML.includes("Beam output mode</dt><dd>compact</dd>"));
const runnerPicker = elements.get("vgr-model-runner");
runnerPicker.value = "v1";
runnerPicker.change();
check("V1 history remains selectable", !elements.get("vgr-run-history").innerHTML.includes("Model Runner V2"));

console.log(failures ? `\nRESULT: ${failures} FAILED` : "\nRESULT: all checks passed");
process.exit(failures ? 1 : 0);

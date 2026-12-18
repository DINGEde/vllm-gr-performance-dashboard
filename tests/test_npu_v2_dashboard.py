from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
SCRIPT = WORKTREE / "scripts" / "build_npu_v2_dashboard.py"
DASHBOARD_JS = WORKTREE / "docs" / "javascripts" / "npu-v2-dashboard.js"
DASHBOARD_CSS = WORKTREE / "docs" / "stylesheets" / "npu-v2-dashboard.css"

RAW_V2_SCHEMA = "vllm-gr.offline.raw.v2"
V2_DASHBOARD_SCHEMA = "npu-vllm-gr.dashboard.rawv2.v1"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_npu_v2_dashboard", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def dist(mean: float, spread: float = 0.1) -> dict:
    """A raw.v2 distribution object with the percentiles the page charts."""
    return {
        "mean": mean,
        "std": mean * spread,
        "p50": mean * 0.98,
        "p90": mean * 1.08,
        "p95": mean * 1.12,
        "p99": mean * 1.2,
        "unit": "ms",
    }


def synthetic_raw_v2() -> dict:
    """An additive NPU raw.v2 result: each state's e2e closes exactly.

    miss: prefill 50 (40 compute + 10 idle) + decode 38 (30 + 8) + host 12 = 100
    hit:  prefill 20 (15 + 5)        + decode 16 (12 + 4) + host  6 =  42
    """
    def cluster(prefix: str, values: dict[str, float]) -> dict:
        return {f"{prefix}{key}": dist(value) for key, value in values.items()}

    diagnostic = {}
    diagnostic.update(cluster("prefill_ms_", {"miss": 50.0, "hit": 20.0}))
    diagnostic.update(cluster("decode_ms_", {"miss": 38.0, "hit": 16.0}))
    diagnostic.update(cluster("prefill_gpu_compute_ms_", {"miss": 40.0, "hit": 15.0}))
    diagnostic.update(cluster("decode_gpu_compute_ms_", {"miss": 30.0, "hit": 12.0}))
    diagnostic.update(cluster("prefill_device_idle_ms_", {"miss": 10.0, "hit": 5.0}))
    diagnostic.update(cluster("decode_device_idle_ms_", {"miss": 8.0, "hit": 4.0}))
    diagnostic.update(cluster("prefill_dispatch_ms_", {"miss": 5.0, "hit": 3.0}))
    diagnostic.update(cluster("prefill_cpu_lead_ms_", {"miss": 7.0, "hit": 4.0}))
    diagnostic.update(cluster("host_overhead_ms_", {"miss": 12.0, "hit": 6.0}))
    diagnostic.update(cluster("prefill_output_consumed_ms_", {"miss": 38.0, "hit": 14.0}))
    # The diagnostic pass re-records E2E as the container that prefill + decode +
    # host overhead closes to, exactly like the GPU diagnostic block.
    diagnostic.update(cluster("e2e_ms_", {"miss": 100.0, "hit": 42.0}))

    return {
        "schema_version": RAW_V2_SCHEMA,
        "device": "npu",
        "beam_width": 8,
        "batch_size": 1,
        "input_length": 256,
        "model": "/models/qwen2.5-7b-instruct",
        "distributions": {
            "e2e_ms_miss": dist(100.0),
            "e2e_ms_hit": dist(42.0),
        },
        "diagnostic": {"distributions": diagnostic},
        "miss": {"e2e_ms": [100.0] * 4},
        "hit": {"e2e_ms": [42.0] * 4},
        "num_prompts": 20,
        "warmup_requests": 4,
        "completed": 20,
        "failed": 0,
        "aggregate_output_tokens": 1234,
        "duration_seconds": 40.0,
        "pair_duration_seconds": 30.0,
        "measurement_mode": "perf_counter_ns+npu.synchronize",
        "pipeline_version": "beam-search-v1-npu",
        "npu_beam_graph": {
            "captured_shapes": [[1, 8]],
            "fallbacks": 0,
            "full_dispatches": 0,
            "beam_graph_batch_size": 1,
            "beam_max_width": 8,
        },
        "engine_config": {
            "catalog_path": "/catalogs/qwen.catalog.json",
            "npu_execution": "graph",
            "constraint_table_backend": "npu",
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.9,
            "single_request": True,
        },
    }


def write_result(source: Path, result: dict) -> None:
    path = source / "run" / "npu-raw-v2.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(result), encoding="utf-8")


@pytest.mark.cpu_test
def test_dashboard_js_parses() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to parse-check the dashboard script")
    result = subprocess.run(
        [node, "--check", str(DASHBOARD_JS)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.cpu_test
def test_empty_source_produces_empty_page_and_snapshot(tmp_path: Path) -> None:
    builder = load_builder()
    source = tmp_path / "runs"
    source.mkdir()
    output = tmp_path / "docs"
    builder.write_dashboard([source], output, None)
    page = (output / "npu-vllm-gr-v2.md").read_text(encoding="utf-8")
    payload = json.loads((output / "npu-vllm-gr-v2-data.json").read_text(encoding="utf-8"))
    assert "No raw.v2 NPU artifacts found." in page
    assert 'id="npu-v2-dashboard"' in page
    # No controls or sections are emitted for an empty snapshot.
    assert 'id="npu-v2-scenario"' not in page
    assert 'id="npu-v2-stage-figure"' not in page
    assert payload["runs"] == []
    assert payload["schema_version"] == V2_DASHBOARD_SCHEMA
    assert payload["device"] == "Ascend 910B1"


@pytest.mark.cpu_test
def test_builder_generates_v2_page_and_payload(tmp_path: Path) -> None:
    builder = load_builder()
    source = tmp_path / "runs"
    write_result(source, synthetic_raw_v2())
    output = tmp_path / "docs"
    today = date.today().isoformat()
    builder.write_dashboard([source], output, today)

    page = (output / "npu-vllm-gr-v2.md").read_text(encoding="utf-8")
    payload = json.loads((output / "npu-vllm-gr-v2-data.json").read_text(encoding="utf-8"))

    assert payload["schema_version"] == V2_DASHBOARD_SCHEMA
    assert payload["device"] == "Ascend 910B1"
    assert len(payload["runs"]) == 1
    run = payload["runs"][0]
    assert run["date"] == today
    assert run["scenario_key"] == "b1-bw8-in256"
    assert run["distributions"]["e2e_ms_miss"]["mean"] == 100.0
    assert run["diagnostic_distributions"]["host_overhead_ms_miss"]["mean"] == 12.0
    assert run["graph"]["fallbacks"] == 0
    assert run["config"]["constraint_table_backend"] == "npu"
    assert "source" in run and run["source"].endswith("npu-raw-v2.json")
    # Canonical E2E and diagnostic e2e stay separate: the trend reads the former,
    # the stage figure reads the latter. The canonical block holds only the
    # miss/hit E2E pair; the prefill/decode cluster lives in the diagnostic block.
    assert set(run["distributions"]) == {"e2e_ms_miss", "e2e_ms_hit"}
    assert run["diagnostic_distributions"]["e2e_ms_miss"]["mean"] == 100.0
    assert run["diagnostic_distributions"]["prefill_ms_miss"]["mean"] == 50.0

    # Metric catalog is the single source of truth in the Python builder.
    assert {item["key"] for item in payload["core_metrics"]} == {
        "e2e_ms", "prefill_ms", "decode_ms",
    }
    # Canonical E2E is split into two single-series cards (miss and hit), and
    # the diagnostic prefill/decode cards are likewise split into miss/hit so
    # every core trend is a single cache-state series.
    assert [item["key"] for item in payload["core_metrics"]] == [
        "e2e_ms", "e2e_ms", "prefill_ms", "prefill_ms", "decode_ms", "decode_ms",
    ]
    assert [item.get("cache_state") for item in payload["core_metrics"]] == [
        "miss", "hit", "miss", "hit", "miss", "hit",
    ]
    assert [item["label"] for item in payload["core_metrics"]] == [
        "E2E MISS", "E2E HIT",
        "Prefill MISS", "Prefill HIT",
        "Decode MISS", "Decode HIT",
    ]
    assert {item["key"] for item in payload["diagnostic_metrics"]} == {
        "prefill_gpu_compute_ms", "decode_gpu_compute_ms",
        "prefill_device_idle_ms", "decode_device_idle_ms",
        "prefill_dispatch_ms", "prefill_cpu_lead_ms", "host_overhead_ms",
    }
    # NPU-compute and device-wait metrics lead the diagnostic grid.
    assert [item["key"] for item in payload["diagnostic_metrics"][:4]] == [
        "prefill_gpu_compute_ms", "decode_gpu_compute_ms",
        "prefill_device_idle_ms", "decode_device_idle_ms",
    ]
    assert payload["percentiles"] == ["mean", "p50", "p90", "p95", "p99"]

    # Page structure mirrors the GPU dashboard's sections.
    for section_id in (
        "npu-v2-dashboard", "npu-v2-latest", "npu-v2-daily-change", "npu-v2-config",
        "npu-v2-miss-hit-breakdown", "npu-v2-core-trend-grid",
        "npu-v2-diagnostic-trend-grid", "npu-v2-latency-grid", "npu-v2-beam-profile",
        "npu-v2-stage-figure", "npu-v2-run-history",
    ):
        assert f'id="{section_id}"' in page, section_id
    assert page.index('id="npu-v2-core-trend-grid"') < page.index(
        'id="npu-v2-diagnostic-trend-grid"'
    )
    assert "Metric definitions" in page
    assert "Run history" in page
    assert "Gray dashed lines" in page
    assert "Expand call history" not in page


@pytest.mark.cpu_test
def test_stage_figure_is_mean_only_and_additive(tmp_path: Path) -> None:
    js = DASHBOARD_JS.read_text(encoding="utf-8")
    # Additivity holds for means only, so the Statistic selector must not reach
    # the figure; the call must not thread `percentile` into it.
    assert "renderStageFigure(stageFigure, selected);" in js
    assert "renderStageFigure(stageFigure, selected, percentile)" not in js
    # The additivity gate must remain (see the suppression message contract).
    assert "prefill + decode + host overhead" in js
    assert "fails the additivity gate" in js
    # The stage palette lives in CSS, never in a `fill=` attribute. The JS names
    # the five fill slots and resolves them through the shared `vgr-stage-fill-*`
    # class template.
    assert "fill=" not in js
    for slot in ('["prefill-gpu"', '["decode-idle"', '["host"'):
        assert slot in js
    assert "vgr-stage-fill-" in js
    css = DASHBOARD_CSS.read_text(encoding="utf-8")
    # Device toggle is self-contained on the v2 page (does not depend on the
    # legacy npu-dashboard.css being loaded).
    assert ".npu-device-btn" in css and ".npu-device-toggle" in css
    # The SVG fill slots resolve against the shared GPU palette; the stage hex
    # values stay in vllm-gr-dashboard.css and are never re-inked into JS.
    shared_css = (WORKTREE / "docs" / "stylesheets" / "vllm-gr-dashboard.css").read_text(encoding="utf-8")
    for value in ("#0f766e", "#99f6e4", "#4338ca", "#c7d2fe", "#b45309"):
        assert value in shared_css


@pytest.mark.cpu_test
def test_mkdocs_registers_v2_assets_with_cache_buster() -> None:
    mkdocs_yml = (WORKTREE / "mkdocs.yml").read_text(encoding="utf-8")
    # Nav shows the GPU page and the v2 NPU page (now the only visible NPU
    # page); the legacy NPU page is hidden from the nav.
    assert "vllm-gr Performance: vllm-gr.md" in mkdocs_yml
    assert "vllm-gr NPU Performance: npu-vllm-gr-v2.md" in mkdocs_yml
    assert "NPU vllm-gr Performance: npu-vllm-gr.md" not in mkdocs_yml
    assert "NPU vllm-gr Performance (v2): npu-vllm-gr-v2.md" not in mkdocs_yml
    assert "not_in_nav:" in mkdocs_yml
    assert "npu-vllm-gr.md" in mkdocs_yml
    for asset in ("npu-v2-dashboard.js", "npu-v2-dashboard.css"):
        entries = [line for line in mkdocs_yml.splitlines() if asset in line]
        assert len(entries) == 1 and re.search(r"\?v=\d{8}-\d+", entries[0]), entries
    # Returning visitors keep the cached script: a fresh cache-buster ships new
    # renderer code under a new query string. Both the renderer script and the
    # stylesheet carry today's cache-buster; bump them together when either one
    # changes.
    assert "npu-v2-dashboard.js?v=20261218-3" in mkdocs_yml
    assert "npu-v2-dashboard.css?v=20261218-3" in mkdocs_yml


@pytest.mark.cpu_test
def test_v2_builder_leaves_legacy_artifacts_untouched(tmp_path: Path) -> None:
    builder = load_builder()
    source = tmp_path / "runs"
    write_result(source, synthetic_raw_v2())
    output = tmp_path / "docs"
    builder.write_dashboard([source], output, date.today().isoformat())
    # The v2 builder owns only the v2 snapshot and page; it must not emit the
    # legacy snapshot or page.
    assert (output / "npu-vllm-gr-v2-data.json").exists()
    assert (output / "npu-vllm-gr-v2.md").exists()
    assert not (output / "npu-vllm-gr-data.json").exists()
    assert not (output / "npu-vllm-gr.md").exists()
    # The legacy source files themselves remain present in the repo.
    for rel in (
        "docs/npu-vllm-gr.md",
        "docs/javascripts/npu-dashboard.js",
        "tools/daily_benchmark/npu_daily_runner.sh",
    ):
        assert (WORKTREE / rel).exists(), rel

@pytest.mark.cpu_test
def test_raw_v2_date_and_failures_survive_a_fresh_checkout(tmp_path):
    source = tmp_path / "vllm-gr-npu-v2" / "910B1" / "2026-12-16" / "OneRec"
    raw = synthetic_raw_v2()
    raw["diagnostic"] = {"num_prompts": 0, "distributions": {}, "unavailable": "no stage"}
    raw["npu_beam_graph"] = {"unavailable": "no counters"}
    write_result(source, raw)
    collect = load_builder().collect_raw_v2_points
    point, = collect([tmp_path], None)
    assert point["date"] == "2026-12-16"
    assert point["diagnostic_unavailable"] == "no stage"
    assert point["graph"] == {"unavailable": "no counters"}
    assert collect([tmp_path], "2026-12-17")[0]["date"] == "2026-12-17"


@pytest.mark.cpu_test
def test_render_measured_graph_and_missing_probe(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for dashboard rendering")
    source = tmp_path / "runs"
    raw = synthetic_raw_v2()
    raw["diagnostic"]["num_prompts"] = 4
    raw["npu_beam_graph"].update({
        "scope": "canonical", "verified": True, "full_dispatches": 16,
        "workers": [{"full_dispatches": 16, "expected": 16, "fallbacks": 0}],
    })
    write_result(source, raw)
    point, = load_builder().collect_raw_v2_points([source], "2026-12-16")
    # Exercise the shipped renderer without a browser or an npm dependency.
    script = """
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const src = fs.readFileSync(process.argv[1], "utf8");
const doc = { readyState: "loading", addEventListener() {} };
const ctx = { document: doc };
vm.runInNewContext(src.replace("  async function boot()",
    "  globalThis.test = {renderLatest, renderConfig, renderStageFigure, lineChart, " +
    "renderMissHitBreakdown, renderLatencyGrid, renderBeamProfile, renderTrendGrid, renderRunHistory}; async function boot()"), ctx);
const run = JSON.parse(fs.readFileSync(0, "utf8")), root = {};
ctx.test.renderLatest(root, run);
assert.match(root.innerHTML, /Decode graph · verified/);
assert.ok(root.innerHTML.includes("E2E cache · per batch · N/A"));
assert.ok(root.innerHTML.includes("Diagnostic cache · per request · N/A"));
function assertNA(metric) {
  assert.ok(root.innerHTML.includes("Avg " + metric + "</p><strong>NA</strong>"), metric);
}
assertNA("E2E HIT");
assertNA("E2E MISS");
const cache = {scope:"canonical", status:"verified", verified:true, pairs:4, observed_pairs:4,
  verified_pairs:4, tokens_per_side:4096, first_cached_tokens:0, repeat_cached_tokens:3584};
const measured = {...run, prefix_cache:cache, diagnostic_prefix_cache:{...cache,
  scope:"diagnostic", verified:false, status:"mismatch", verified_pairs:3, detail:"mixed_repeat_rows"}};
ctx.test.renderLatest(root, measured);
assert.ok(root.innerHTML.includes("E2E cache · per batch · verified · 4/4 pairs"));
assert.ok(root.innerHTML.includes("Diagnostic cache · per request · mismatch · 3/4 pairs"));
assert.match(root.innerHTML, /E2E MISS/);
assert.match(root.innerHTML, /E2E HIT/);
assertNA("Prefill HIT");
assertNA("Decode HIT");
assert.ok(root.innerHTML.includes("E2E HIT</p><strong>42.00 "));
ctx.test.renderStageFigure(root, measured);
assert.match(root.innerHTML, /MISS . HIT · NA/);
const good = {...measured, diagnostic_prefix_cache:{...cache, scope:"diagnostic"}};
for (const render of [ctx.test.renderLatest, ctx.test.renderLatencyGrid]) {
  render(root, good);
  for (const metric of ["E2E", "Prefill", "Decode"]) {
    for (const state of ["MISS", "HIT"]) assert.ok(root.innerHTML.includes(metric + " " + state));
  }
}
ctx.test.renderStageFigure(root, good);
assert.match(root.innerHTML, />HIT</);
assert.match(root.innerHTML, />MISS mean</);
ctx.test.renderMissHitBreakdown(root, good, "mean");
assert.match(root.innerHTML, />MISS<.*>HIT</);
ctx.test.renderBeamProfile(root, good);
assert.match(root.innerHTML, /HIT average/);
for (const bad of [{scope:"diagnostic"}, {observed_pairs:3}, {verified_pairs:3},
                   {first_cached_tokens:1}, {repeat_cached_tokens:4096}, {verified:false}]) {
  ctx.test.renderLatest(root, {...good, prefix_cache:{...cache, ...bad}});
  assertNA("E2E HIT");
  assert.match(root.innerHTML, /Decode HIT/);
}
ctx.test.renderConfig(root, measured);
assert.ok(root.innerHTML.includes("repeat 3584/4096 tokens reused (87.50%)"));
assert.ok(root.innerHTML.includes("mixed_repeat_rows"));
const zero = {...cache, verified:false, verified_pairs:0, repeat_cached_tokens:0};
const nativeRun = {...run, config:{runtime:"native-ascend", block_size:128, device_id:"6"},
  graph:{...run.graph, workers:[{...run.graph.workers[0],prefill_replays:{TND:3, BSND:1, calls:8}}]}};
ctx.test.renderLatest(root, {...nativeRun, prefix_cache:{...zero, status:"no_reusable_block"}});
assert.ok(root.innerHTML.includes("no reusable KV block"));
assert.match(root.innerHTML, /E2E MISS<.p><strong>100.0 /);
assertNA("E2E HIT");
assert.doesNotMatch(root.innerHTML, /MISS [12]|NA ms|42.00/);
assert.ok(root.innerHTML.includes("Prefill graph · TND 3 · BSND 1 · 8 calls"));
ctx.test.renderLatest(root, {...nativeRun, prefix_cache:{...zero, status:"control_zero"}});
assert.ok(root.innerHTML.includes("reset control · zero reuse"));
assertNA("E2E HIT");
const short = {...run, prefix_cache:{...zero, status:"no_reusable_block"},
  diagnostic_prefix_cache:{...zero, scope:"diagnostic", status:"no_reusable_block"}};
const before = JSON.stringify(short);
ctx.test.renderLatest(root, short);
for (const metric of ["E2E", "Prefill", "Decode"]) assertNA(metric + " HIT");
ctx.test.renderLatencyGrid(root, short);
assert.equal((root.innerHTML.match(/>NA</g) || []).length, 3);
assert.doesNotMatch(root.innerHTML, /42.00|NA ms/);
ctx.test.renderMissHitBreakdown(root, short, "mean");
assert.match(root.innerHTML, />MISS<.*>HIT</);
assert.equal((root.innerHTML.match(/>NA</g) || []).length, 8);
ctx.test.renderBeamProfile(root, short);
assert.match(root.innerHTML, /HIT average<.strong><span>NA</);
assert.doesNotMatch(root.innerHTML, /42.00/);
ctx.test.renderStageFigure(root, short);
assert.match(root.innerHTML, />MISS</);
assert.match(root.innerHTML, /HIT · NA/);
assert.doesNotMatch(root.innerHTML, /HIT host and device|42.000|MISS [12]|NaN/);
assert.equal((root.innerHTML.match(/<svg/g) || []).length, 2);
const list = {querySelectorAll(){return []}};
ctx.test.renderRunHistory(list, [{...short, scenario:{}}], null, () => {});
assert.ok(list.innerHTML.includes("HIT · NA"));
assert.ok(list.innerHTML.includes("MISS · 100.0 ms"));
assert.equal(JSON.stringify(short), before);
const repeat = {measurement:"canonical", cache_state:"hit", key:"e2e_ms", label:"E2E repeat", unit:"ms"};
ctx.test.renderTrendGrid(root, [{...run, date:"2026-12-15"}, good], "mean", [repeat]);
assert.match(root.innerHTML, /<strong>E2E HIT</);
assert.ok(root.innerHTML.includes("2026-12-15 · Repeat (unverified)"));
assert.ok(root.innerHTML.includes(good.date + " · HIT · "));
assert.equal((root.innerHTML.match(/<svg/g) || []).length, 1);
assert.doesNotMatch(root.innerHTML, /<details|<summary/);
assert.doesNotMatch(root.innerHTML, /class="vgr-trend-line [^>]*><title>/);
const oldRuns = ["2026-12-13","2026-12-14"].map(date => ({...run, date}));
ctx.test.renderTrendGrid(root, [...oldRuns, {...good, date:"2026-12-15"}, good], "mean", [repeat]);
assert.equal((root.innerHTML.match(/class="vgr-trend-line is-series-1 is-unverified"><title>/g) || []).length, 1);
assert.equal((root.innerHTML.match(/class="vgr-trend-line is-series-1 is-verified"><title>/g) || []).length, 1);
ctx.test.renderTrendGrid(root, [...oldRuns, short], "mean", [repeat]);
assert.match(root.innerHTML, />NA</);
assert.ok(root.innerHTML.includes("Repeat (unverified)"));
assert.doesNotMatch(root.innerHTML, /2026-12-16 · (HIT|Repeat)|is-verified|<details/);
const mixed = ctx.test.lineChart([oldRuns[0], {...oldRuns[1], pipeline_version:"other"}], repeat, "mean");
assert.doesNotMatch(mixed, /class="vgr-trend-line [^>]*><title>/);
const calendarGap = ctx.test.lineChart([oldRuns[0], {...oldRuns[1], date:"2026-12-15"}], repeat, "mean");
assert.doesNotMatch(calendarGap, /class="vgr-trend-line [^>]*><title>/);
const mismatch = {...run, prefix_cache:{...cache, status:"mismatch", verified:false}};
ctx.test.renderTrendGrid(root, [mismatch], "mean", [repeat]);
assert.doesNotMatch(root.innerHTML, /<svg|Repeat|42.00/);
ctx.test.renderTrendGrid(root, [short], "mean", [{...repeat, label:"E2E HIT"}]);
assert.match(root.innerHTML, /<strong>E2E HIT</);
assert.match(root.innerHTML, />NA</);
assert.doesNotMatch(root.innerHTML, /<svg|42.00|MISS 2/);
ctx.test.renderTrendGrid(root, [run], "mean", [{...repeat, label:"E2E HIT"}]);
assert.match(root.innerHTML, /<strong>E2E HIT</);
assert.match(root.innerHTML, />NA</);
assert.ok(root.innerHTML.includes("Repeat (unverified)"));
for (const stat of ["mean", "p50", "p90", "p95", "p99"]) {
  const chart = ctx.test.lineChart([{...good, date:"2026-12-14"}, {...short, date:"2026-12-15"}, good],
    repeat, stat);
  assert.doesNotMatch(chart, /2026-12-15 · HIT|class="vgr-trend-line [^>]*><title>/);
  assert.ok(chart.includes("2026-12-14 · HIT"));
}
ctx.test.renderConfig(root, nativeRun);
assert.ok(root.innerHTML.includes("KV block size (tokens)"));
assert.ok(root.innerHTML.includes("Measured Prefill · worker 0"));
ctx.test.renderLatest(root, {...run, prefix_cache:{...cache, repeat_cached_tokens:0}});
assert.ok(root.innerHTML.includes("E2E cache · per batch · N/A"));
ctx.test.renderConfig(root, run);
assert.match(root.innerHTML, /16\\/16 replays · 0 fallbacks/);
ctx.test.renderStageFigure(root, run);
assert.doesNotMatch(root.innerHTML, /<svg/);
assert.match(root.innerHTML, /MISS . HIT · NA/);
run.graph.verified = false;
ctx.test.renderLatest(root, run);
assert.match(root.innerHTML, /replay mismatch/);
const gap = {...run, date: "2026-12-15", diagnostic_distributions: {}, graph: {}};
ctx.test.renderLatest(root, gap);
assert.match(root.innerHTML, /Decode graph · N\\/A/);
assert.match(root.innerHTML, /Stage timing · N\\/A/);
assert.doesNotMatch(root.innerHTML, /0 fallbacks|verified/);
gap.graph.unavailable = "<example>";
ctx.test.renderConfig(root, gap);
assert.match(root.innerHTML, /&lt;example&gt;/);
const chart = ctx.test.lineChart([{...good, date: "2026-12-14"}, gap, good],
  {measurement: "diagnostic", cache_state: "miss", key: "decode_ms", label: "Decode", unit: "ms"}, "mean");
assert.doesNotMatch(chart, /class="vgr-trend-line [^>]*><title>/);
assert.match(chart, /12-15/);
"""
    result = subprocess.run(
        [node, "-e", script, str(DASHBOARD_JS)], input=json.dumps(point),
        capture_output=True, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr

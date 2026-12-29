#!/usr/bin/env python3
"""Build the sglang vs vllm-gr comparison page from the daily summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Reuse the sglang summary validator and the shared percentile tuple without
# duplicating the schema checks.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_vllm_gr_dashboard import (  # noqa: E402
    PERCENTILES,
    validate_sglang_summary,
)

SCHEMA_VERSION = "sglang-vs-vllmgr.comparison.v1"
VLLM_GR_UNCONSTRAINED_NAME = "vllm-gr-unconstrained-e2e.json"
SGLANG_UNCONSTRAINED_NAME = "sglang-unconstrained-e2e.json"
SGLANG_UNCONSTRAINED_SCHEMA_VERSION = "sglang-unconstrained-e2e.v1"
VLLM_GR_UNCONSTRAINED_SCHEMA_VERSION = "vllm-gr.onerec.unconstrained.e2e.v1"
OUTPUT_JSON_NAME = "sglang-vs-vllm-gr-data.json"
OUTPUT_PAGE_NAME = "sglang-vs-vllm-gr.md"
# Canonical E2E plus the CUDA-event prefill/decode stage latencies.
COMPARISON_METRICS = ("miss", "hit", "prefill_miss", "prefill_hit", "prefill", "decode")
STAGE_METRICS = ("prefill_miss", "prefill_hit", "prefill", "decode")


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top-level JSON value must be an object")
    return data


def discover_sglang(source: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Index sglang summaries by (run date, scenario key)."""
    sglang: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(source.rglob(SGLANG_UNCONSTRAINED_NAME)):
        data = load_json(path)
        if data.get("schema_version") != SGLANG_UNCONSTRAINED_SCHEMA_VERSION:
            raise ValueError(
                f"{path}: schema_version must be {SGLANG_UNCONSTRAINED_SCHEMA_VERSION!r}"
            )
        for summary in data.get("scenarios", []):
            try:
                validate_sglang_summary(summary)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            scenario = summary["scenario"]
            key = (summary["run"]["date"], scenario["key"])
            latency = summary["results"]["latency_ms"]
            runtime = summary["environment"].get("runtime", {})
            metrics = {
                "miss": {p: float(latency["e2el"][p]) for p in PERCENTILES},
                "hit": {p: float(latency["e2el_hit"][p]) for p in PERCENTILES},
            }
            for stage_metric in STAGE_METRICS:
                distribution = latency.get(stage_metric)
                if isinstance(distribution, dict):
                    metrics[stage_metric] = {p: float(distribution[p]) for p in PERCENTILES}
            entry = {
                "metrics": metrics,
                "engine": {
                    "version": runtime.get("sglang_version"),
                    "torch": runtime.get("torch_version"),
                    "hardware": summary["environment"].get("hardware"),
                    "revision": (summary.get("model") or {}).get("revision"),
                },
                "sort": (
                    int(scenario.get("n") or 0),
                    int(scenario.get("input_tokens_target") or 0),
                    int(scenario.get("batch_size") or 1),
                ),
                "started_at": summary["run"]["started_at"],
            }
            if key not in sglang or entry["started_at"] > sglang[key]["started_at"]:
                sglang[key] = entry
    return sglang


def discover_vllm_gr(source: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Index vllm-gr unconstrained e2e artifacts by (run date, scenario key)."""
    vllm_gr: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(source.rglob(VLLM_GR_UNCONSTRAINED_NAME)):
        data = load_json(path)
        if data.get("schema_version") != VLLM_GR_UNCONSTRAINED_SCHEMA_VERSION:
            raise ValueError(
                f"{path}: schema_version must be {VLLM_GR_UNCONSTRAINED_SCHEMA_VERSION!r}"
            )
        model = data.get("model", {})
        run_date = data.get("run_date") or str(data.get("recorded_at") or "")[:10]
        for scenario in data.get("scenarios", []):
            e2e = scenario.get("metrics", {}).get("e2e_ms", {})
            if "beam_miss" not in e2e or "beam_hit" not in e2e:
                continue
            key = (run_date, scenario["key"])
            metrics = {
                "miss": {p: float(e2e["beam_miss"][p]) for p in PERCENTILES},
                "hit": {p: float(e2e["beam_hit"][p]) for p in PERCENTILES},
            }
            stage = scenario.get("metrics", {}).get("stage_ms", {}) or {}
            for stage_metric in STAGE_METRICS:
                distribution = stage.get(stage_metric)
                if isinstance(distribution, dict):
                    metrics[stage_metric] = {p: float(distribution[p]) for p in PERCENTILES}
            entry = {
                "metrics": metrics,
                "engine": {
                    "version": model.get("vllm_version"),
                    "torch": model.get("torch_version"),
                    "hardware": (model.get("cuda_device") or "").replace("NVIDIA ", "") or None,
                    "revision": model.get("revision"),
                },
                "sort": (
                    int(scenario.get("beam_width") or 0),
                    int(scenario.get("input_length") or 0),
                    int(scenario.get("batch_size") or 1),
                ),
                "started_at": str(scenario.get("recorded_at") or data.get("recorded_at") or ""),
            }
            if key not in vllm_gr or entry["started_at"] > vllm_gr[key]["started_at"]:
                vllm_gr[key] = entry
    return vllm_gr


def _delta_pct(sglang_value: float, vllm_value: float) -> float | None:
    if sglang_value == 0:
        return None
    return (vllm_value - sglang_value) / sglang_value * 100.0


def build_day(
    date: str,
    sglang_entries: dict[str, dict[str, Any]],
    vllm_entries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    shared = sorted(set(sglang_entries) & set(vllm_entries))
    scenarios = []
    for key in shared:
        sg = sglang_entries[key]
        vg = vllm_entries[key]
        beam, input_tokens, batch = vg["sort"]
        entry: dict[str, Any] = {
            "key": key,
            "beam": beam,
            "batch": batch,
            "input": input_tokens,
            "_sort": vg["sort"],
        }
        for metric_label in COMPARISON_METRICS:
            s_metric = sg["metrics"].get(metric_label)
            v_metric = vg["metrics"].get(metric_label)
            values = {}
            for percentile in PERCENTILES:
                s = s_metric[percentile] if s_metric else None
                v = v_metric[percentile] if v_metric else None
                values[percentile] = {
                    "sglang": s,
                    "vllm_gr": v,
                    "delta_pct": _delta_pct(s, v) if (s is not None and v is not None) else None,
                }
            entry[metric_label] = values
        scenarios.append(entry)
    scenarios.sort(key=lambda item: item.pop("_sort"))

    sg_ref = sglang_entries[shared[0]] if shared else None
    vg_ref = vllm_entries[shared[0]] if shared else None
    engines: dict[str, Any] = {}
    if sg_ref is not None:
        engines["sglang"] = sg_ref["engine"]
    if vg_ref is not None:
        engines["vllm_gr"] = vg_ref["engine"]
    return {"date": date, "engines": engines, "scenarios": scenarios}


def build_payload(
    sglang: dict[tuple[str, str], dict[str, Any]],
    vllm_gr: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    dates = sorted({date for date, _ in sglang} & {date for date, _ in vllm_gr}, reverse=True)
    days: dict[str, Any] = {}
    for date in dates:
        sglang_entries = {key: value for (d, key), value in sglang.items() if d == date}
        vllm_entries = {key: value for (d, key), value in vllm_gr.items() if d == date}
        day = build_day(date, sglang_entries, vllm_entries)
        if day["scenarios"]:
            days[date] = day
    return {
        "schema_version": SCHEMA_VERSION,
        "percentiles": list(PERCENTILES),
        "dates": sorted(days, reverse=True),
        "days": days,
    }


def _metric_section(metric: str, title: str) -> list[str]:
    return [
        f'  <section class="vgr-section" id="sglang-vs-{metric}">',
        f'    <div class="vgr-section-head"><div><p class="vgr-kicker">Summary</p><h2>{title}</h2></div><p>Per-scenario difference (vllm-gr − sglang) / sglang × 100, grouped by beam width and batch size, for the statistic selected above.</p></div>',
        f'    <div id="sglang-vs-{metric}-summary" aria-live="polite"></div>',
        '    <p class="vgr-compare-note">Values are (vllm-gr − sglang) / sglang × 100; negative values mean vllm-gr is faster.</p>',
        f'    <div class="vgr-compare-toggle-row"><button type="button" class="vgr-compare-toggle" id="sglang-vs-{metric}-scenarios-toggle" aria-expanded="false" aria-controls="sglang-vs-{metric}-scenarios">Show per-scenario table</button></div>',
        f'    <div id="sglang-vs-{metric}-scenarios" class="vgr-compare-scenarios" hidden aria-live="polite"></div>',
        "  </section>",
    ]


def dashboard_markdown(has_data: bool) -> str:
    intro = (
        "Unconstrained beam-search comparison between sglang and vllm-gr on GPU `L20`. "
        "Both engines run the same base model weights, dataset sample and scenario matrix "
        "with no trie/constraint mask. Values are canonical offline E2E miss/hit latencies "
        "plus CUDA-event prefill/decode stage latencies in milliseconds; deltas are "
        "(vllm-gr − sglang) / sglang × 100."
    )
    if not has_data:
        return "\n".join(
            [
                "# sglang VS vllm-gr",
                "",
                intro,
                "",
                "No sglang and vllm-gr summaries found on the same date.",
                "",
                '<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">',
                "</div>",
                "",
            ]
        )
    return "\n".join(
        [
            "# sglang VS vllm-gr",
            "",
            intro,
            "",
            '<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">',
            '  <div class="vgr-toolbar">',
            '    <div class="vgr-control"><label for="sglang-vs-date">Date</label><select id="sglang-vs-date"></select></div>',
            '    <div class="vgr-control"><label for="sglang-vs-statistic">Statistic</label><select id="sglang-vs-statistic"></select></div>',
            '    <p class="vgr-count" id="sglang-vs-count"></p>',
            "  </div>",
            '  <div id="sglang-vs-status"></div>',
            *_metric_section("miss", "E2E miss"),
            *_metric_section("hit", "E2E hit"),
            *_metric_section("prefill_miss", "Prefill miss"),
            *_metric_section("prefill_hit", "Prefill hit"),
            *_metric_section("prefill", "Avg Prefill"),
            *_metric_section("decode", "Decode total (token 1+)"),
            '  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the comparison.</p></div><div class="vgr-methodology">'
            "<p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p>"
            "<p><strong>vllm-gr</strong>: unconstrained beam search through <code>GRLLM.beam_search</code> with <code>constraint_mode=none</code>, timed as <code>reset_prefix_cache &#8594; timed miss &#8594; timed hit</code> with one outer monotonic clock and a final CUDA fence.</p>"
            "<p><strong>Comparison</strong>: both engines run the same base model weights, dataset sample (100 prompts) and scenario matrix on GPU L20. The difference is <code>(vllm-gr − sglang) / sglang × 100</code> per scenario; the summary table groups that difference by beam width and batch size and lists the group mean together with the group minimum and maximum. Negative values mean vllm-gr is faster.</p>"
            "<p><strong>Stage latencies</strong>: post-canonical diagnostic CUDA-event intervals on the engine compute stream. <em>Prefill miss/hit</em> bracket the prefill stage (cold radix/prefix cache for miss, warm cache for hit); <em>Avg Prefill</em> pools the miss and hit prefill samples; <em>Decode total (token 1+)</em> brackets the decode stage from the first decode dispatch to the last decode completion and is a cache-common phase pooled over miss and hit. On vllm-gr the anchors are the <code>GPUBeamStageRunner.execute</code> entry and the output-producing <code>sample</code> completion; on sglang they are the <code>ModelRunner.forward</code> EXTEND/DECODE entry plus the beam-coordinator selection completion.</p>"
            "</div></section>",
            "</div>",
            "",
        ]
    )


def write_dashboard(source: Path, output: Path) -> None:
    sglang = discover_sglang(source)
    vllm_gr = discover_vllm_gr(source)
    payload = build_payload(sglang, vllm_gr)
    output.mkdir(parents=True, exist_ok=True)
    (output / OUTPUT_JSON_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / OUTPUT_PAGE_NAME).write_text(dashboard_markdown(bool(payload["days"])), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("docs"))
    args = parser.parse_args()
    write_dashboard(args.source, args.output)


if __name__ == "__main__":
    main()

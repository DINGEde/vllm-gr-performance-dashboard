#!/usr/bin/env python3
"""Build the sglang daily latency page from the daily summaries."""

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

SCHEMA_VERSION = "sglang.daily-dashboard.v1"
SGLANG_UNCONSTRAINED_NAME = "sglang-unconstrained-e2e.json"
SGLANG_UNCONSTRAINED_SCHEMA_VERSION = "sglang-unconstrained-e2e.v1"
OUTPUT_JSON_NAME = "sglang-vs-vllm-gr-data.json"
OUTPUT_PAGE_NAME = "sglang-vs-vllm-gr.md"
E2E_METRICS = ("miss", "hit")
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


def build_day(date: str, entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ordered: list[tuple[tuple[int, int, int], dict[str, Any], dict[str, Any]]] = []
    for key, value in entries.items():
        beam, input_tokens, batch = value["sort"]
        entry: dict[str, Any] = {
            "key": key,
            "beam": beam,
            "batch": batch,
            "input": input_tokens,
        }
        for metric_label, distribution in value["metrics"].items():
            entry[metric_label] = distribution
        ordered.append((value["sort"], entry, value["engine"]))
    ordered.sort(key=lambda item: item[0])
    scenarios = [entry for _, entry, _ in ordered]
    metrics = list(E2E_METRICS)
    for metric_label in STAGE_METRICS:
        if any(metric_label in entry for entry in scenarios):
            metrics.append(metric_label)
    return {
        "date": date,
        "engine": ordered[0][2] if ordered else {},
        "metrics": metrics,
        "scenarios": scenarios,
    }


def build_payload(sglang: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    dates = sorted({date for date, _ in sglang}, reverse=True)
    days: dict[str, Any] = {}
    for date in dates:
        entries = {key: value for (d, key), value in sglang.items() if d == date}
        days[date] = build_day(date, entries)
    return {
        "schema_version": SCHEMA_VERSION,
        "percentiles": list(PERCENTILES),
        "dates": dates,
        "days": days,
    }


def dashboard_markdown(has_data: bool) -> str:
    intro = (
        "Daily unconstrained beam-search latency of sglang on GPU `L20`. "
        "Each scenario lists the sglang offline E2E miss (cold cache) and hit "
        "(warm cache) latency in milliseconds for the selected statistic."
    )
    if not has_data:
        return "\n".join(
            [
                "# sglang Performance",
                "",
                intro,
                "",
                "No sglang summaries found.",
                "",
                '<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">',
                "</div>",
                "",
            ]
        )
    return "\n".join(
        [
            "# sglang Performance",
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
            '  <section class="vgr-section">',
            '    <div class="vgr-section-head"><div><p class="vgr-kicker">Latency</p><h2>Per-scenario latency</h2></div><p>sglang offline E2E miss/hit latencies in milliseconds for the selected statistic.</p></div>',
            '    <div id="sglang-vs-table" aria-live="polite"></div>',
            "  </section>",
            '  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the values.</p></div><div class="vgr-methodology">'
            "<p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p>"
            "<p><strong>E2E miss</strong>: cold-cache beam latency. <strong>E2E hit</strong>: warm-cache beam latency for the identical prompt. <strong>Stage latencies</strong> (prefill/decode, when present) are diagnostic-only CUDA-event intervals.</p>"
            "</div></section>",
            "</div>",
            "",
        ]
    )


def write_dashboard(source: Path, output: Path) -> None:
    sglang = discover_sglang(source)
    payload = build_payload(sglang)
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

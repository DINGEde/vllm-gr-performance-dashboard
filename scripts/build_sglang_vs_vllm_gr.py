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
VLLMGR_SUMMARY_NAME = "vllm-gr-summary.json"
VLLMGR_SCHEMA_VERSION = "vllm-gr.daily.v1"
VLLMGR_UNCONSTRAINED_FIELDS = {"miss": "e2el_unconstrained", "hit": "e2el_hit_unconstrained"}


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


def discover_vllmgr(source: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Index vllm-gr unconstrained metrics by date and scenario key."""
    by_date: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(source.rglob(VLLMGR_SUMMARY_NAME)):
        data = load_json(path)
        if data.get("schema_version") != VLLMGR_SCHEMA_VERSION:
            continue
        scenario = data.get("scenario") or {}
        run = data.get("run") or {}
        key = scenario.get("key")
        date = run.get("date")
        if not isinstance(key, str) or not isinstance(date, str):
            continue
        latency = (data.get("results") or {}).get("latency_ms") or {}
        metrics: dict[str, dict[str, float]] = {}
        valid = True
        for label, field in VLLMGR_UNCONSTRAINED_FIELDS.items():
            dist = latency.get(field)
            if not isinstance(dist, dict):
                valid = False
                break
            try:
                metrics[label] = {p: float(dist[p]) for p in PERCENTILES}
            except (KeyError, TypeError, ValueError):
                valid = False
                break
        if not valid:
            continue
        started_at = run.get("started_at") or ""
        entry = {
            "metrics": metrics,
            "git_sha": (data.get("source") or {}).get("git_sha"),
            "started_at": started_at,
        }
        bucket = by_date.setdefault(date, {})
        previous = bucket.get(key)
        if previous is None or started_at > previous["started_at"]:
            bucket[key] = entry
    return by_date


def pick_vllmgr(
    date: str,
    key: str,
    vllmgr: dict[str, dict[str, dict[str, Any]]],
) -> tuple[str | None, dict[str, Any] | None]:
    """Same vllm-gr date when it has the key; otherwise the closest date that does."""
    if key in vllmgr.get(date, {}):
        return date, vllmgr[date][key]
    candidates = sorted((d for d, entries in vllmgr.items() if key in entries), reverse=True)
    if not candidates:
        return None, None
    before = [d for d in candidates if d <= date]
    chosen = before[0] if before else min(candidates)
    return chosen, vllmgr[chosen][key]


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
    return {
        "date": date,
        "engine": ordered[0][2] if ordered else {},
        "metrics": list(E2E_METRICS),
        "scenarios": scenarios,
    }


def build_payload(
    sglang: dict[tuple[str, str], dict[str, Any]],
    vllmgr: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    vllmgr = vllmgr or {}
    dates = sorted({date for date, _ in sglang}, reverse=True)
    days: dict[str, Any] = {}
    for date in dates:
        entries = {key: value for (d, key), value in sglang.items() if d == date}
        day = build_day(date, entries)
        ref_dates: set[str] = set()
        ref_shas: set[str] = set()
        for scenario in day["scenarios"]:
            ref_date, entry = pick_vllmgr(date, scenario["key"], vllmgr)
            if entry is None:
                scenario["vllmgr"] = None
                continue
            scenario["vllmgr"] = entry["metrics"]
            scenario["vllmgr_date"] = ref_date
            ref_dates.add(ref_date)
            if entry.get("git_sha"):
                ref_shas.add(entry["git_sha"])
        if ref_dates:
            day["vllmgr_ref_date"] = next(iter(ref_dates)) if len(ref_dates) == 1 else "mixed"
        if len(ref_shas) == 1:
            day["vllmgr_ref_sha"] = next(iter(ref_shas))
        days[date] = day
    return {
        "schema_version": SCHEMA_VERSION,
        "percentiles": list(PERCENTILES),
        "dates": dates,
        "days": days,
    }


def dashboard_markdown(has_data: bool) -> str:
    intro = (
        "Daily unconstrained beam-search latency of sglang on GPU `L20`, compared "
        "against vllm-gr's unconstrained E2E (the blue dashed baseline on the GPU "
        "page). Each scenario lists the sglang and vllm-gr E2E miss (cold cache) "
        "and hit (warm cache) latency in milliseconds for the selected statistic; "
        "delta = (vllm-gr - sglang) / sglang shown as a percentage, where a negative "
        "delta means vllm-gr is faster and a positive delta means sglang is faster."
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
            '  <div id="sglang-vs-filters" class="sglang-filter-bar" aria-live="polite"></div>',
            '  <section class="vgr-section">',
            '    <div class="vgr-section-head"><div><p class="vgr-kicker">Latency</p><h2>Per-scenario latency</h2></div><p>sglang vs vllm-gr unconstrained E2E miss/hit latencies in milliseconds for the selected statistic; Δ = (vllm-gr - sglang) / sglang (%), negative (green) = vllm-gr faster.</p></div>',
            '    <div id="sglang-vs-table" aria-live="polite"></div>',
            "  </section>",
            '  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the values.</p></div><div class="vgr-methodology">'
            "<p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p>"
            "<p><strong>vllm-gr baseline</strong>: vllm-gr unconstrained E2E (<code>e2el_unconstrained</code> miss / <code>e2el_hit_unconstrained</code> hit), same date when available, otherwise the closest vllm-gr date carrying that field. <strong>Δ</strong> = (vllm-gr - sglang) / sglang as a percentage; negative (green) = vllm-gr faster, positive (red) = sglang faster. <strong>sglang better than vllm-gr</strong>: sglang is faster on miss or hit (either one).</p>"
            "<p><strong>E2E miss</strong>: cold-cache beam latency. <strong>E2E hit</strong>: warm-cache beam latency for the identical prompt.</p>"
            "</div></section>",
            "</div>",
            "",
        ]
    )


def write_dashboard(source: Path, output: Path) -> None:
    sglang = discover_sglang(source)
    vllmgr = discover_vllmgr(source)
    payload = build_payload(sglang, vllmgr)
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

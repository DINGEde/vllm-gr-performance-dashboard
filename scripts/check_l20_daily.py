"""Check the published 10018 L20 daily matrix and report latency regressions."""

import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

DASHBOARD = "https://dingede.github.io/vllm-gr-performance-dashboard"
EXPECTED = {
    "bw64-in1024", "bw128-in1024", "bw256-in1024", "bw128-in512",
    "bw128-in2048", "bw128-in4096", "bw128-in1024-b2",
    "bw128-in1024-b4", "bw1024-in4096-b4",
} | {
    f"bw{beam}-in{length}{suffix}"
    for beam in (128, 256)
    for length in (5120, 10240)
    for suffix in ("", "-b2", "-b4")
}
EXPANDED_MATRIX_FROM = "2026-12-17"
ADDED_SCENARIOS = {
    "bw128-in128",
    "bw128-in128-b2",
    "bw128-in128-b4",
    "bw128-in512-b2",
    "bw128-in512-b4",
    "bw256-in1024-b2",
    "bw256-in1024-b4",
    "bw256-in128",
    "bw256-in128-b2",
    "bw256-in128-b4",
    "bw256-in512",
    "bw256-in512-b2",
    "bw256-in512-b4",
}
UNCONSTRAINED_FROM = "2026-12-25"
UNCONSTRAINED_METRICS = {
    "e2el_unconstrained": "无约束 E2E miss",
    "e2el_hit_unconstrained": "无约束 E2E hit",
}
METRICS = {
    "e2el": "E2E miss",
    "e2el_hit": "E2E hit",
    "prefill_miss": "Prefill miss",
    "prefill_hit": "Prefill hit",
    "decode": "Decode",
}


def fetch_runs():
    for attempt in range(2):
        try:
            url = f"{DASHBOARD}/vllm-gr-dashboard-data.json?check={time.time_ns()}"
            with urlopen(url, timeout=45) as response:
                runs = json.load(response)["runs"]
            if not isinstance(runs, list):
                raise ValueError("dashboard runs must be a list")
            return runs
        except (OSError, ValueError, KeyError):
            if attempt:
                raise
            time.sleep(5)


def signature(run, metric):
    scenario = run["scenario"]
    args = scenario["benchmark_args"]
    phase = "stage_phase_definition" if metric in ("prefill_miss", "prefill_hit", "decode") else "phase_definition"
    return (
        run["model"], scenario.get("execution_mode"), scenario.get("output_mode"),
        scenario.get("pipeline_version"), args.get("prompt_token_ids_sha256"),
        args.get("max_tokens"), args.get("dynamic_beam_widths"),
        args.get("per_parent_beam_widths"), args.get("result_width"),
        args.get("cache_protocol"), args.get(phase, {}).get("version"),
    )


def mean(run, metric):
    value = run["results"].get("latency_ms", {}).get(metric, {}).get("mean")
    return value if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def check(runs, today: date):
    dates = [today.isoformat(), (today - timedelta(days=1)).isoformat()]
    by_day = {day: defaultdict(list) for day in dates}
    for run in runs:
        day = run["run"]["date"]
        scenario = run["scenario"]
        if (day in by_day and run["environment"]["hardware"] == "L20"
                and scenario["server_args"].get("model_runner") == "v2"):
            by_day[day][scenario["key"]].append(run)

    expected_by_day = {
        day: EXPECTED | ADDED_SCENARIOS if day >= EXPANDED_MATRIX_FROM else EXPECTED
        for day in dates
    }
    issues = []
    usable = {}
    for day, groups in by_day.items():
        usable[day] = {}
        for key in sorted(expected_by_day[day]):
            rows = groups[key]
            if len(rows) == 1 and rows[0]["run"]["status"] == "success" and rows[0]["run"]["trend_eligible"]:
                usable[day][key] = rows[0]
            else:
                reason = "无数据" if not rows else "重复记录" if len(rows) > 1 else "结果失败或不可用于趋势"
                issues.append(f"{day} `{key}` {reason}")
    regressions = []
    skipped = []
    metrics = METRICS.copy()
    if dates[0] >= UNCONSTRAINED_FROM:
        metrics.update(UNCONSTRAINED_METRICS)
    for key, current in usable[dates[0]].items():
        previous = usable[dates[1]].get(key)
        for metric, label in metrics.items():
            current_value = mean(current, metric)
            if current_value is None:
                issues.append(f"{dates[0]} `{key}` 缺少有效 {label} 均值")
            if previous is None or (metric in UNCONSTRAINED_METRICS and dates[1] < UNCONSTRAINED_FROM):
                continue
            previous_value = mean(previous, metric)
            if previous_value is None:
                issues.append(f"{dates[1]} `{key}` 缺少有效 {label} 均值")
            if current_value is None or previous_value is None:
                continue
            if signature(current, metric) != signature(previous, metric):
                skipped.append(f"`{key}` {label} 测量口径或负载不同")
                continue
            if current_value > 1.05 * previous_value:
                pct = (current_value / previous_value - 1) * 100
                regressions.append((pct, f"`{key}` {label} {previous_value:.2f} → {current_value:.2f} ms（+{pct:.2f}%）"))
    coverage = [f"- {day} 场景覆盖 {len(usable[day])}/{len(expected_by_day[day])}" for day in dates]
    lines = [f"## L20 看板巡检 {dates[0]}（北京时间）", "", *coverage]
    for title, values in (
        ("数据问题", issues),
        ("延迟劣化超过 5%", [message for _, message in sorted(regressions, reverse=True)]),
        ("无法直接比较", skipped),
    ):
        if values:
            lines.extend(["", f"### {title}", "", *(f"- {value}" for value in values)])
    if not (issues or regressions):
        lines.extend(["", "未发现数据缺失或可比指标超过 5% 的劣化。"])
    return lines, bool(issues or regressions)


def main():
    today = datetime.now(timezone(timedelta(hours=8))).date()
    try:
        lines, failed = check(fetch_runs(), today)
    except (OSError, ValueError, KeyError, TypeError) as error:
        lines = [f"## L20 看板巡检 {today}", "", f"无法检查线上数据（{type(error).__name__}）。"]
        failed = True
    lines.extend(["", f"[打开 L20 看板]({DASHBOARD}/vllm-gr/)"])
    report = "\n".join(lines) + "\n"
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(report)
    if failed:
        print("::error::L20 看板巡检发现异常，详见本次运行摘要。")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

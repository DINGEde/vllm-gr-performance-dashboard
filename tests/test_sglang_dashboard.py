from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
SCRIPT = WORKTREE / "scripts" / "build_vllm_gr_dashboard.py"
COMPARE_SCRIPT = WORKTREE / "scripts" / "build_sglang_vs_vllm_gr.py"
SGLANG_RUN = (
    WORKTREE / "runs" / "sglang" / "L20" / "2026-12-21"
    / "daily-sglang-graph-2026-12-21-867aedc9-bw128-in1024-c1" / "sglang-summary.json"
)
VLLM_RUN = (
    WORKTREE / "runs" / "vllm-gr" / "L20" / "2026-12-16"
    / "daily-offline-2026-12-16-2a5c7533-bw128-in1024-c1-mr-v2" / "vllm-gr-summary.json"
)
VLLM_GR_UNCONSTRAINED = (
    WORKTREE / "runs" / "vllm-gr-unconstrained" / "L20" / "2026-12-21"
    / "vllm-gr-unconstrained-e2e.json"
)


def load_builder():
    spec = importlib.util.spec_from_file_location("build_vllm_gr_dashboard", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_compare_builder():
    spec = importlib.util.spec_from_file_location("build_sglang_vs_vllm_gr", COMPARE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_sglang() -> dict:
    return json.loads(SGLANG_RUN.read_text(encoding="utf-8"))


STAGE_METRICS = ("prefill_miss", "prefill_hit", "prefill", "decode")


def _stage_distribution(value: float) -> dict:
    return {
        "mean": value,
        "std": 0.1,
        "p50": value,
        "p90": value,
        "p95": value,
        "p99": value,
        "unit": "ms",
    }


@pytest.mark.cpu_test
def test_sglang_summary_is_valid() -> None:
    builder = load_builder()
    summary = load_sglang()
    builder.validate_sglang_summary(summary)
    assert summary["schema_version"] == "sglang.daily.v1"
    assert summary["scenario"]["backend"] == "sglang-offline"
    assert summary["results"]["latency_ms"]["e2el"]["p50"] > 0
    assert summary["results"]["latency_ms"]["e2el_hit"]["p50"] > 0


@pytest.mark.cpu_test
def test_sglang_summary_rejects_wrong_backend_and_counts() -> None:
    builder = load_builder()
    wrong_backend = deepcopy(load_sglang())
    wrong_backend["scenario"]["backend"] = "vllm-gr-offline"
    with pytest.raises(ValueError, match="scenario.backend"):
        builder.validate_sglang_summary(wrong_backend)

    wrong_counts = deepcopy(load_sglang())
    wrong_counts["results"]["requests"]["failed"] = 1
    with pytest.raises(ValueError, match=r"completed \+ failed"):
        builder.validate_sglang_summary(wrong_counts)

    short_samples = deepcopy(load_sglang())
    short_samples["results"]["samples"]["e2el_ms"].pop()
    with pytest.raises(ValueError, match="one value per completed request"):
        builder.validate_sglang_summary(short_samples)


@pytest.mark.cpu_test
def test_discover_runs_ignores_sglang(tmp_path) -> None:
    builder = load_builder()
    for name, source in (("vllm-gr-summary.json", VLLM_RUN), ("sglang-summary.json", SGLANG_RUN)):
        folder = tmp_path / name.removesuffix(".json")
        folder.mkdir()
        (folder / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    runs = builder.discover_runs(tmp_path)
    assert [item["summary"]["schema_version"] for item in runs] == ["vllm-gr.daily.v1"]

    payload = builder.build_payload(runs)
    assert len(payload["runs"]) == 1
    assert {run["schema_version"] for run in payload["runs"]} == {"vllm-gr.daily.v1"}
    scenario = [item for item in payload["scenarios"] if item["key"] == "bw128-in1024"][0]
    assert scenario["label"].startswith("RecIF video · beam-128")


@pytest.mark.cpu_test
def test_compare_builder_pairs_shared_scenarios(tmp_path) -> None:
    builder = load_compare_builder()
    sglang_dir = tmp_path / "runs" / "sglang"
    sglang_dir.mkdir(parents=True)
    (sglang_dir / "sglang-summary.json").write_text(
        SGLANG_RUN.read_text(encoding="utf-8"), encoding="utf-8"
    )
    vllm_dir = tmp_path / "runs" / "vllm-gr-unconstrained"
    vllm_dir.mkdir(parents=True)
    (vllm_dir / "vllm-gr-unconstrained-e2e.json").write_text(
        VLLM_GR_UNCONSTRAINED.read_text(encoding="utf-8"), encoding="utf-8"
    )

    sglang = builder.discover_sglang(tmp_path / "runs")
    vllm_gr = builder.discover_vllm_gr(tmp_path / "runs")
    payload = builder.build_payload(sglang, vllm_gr)
    assert payload["schema_version"] == "sglang-vs-vllmgr.comparison.v1"
    assert payload["dates"] == ["2026-12-21"]
    day = payload["days"]["2026-12-21"]
    entry = [item for item in day["scenarios"] if item["key"] == "bw128-in1024"][0]
    assert entry["miss"]["mean"]["sglang"] > 0 and entry["miss"]["mean"]["vllm_gr"] > 0
    assert entry["hit"]["mean"]["delta_pct"] < 0
    assert set(entry["miss"]) == {"mean", "p50", "p90", "p95", "p99"}
    assert (entry["beam"], entry["batch"], entry["input"]) == (128, 1, 1024)
    assert day["engines"]["sglang"]["revision"] == "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
    assert day["engines"]["vllm_gr"]["revision"] == "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
    assert "summary" not in day
    markdown = builder.dashboard_markdown(True)
    assert "sglang-vs-statistic" in markdown
    assert "<h2>E2E miss</h2>" in markdown and "<h2>E2E hit</h2>" in markdown
    assert "sglang-vs-miss-scenarios-toggle" in markdown
    assert "sglang-vs-hit-scenarios-toggle" in markdown


@pytest.mark.cpu_test
def test_sglang_stage_latency_metrics_are_validated() -> None:
    builder = load_builder()
    summary = deepcopy(load_sglang())
    for name in STAGE_METRICS:
        summary["results"]["latency_ms"][name] = _stage_distribution(5.0)
    builder.validate_sglang_summary(summary)

    broken = deepcopy(summary)
    broken["results"]["latency_ms"]["decode"]["p90"] = -1.0
    with pytest.raises(ValueError, match="results.latency_ms.decode"):
        builder.validate_sglang_summary(broken)


@pytest.mark.cpu_test
def test_compare_builder_includes_stage_metrics(tmp_path) -> None:
    builder = load_compare_builder()
    summary = deepcopy(load_sglang())
    for name in STAGE_METRICS:
        summary["results"]["latency_ms"][name] = _stage_distribution(5.0)
    sglang_dir = tmp_path / "runs" / "sglang"
    sglang_dir.mkdir(parents=True)
    (sglang_dir / "sglang-summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )

    artifact = json.loads(VLLM_GR_UNCONSTRAINED.read_text(encoding="utf-8"))
    for scenario in artifact["scenarios"]:
        scenario.setdefault("metrics", {})["stage_ms"] = {
            name: _stage_distribution(4.0) for name in STAGE_METRICS
        }
    vllm_dir = tmp_path / "runs" / "vllm-gr-unconstrained"
    vllm_dir.mkdir(parents=True)
    (vllm_dir / "vllm-gr-unconstrained-e2e.json").write_text(
        json.dumps(artifact), encoding="utf-8"
    )

    sglang = builder.discover_sglang(tmp_path / "runs")
    vllm_gr = builder.discover_vllm_gr(tmp_path / "runs")
    payload = builder.build_payload(sglang, vllm_gr)
    day = payload["days"]["2026-12-21"]
    entry = [item for item in day["scenarios"] if item["key"] == "bw128-in1024"][0]
    for name in STAGE_METRICS:
        cell = entry[name]["mean"]
        assert cell["sglang"] == pytest.approx(5.0)
        assert cell["vllm_gr"] == pytest.approx(4.0)
        assert cell["delta_pct"] == pytest.approx(-20.0)
    markdown = builder.dashboard_markdown(True)
    assert "<h2>Prefill miss</h2>" in markdown
    assert "<h2>Avg Prefill</h2>" in markdown
    assert "<h2>Decode total (token 1+)</h2>" in markdown
    for name in STAGE_METRICS:
        assert f"sglang-vs-{name}-scenarios-toggle" in markdown

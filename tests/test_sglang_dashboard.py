from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
SCRIPT = WORKTREE / "scripts" / "build_vllm_gr_dashboard.py"
COMPARE_SCRIPT = WORKTREE / "scripts" / "build_sglang_vs_vllm_gr.py"
VLLM_RUN = (
    WORKTREE / "runs" / "vllm-gr" / "L20" / "2026-12-16"
    / "daily-offline-2026-12-16-2a5c7533-bw128-in1024-c1-mr-v2" / "vllm-gr-summary.json"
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


def _distribution(value: float) -> dict:
    return {
        "mean": value,
        "std": 1.0,
        "p50": value,
        "p90": value + 1.0,
        "p95": value + 2.0,
        "p99": value + 3.0,
        "unit": "ms",
    }


def make_sglang_summary() -> dict:
    return {
        "schema_version": "sglang.daily.v1",
        "run": {
            "id": "daily-sglang-graph-2026-12-21-867aedc9-bw128-in1024-c1",
            "date": "2026-12-21",
            "started_at": "2026-12-21T00:00:00+08:00",
            "finished_at": "2026-12-21T00:00:30+08:00",
            "status": "success",
            "trend_eligible": True,
            "baseline_eligible": True,
            "qualification_reasons": [],
        },
        "source": {
            "repository": "sglang",
            "git_sha": "867aedc9a3",
            "tracked_clean": True,
        },
        "environment": {
            "host": "L20",
            "hardware": "L20",
            "gpu": {
                "count": 1,
                "name": "NVIDIA L20",
                "memory_mib": 46068,
                "driver_version": "595.112.07",
            },
            "container": {
                "name": "sglang-l20",
                "image": "lmsysorg/sglang:latest-runtime",
            },
            "runtime": {
                "sglang_version": "1.0.2.dev20261221+g867aedc9a3",
                "torch_version": "2.15.0+cu132",
            },
        },
        "model": {
            "id": "OpenOneRec/OneRec-1.7B",
            "generation_config_source": "model",
            "revision": "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b",
            "trie": None,
        },
        "dataset": {
            "kind": "real",
            "representative": True,
            "name": "OpenOneRec/OpenOneRec-RecIF",
            "task": "video",
            "path": "/daily-benchmark/data/video/video_test.parquet",
            "sha256": "0" * 64,
            "selection": {
                "sample_count": 4,
                "strategy": "seeded-sample",
                "shuffle": True,
                "sample_ids_sha256": "1" * 64,
            },
        },
        "scenario": {
            "key": "bw128-in1024",
            "name": "RecIF video · sglang beam-128 · input-1024 · offline-c1",
            "endpoint": "sglang.Engine.generate",
            "pipeline_version": "sglang-unconstrained-beam-graph-v1",
            "backend": "sglang-offline",
            "execution_mode": "offline",
            "beam_search": True,
            "num_prompts": 4,
            "n": 128,
            "batch_size": 1,
            "input_tokens_target": 1024,
            "max_concurrency": 1,
            "warmup_requests": 4,
            "sweep": {"axis": "beam_width", "beam_width": 128, "input_tokens": 1024},
            "server_args": {},
            "benchmark_args": {},
        },
        "results": {
            "requests": {"completed": 4, "failed": 0},
            "duration_seconds": 1.0,
            "tokens": {
                "input_total": 4096,
                "output_total": 12,
                "output_semantics": "single-sequence",
            },
            "throughput": {
                "requests_per_second": 4.0,
                "output_tokens_per_second": 12.0,
                "total_tokens_per_second": 4108.0,
            },
            "latency_ms": {
                "e2el": _distribution(60.0),
                "e2el_hit": _distribution(30.0),
            },
            "samples": {
                "e2el_ms": [60.0, 60.0, 60.0, 60.0],
                "e2el_hit_ms": [30.0, 30.0, 30.0, 30.0],
                "input_tokens": [1024, 1024, 1024, 1024],
                "output_tokens": [3, 3, 3, 3],
            },
        },
        "artifacts": [],
        "protocol": {"name": "unconstrained-beam", "beam": {"max_new_tokens": 3}},
    }


def make_vllm_gr_artifact() -> dict:
    return {
        "schema_version": "vllm-gr.onerec.unconstrained.e2e.v1",
        "run_date": "2026-12-21",
        "recorded_at": "2026-12-21T00:00:00+08:00",
        "model": {
            "path": "/root/.cache/huggingface/onerec-1.7b",
            "revision": "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b",
            "vllm_version": "0.36.0",
            "torch_version": "2.14.0+cu130",
            "cuda_device": "NVIDIA L20",
        },
        "prompts_dir": "/vllm-gr-bench/prompts",
        "scenarios": [
            {
                "key": "bw128-in1024",
                "beam_width": 128,
                "input_length": 1024,
                "batch_size": 1,
                "recorded_at": "2026-12-21T00:00:00+08:00",
                "metrics": {
                    "e2e_ms": {
                        "beam_miss": _distribution(20.0),
                        "beam_hit": _distribution(15.0),
                    }
                },
            }
        ],
    }


def load_sglang() -> dict:
    return make_sglang_summary()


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
    (tmp_path / "vllm-gr-summary").mkdir()
    (tmp_path / "vllm-gr-summary" / "vllm-gr-summary.json").write_text(
        VLLM_RUN.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "sglang-summary").mkdir()
    (tmp_path / "sglang-summary" / "sglang-summary.json").write_text(
        json.dumps(make_sglang_summary()), encoding="utf-8"
    )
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
    summary = load_sglang()
    merged_sglang = {
        "schema_version": "sglang-unconstrained-e2e.v1",
        "run_date": summary["run"]["date"],
        "scenarios": [summary],
    }
    (sglang_dir / "sglang-unconstrained-e2e.json").write_text(
        json.dumps(merged_sglang), encoding="utf-8"
    )
    vllm_dir = tmp_path / "runs" / "vllm-gr-unconstrained"
    vllm_dir.mkdir(parents=True)
    (vllm_dir / "vllm-gr-unconstrained-e2e.json").write_text(
        json.dumps(make_vllm_gr_artifact()), encoding="utf-8"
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
    merged_sglang = {
        "schema_version": "sglang-unconstrained-e2e.v1",
        "run_date": summary["run"]["date"],
        "scenarios": [summary],
    }
    (sglang_dir / "sglang-unconstrained-e2e.json").write_text(
        json.dumps(merged_sglang), encoding="utf-8"
    )

    artifact = make_vllm_gr_artifact()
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

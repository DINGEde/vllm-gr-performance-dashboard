from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
SCRIPT = WORKTREE / "scripts" / "build_vllm_gr_dashboard.py"
SGLANG_RUN = (
    WORKTREE / "runs" / "sglang" / "L20" / "2026-12-17"
    / "daily-sglang-graph-2026-12-17-47a7e2e0-bw128-in1024-c1" / "sglang-summary.json"
)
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


def load_sglang() -> dict:
    return json.loads(SGLANG_RUN.read_text(encoding="utf-8"))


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
def test_discover_runs_merges_sglang_and_vllm_gr(tmp_path) -> None:
    builder = load_builder()
    for name, source in (("vllm-gr-summary.json", VLLM_RUN), ("sglang-summary.json", SGLANG_RUN)):
        folder = tmp_path / name.removesuffix(".json")
        folder.mkdir()
        (folder / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    runs = builder.discover_runs(tmp_path)
    schemas = sorted(item["summary"]["schema_version"] for item in runs)
    assert schemas == ["sglang.daily.v1", "vllm-gr.daily.v1"]

    payload = builder.build_payload(runs)
    assert len(payload["runs"]) == 2
    assert {run["schema_version"] for run in payload["runs"]} == {
        "sglang.daily.v1",
        "vllm-gr.daily.v1",
    }
    # One picker row per scenario key; the vllm-gr label wins for a shared cell.
    scenario = [item for item in payload["scenarios"] if item["key"] == "bw128-in1024"][0]
    assert scenario["label"].startswith("RecIF video · beam-128")
    # The vllm-gr-only payload fields stay vllm-gr-only.
    assert payload["phase_version"] != "mixed"
    assert payload["vllm_034_versions"]
    assert all(run["scenario"]["backend"] == "sglang-offline"
               for run in payload["runs"] if run["schema_version"] == "sglang.daily.v1")

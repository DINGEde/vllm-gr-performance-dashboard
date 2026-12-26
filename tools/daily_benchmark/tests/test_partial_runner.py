"""Exercise the actual runner's matrix/publish shell code with fake Docker/Git."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "daily_runner.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH or os.name == "nt", reason="requires POSIX bash")


def run_section(tmp_path, failure, specs, runners="v1", source_sha=""):
    """Run the runner's matrix/publish section against fake Docker and Git."""
    section = RUNNER.read_text().split('image="$(docker inspect', 1)[1]
    section = 'image="$(docker inspect' + section
    preamble = r'''
set -Eeuo pipefail
matrix_dir="$TEST_ROOT/matrix"
container_matrix_dir="$matrix_dir"
dashboard_dir="$TEST_ROOT/dashboard"
mkdir -p "$matrix_dir" "$dashboard_dir/.git"
scenario_specs=(__SPECS__)
model_runners=(__RUNNERS__)
container=fake
container_project_dir="$TEST_ROOT"
container_script_dir="$TEST_ROOT/tools/daily_benchmark"
container_data_dir="$TEST_ROOT"
run_date=2026-09-08
git_short=abcdef12
git_sha=abcdef12
git_subject='Example change (#123)'
git_branch=main
source_branch=main
project_dir="$TEST_ROOT"
script_dir="$TEST_ROOT"
remote_ref=refs/remotes/origin/main
run_suffix=''
matrix_id=test-matrix
lightweight_timing=0
hf_endpoint=unused
numpy_disabled_cpu_features=unused
model_id=unused
num_prompts=100
warmup_requests=4
diagnostic_prompts=20
worker_diagnostic_prompts=20
prefill_graph_kv_bound=4096
prefill_graph_max_bucket=8192
prefill_graph_bucket_step=128
host_name=L20
push_dashboard=1
dry_run=0
if [[ "$FAILURE" == dry_* ]]; then dry_run=1; fi
python3() { mkdir -p "$matrix_dir/source"; }
docker() {
  if [[ "$1" == inspect || "$1" == image ]]; then echo fake; return 0; fi
  if [[ "$*" == *compat.check_vllm_runtime* ]]; then
    [[ "$*" == *"PYTHONPATH=$matrix_dir/source"* ]] || return 33
    if [[ "$FAILURE" == *incompatible ]]; then
      echo "Unsupported vllm version: found 0.36.0rc0, required 0.36.0." >&2
      return 1
    fi
    echo "runtime compatible"
    return 0
  fi
  if [[ "$*" == *run_offline_benchmark.py* ]]; then
    printf '%s\n' "$*" >>"$TEST_ROOT/docker-calls"
    if [[ "$*" == *--unconstrained-e2e* ]]; then
      if [[ "$FAILURE" == comparison ]]; then return 20; fi
      printf '{}' >"$scenario_dir/unconstrained.json"
      return 0
    fi
    if [[ "$FAILURE" == worker && "$*" == *worker-diagnostic* ]]; then return 19; fi
    if [[ "$FAILURE" == v2 && "$*" == *VLLM_USE_V2_MODEL_RUNNER=1* ]]; then return 18; fi
    if [[ "$FAILURE" == all || ( "$FAILURE" == benchmark && "$beam_width" == 128 ) ]]; then return 17; fi
    printf '{}' >"$scenario_dir/raw-result.json"
  elif [[ "$*" == *generate_summary.py* ]]; then
    printf '%s\n' "$*" >>"$TEST_ROOT/summary-calls"
    if [[ "$FAILURE" == mismatch && "$*" == *--unconstrained-result* ]]; then return 21; fi
    if [[ "$FAILURE" == summary && "$beam_width" == 128 ]]; then echo 'missing --git-subject' >&2; return 2; fi
    printf '{}' >"$scenario_dir/vllm-gr-summary.json"
  fi
}
git() {
  printf '%s\n' "$*" >>"$TEST_ROOT/git-calls"
  if [[ "$FAILURE" == source_moved && "$*" == *'rev-parse'* ]]; then echo changed; return 0; fi
  if [[ "$*" == *'branch --show-current'* ]]; then echo main; fi
  if [[ "$*" == *'rev-parse'* ]]; then echo abcdef12; fi
  if [[ "$*" == *'diff --cached --quiet'* ]]; then return 1; fi
  return 0
}
'''.replace("__SPECS__", specs).replace("__RUNNERS__", runners)
    env = dict(os.environ, TEST_ROOT=str(tmp_path), FAILURE=failure, SOURCE_SHA=source_sha)
    return subprocess.run([BASH, "-c", preamble + section], env=env, capture_output=True, text=True)


@pytest.mark.parametrize("failure,expected,exit_code", [
    ("benchmark", 2, 1), ("summary", 2, 1), ("all", 0, 1), ("none", 3, 0),
    ("worker", 3, 1),
])
def test_partial_publication(tmp_path, failure, expected, exit_code):
    result = run_section(tmp_path, failure, "64:1024 128:1024 256:1024")
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert len(list((tmp_path / "dashboard").rglob("vllm-gr-summary.json"))) == expected
    status = (tmp_path / "matrix/scenario-status.tsv").read_text()
    assert status.count("\tsuccess\t") == expected
    assert status.count("\trunning\t") == 3
    if expected:
        assert " push" in (tmp_path / "git-calls").read_text()
    if failure == "summary":
        assert len(list((tmp_path / "matrix").rglob("raw-result.json"))) == 3
    calls = (tmp_path / "docker-calls").read_text().splitlines()
    assert all("VLLM_GR_LIGHTWEIGHT_TIMING=0" in c for c in calls[:3])
    assert all("VLLM_GR_LIGHTWEIGHT_TIMING=1" in c for c in calls[3:])


def test_batched_scenario_reports_batch_and_skips_worker(tmp_path):
    """A batch above 1 keeps its own row and needs no Worker CPU-timing pass."""
    result = run_section(tmp_path, "none", "128:1024:4 128:2048")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list((tmp_path / "dashboard").rglob("vllm-gr-summary.json"))) == 2

    status = (tmp_path / "matrix/scenario-status.tsv").read_text()
    assert status.count("\tsuccess\t") == 2
    assert status.count("\trunning\t") == 2
    assert status.count("\tworker_running\t") == 1
    assert status.count("\tworker_skipped\t") == 1

    dirs = sorted(item.name for item in (tmp_path / "matrix").iterdir() if item.is_dir())
    assert "daily-offline-2026-09-08-abcdef12-bw128-in1024-b4-c1" in dirs
    # An explicit batch of 1 is the historical single-request row: same id, no
    # extra token, so its existing history and trend line stay attached.
    assert "daily-offline-2026-09-08-abcdef12-bw128-in2048-c1" in dirs

    calls = (tmp_path / "docker-calls").read_text().splitlines()
    assert len(calls) == 3, calls
    assert calls[0].endswith("--batch-size 4"), calls[0]
    assert calls[1].endswith("--batch-size 1"), calls[1]
    assert "worker-diagnostic" in calls[2]
    assert "run_offline_benchmark.py" in calls[2]


def test_customer_profile_row_carries_its_beam_schedule(tmp_path):
    """The customer row passes its own schedule and widens the Prefill grid."""
    result = run_section(tmp_path, "none", "1024:4096:4:customer")
    assert result.returncode == 0, result.stdout + result.stderr

    calls = (tmp_path / "docker-calls").read_text().splitlines()
    # Batch 4 needs no single-request Worker CPU-timing pass.
    assert len(calls) == 1, calls
    benchmark = calls[0]
    assert benchmark.endswith("--result-width 1000"), benchmark
    for expected in (
        "--max-tokens 3",
        "--dynamic-beam-widths 256,512,1024",
        "--per-parent-beam-widths 256,128,64",
        # 4 requests x 4096 Prefill tokens does not fit the default 8192 grid.
        "VLLM_GR_PREFILL_GRAPH_MAX_BUCKET=16384",
    ):
        assert expected in benchmark, benchmark

    dirs = sorted(item.name for item in (tmp_path / "matrix").iterdir() if item.is_dir())
    assert "daily-offline-2026-09-08-abcdef12-bw1024-in4096-b4-c1" in dirs
    summaries = list((tmp_path / "dashboard").rglob("vllm-gr-summary.json"))
    assert len(summaries) == 1


@pytest.mark.parametrize("failure,expected", [("none", 6), ("v2", 3)])
def test_dual_runner_matrix_keeps_v1_when_v2_fails(tmp_path, failure, expected):
    result = run_section(tmp_path, failure, "128:1024:1 128:1024:2 128:1024:4", "v1 v2")
    assert result.returncode == (1 if failure == "v2" else 0), result.stdout + result.stderr
    summaries = list((tmp_path / "dashboard").rglob("vllm-gr-summary.json"))
    assert len(summaries) == expected
    calls = (tmp_path / "docker-calls").read_text().splitlines()
    formal = [c for c in calls if "worker-diagnostic" not in c]
    assert len(formal) == 6
    assert sum("VLLM_USE_V2_MODEL_RUNNER=1" in c for c in formal) == 3
    for call in formal:
        assert "VLLM_GR_PREFILL_GRAPH_MAX_BUCKET=8192" in call
        if "VLLM_USE_V2_MODEL_RUNNER=1" in call:
            assert "--diagnostic-prompts 20" in call
            assert "-mr-v2/" in call
    worker = [c for c in calls if "worker-diagnostic" in c]
    assert sum("VLLM_USE_V2_MODEL_RUNNER=0" in call for call in worker) == 1
    v2_worker = [call for call in worker if "VLLM_USE_V2_MODEL_RUNNER=1" in call]
    assert len(v2_worker) == (0 if failure == "v2" else 3)
    if v2_worker:
        assert all("--diagnostic-prompts 0" in call for call in v2_worker)
        assert v2_worker[-1].endswith("--batch-size 4")


def test_pinned_retry_retains_snapshot_when_branch_advances(tmp_path):
    unpinned = run_section(tmp_path / "unpinned", "source_moved", "128:1024:2", "v2")
    assert unpinned.returncode == 1
    assert not list((tmp_path / "unpinned/dashboard").rglob("vllm-gr-summary.json"))
    pinned = run_section(tmp_path / "pinned", "source_moved", "128:1024:2", "v2", "a" * 40)
    assert pinned.returncode == 0, pinned.stdout + pinned.stderr
    assert len(list((tmp_path / "pinned/dashboard").rglob("vllm-gr-summary.json"))) == 1

@pytest.mark.parametrize("failure", ["none", "comparison", "mismatch"])
def test_unconstrained_e2e_keeps_one_summary_per_scenario(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("UNCONSTRAINED_E2E", "1")
    result = run_section(tmp_path, failure, "128:128 1024:4096:4:customer", "v2")
    assert result.returncode == int(failure != "none"), result.stdout + result.stderr
    assert len(list((tmp_path / "dashboard").rglob("vllm-gr-summary.json"))) == 2
    calls = (tmp_path / "docker-calls").read_text().splitlines()
    comparisons = [call for call in calls if "--unconstrained-e2e" in call]
    assert len(comparisons) == 2
    assert all("--diagnostic-prompts 0" in call for call in comparisons)
    assert "--dynamic-beam-widths 256,512,1024" in comparisons[1]
    summaries = (tmp_path / "summary-calls").read_text()
    assert summaries.count("--unconstrained-result") == (0 if failure == "comparison" else 2)


@pytest.mark.parametrize("mode", ["incompatible", "dry_incompatible", "dry_compatible"])
def test_runtime_preflight_before_benchmarks(tmp_path, mode):
    result = run_section(tmp_path, mode, "128:1024", "v2")
    if mode.endswith("incompatible"):
        assert result.returncode == 2
        assert "found 0.36.0rc0, required 0.36.0" in result.stderr
        assert "No scenarios started" in result.stderr
        assert not (tmp_path / "matrix/dataset-verification.json").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert "runtime compatible" in result.stdout
        assert "preflight OK" in result.stdout
    assert not (tmp_path / "docker-calls").exists()
    assert not (tmp_path / "git-calls").exists()

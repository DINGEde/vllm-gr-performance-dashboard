"""Exercise the host launcher with local Git refs and no Docker daemon or card."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

LAUNCHER = Path("tools/daily_benchmark/npu_v2_daily_main.sh")
ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt":
    # Avoid the Windows WSL shim. Use the Bash installed with Git.
    git_exe = shutil.which("git")
    BASH = (
        shutil.which("bash", path=str(Path(git_exe).parents[1] / "bin"))
        if git_exe
        else None
    )

pytestmark = [pytest.mark.cpu_test, pytest.mark.skipif(not BASH, reason="needs Bash")]

# Only the installation marker and the dependency probe are allowed in check mode.
HOST = r"""
python3() { "$TEST_PYTHON" "$@"; }
flock() { return 0; }
docker() {
  case "$*" in
    "inspect --format {{.Id}} test-container") echo test-id ;;
    "exec test-id cat /opt/ascend-build/gr.manual.revision") echo "$INSTALLED" ;;
    "exec -i -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 test-id /opt/venv/bin/python -I -B -c "*)
      shift 6
      python3 "$@" ;;
    *) echo "Unexpected Docker call: $*" >&2; return 99 ;;
  esac
}
source dashboard/tools/daily_benchmark/npu_v2_daily_main.sh
"""


def git(repo, *args):
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "core.autocrlf=false",
            *args,
        ],
        text=True,
    ).strip()


def launch(tmp_path, *args, success=True, **settings):
    # A private dashboard checkout also tests the default path from a different cwd.
    script = tmp_path / "dashboard" / LAUNCHER
    script.parent.mkdir(parents=True, exist_ok=True)
    code = (ROOT / LAUNCHER).read_text(encoding="utf8")
    host = HOST
    if args == ("matrix",):
        code = re.sub(r"(?m)^default_specs=.*$", 'default_specs="1:128:128 1:128:512 1:128:1024"', code)
        host = HOST.replace("docker() {", "check_docker() {").replace(
            "source dashboard/", MATRIX_HOST + "\nsource dashboard/"
        )
    script.write_bytes(code.encode())
    helper = LAUNCHER.with_name("npu_v2_native.sh")
    (tmp_path / "dashboard" / helper).write_bytes((ROOT / helper).read_text().encode())
    for file in (
        "tools/daily_benchmark/npu_v2_publish.py",
        "tools/daily_benchmark/run_offline_benchmark_npu.py",
        "tools/daily_benchmark/collect_npu_v2_changes.py",
        "scripts/build_npu_v2_dashboard.py",
        "scripts/build_npu_dashboard.py",
    ):
        dest = tmp_path / "dashboard" / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / file, dest)
    env = {
        k: os.environ[k]
        for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP")
        if k in os.environ
    }
    result = subprocess.run(
        [BASH, "-c", host, "test", *args],
        check=False,
        cwd=tmp_path,
        env=dict(
            env,
            HOME=tmp_path.as_posix(),
            PROJECT_DIR="mirror.git",
            TEST_PYTHON=Path(sys.executable).as_posix(),
            CONTAINER_NAME="test-container",
            GIT_ALLOW_PROTOCOL="file",
            **settings,
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    assert (result.returncode == 0) == success, result.stdout
    assert "Unexpected Docker call" not in result.stdout
    return result.stdout


def test_outbox_modes_without_card_or_docker(tmp_path):
    for mode in ("pending", "publish"):
        assert "No pending results" in launch(tmp_path, mode)
    assert "disabled" in launch(tmp_path, "publish", success=False, PUSH_DASHBOARD="0")


def test_daily_skips_only_complete_remote_day(tmp_path):
    launch(tmp_path, "pending")
    board = tmp_path / "dashboard"
    git(board, "init", "-q", "-b", "main")
    today = board / "runs/vllm-gr-npu-v2/910B1" / date.today().isoformat() / "OneRec-1.7B"
    for batch in (1, 2, 4):
        for beam in (128, 256):
            for length in (128, 512, 1024, 5120, 10240):
                path = today / f"b{batch}-bw{beam}-in{length}" / "vllm-gr-npu-v2.json"
                path.parent.mkdir(parents=True)
                path.touch()
    git(board, "add", ".")
    git(board, "commit", "-qm", "published")
    git(tmp_path, "clone", "--bare", "-q", "dashboard", "origin.git")
    git(board, "remote", "add", "origin", "../origin.git")
    assert "Skipping duplicate" in launch(tmp_path, "daily", NPU_DEVICE_ID="6")
    git(board, "rm", "-q", path.relative_to(board).as_posix())
    git(board, "commit", "-qm", "partial")
    git(board, "push", "-q", "origin", "main")
    assert "incomplete or different" in launch(tmp_path, "daily", NPU_DEVICE_ID="6", success=False)


def make_mirror(tmp_path):
    repo = tmp_path / "gr"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")

    def commit(path, content):
        file = repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content.encode())
        git(repo, "add", ".")
        git(repo, "commit", "-qm", path)
        return git(repo, "rev-parse", "HEAD")

    native = repo / "vllm_gr/platforms/npu"
    native.mkdir(parents=True)
    for module in ["__init__", "model_runner", "beam_runner", "acl_graph", "platform"]:
        (native / f"{module}.py").touch()
    (repo / "vllm_gr/__init__.py").touch()
    requirements = repo / "requirements"
    requirements.mkdir()
    (requirements / "npu.txt").write_bytes(b"-r cpu.txt\n")
    (requirements / "cpu.txt").write_bytes(b"-r common.txt\n")
    (repo / "docker").mkdir()
    (repo / "docker/Dockerfile.npu.ci").write_bytes(b"FROM base\n")
    installed = commit("requirements/common.txt", "packaging>=1\n")
    git(tmp_path, "clone", "--bare", "-q", "gr", "mirror.git")
    return installed, commit


def test_split_backend_requires_complete_source_and_checks_packaging(tmp_path):
    installed, commit = make_mirror(tmp_path)
    root = tmp_path / "gr"
    native = root / "vllm_gr/platforms/npu"
    for name in ("model_runner", "beam_runner", "acl_graph", "platform"):
        (native / f"{name}.py").unlink()
    for path in (
        "vllm_ascend_native/__init__.py", "vllm_ascend_native/platform.py",
        "vllm_ascend_native/worker/model_runner.py", "vllm_ascend_native/graph/manager.py",
        "vllm_gr/platforms/npu/gr/runner.py", "vllm_gr/platforms/npu/gr/worker.py",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).touch()
    commit("vllm_ascend_native/README.md", "incomplete")
    beam = "vllm_gr/platforms/npu/gr/beam/runner.py"
    assert f"check GR native API: {beam}" in launch(
        tmp_path, "check", INSTALLED=installed, success=False
    )
    target = commit(beam, "# split beam execution\n")
    output = launch(tmp_path, "check", INSTALLED=installed)
    assert "Ascend backend: split" in output and f"PASS check: GR {target}" in output
    commit("pyproject.toml", "[build-system]\nrequires = []\n")
    assert "Native build inputs need review:\npyproject.toml" in launch(
        tmp_path, "check", INSTALLED=installed, success=False
    )
    assert "Ascend backend: integrated" in launch(
        tmp_path, "check", INSTALLED=installed, GR_BENCH_SHA=installed
    )


def test_ci_dockerfile_is_informational_only(tmp_path):
    installed, commit = make_mirror(tmp_path)
    recipe = "docker/Dockerfile.npu.ci"
    target = commit(recipe, "FROM updated\n")
    output = launch(tmp_path, "check", INSTALLED=installed)
    assert f"INFO: {recipe} changed" in output
    assert f"PASS check: GR {target}" in output

    commit("requirements/common.txt", "packaging>=9999\n")
    output = launch(tmp_path, "check", INSTALLED=installed, success=False)
    assert "packaging>=9999: installed" in output

    constraints = "docker/ascend/runtime-constraints.txt"
    commit(constraints, "torch==9999\n")
    output = launch(tmp_path, "check", INSTALLED=installed, success=False)
    assert f"Native build inputs need review:\n{constraints}" in output


def test_check_tracks_main_pins_source_and_blocks_drift(tmp_path):
    installed, commit = make_mirror(tmp_path)
    target = commit("vllm_gr/__init__.py", "# updated\n")

    check = launch(tmp_path, INSTALLED=installed)
    assert f"PASS check: GR {target}" in check
    assert "No card used or data published" in check
    pinned = launch(tmp_path, "check", INSTALLED=installed, GR_BENCH_SHA=installed)
    assert f"PASS check: GR {installed}" in pinned
    commit("requirements/common.txt", "packaging>=9999\n")
    assert "packaging>=9999: installed" in launch(
        tmp_path, "check", success=False, INSTALLED=installed
    )
    commit("setup.py", "# new native inputs\n")
    assert "Native build inputs need review" in launch(
        tmp_path, "check", success=False, INSTALLED=installed
    )


@pytest.mark.parametrize(
    "mode,settings,message",
    [
        ("matrix", {"NPU_MEMORY_RETRIES": "-1"}, "invalid NPU_MEMORY_RETRIES"),
        ("smoke", {}, "select one allocated NPU_DEVICE_ID"),
        ("matrix", {"NPU_DEVICE_ID": "0,1"}, "select one allocated NPU_DEVICE_ID"),
        ("daily", {"PUSH_DASHBOARD": "0"}, "Use matrix for a local run"),
        ("daily", {"NPU_DEVICE_ID": "6", "NUM_PROMPTS": "16"}, "only a full daily run"),
    ],
)
def test_invalid_jobs_stop_before_docker(tmp_path, mode, settings, message):
    assert message in launch(tmp_path, mode, success=False, **settings)


# Exercise the real matrix loop, driver exit codes, validator and snapshot builder.
# Only the Docker transport and wall-clock sleep are fake.
MATRIX_HOST = r"""
sleep() { echo "sleep $*" >> calls; }
docker() {
  case "$*" in
    "exec test-id mktemp "*) echo /opt/gr-local/dashboard.12345678 ;;
    "exec test-id mkdir "*|"exec test-id /bin/bash "*|"exec test-id rm "*|"cp "*"/driver.py") return 0 ;;
    "exec -i test-id tar "*|"exec -i test-id /bin/bash "*) cat >/dev/null ;;
    "exec test-id sha256sum "*) sha256sum "gr/${4#*/gr/}" ;;
    "exec -i -e ASCEND_RT_VISIBLE_DEVICES=6 "*)
      while [[ $1 != native ]]; do shift; done
      shift
      if [[ $1 == python ]]; then cat >/dev/null; return; fi
      [[ "$*" == *--check-startup-memory* ]] || return 1
      while [[ $1 != --output ]]; do shift; done
      echo "${2##*/}" >> calls
      if [[ "$BLOCKED" == 1 || ! -e ready ]]; then
        touch ready
        return 75
      fi
      if [[ $2 == *in128.1.json ]]; then return 1; fi
      return 0 ;;
    "cp test-id:"*)
      if [[ $2 == *in512.1.json ]]; then
        echo '{}' > "$3"
      else
        cp "${2##*/}" "$3"
      fi ;;
    *) check_docker "$@" ;;
  esac
}
"""


def scenario(input_length):
    hit = input_length > 128
    status = "verified" if hit else "no_reusable_block"
    cache = dict(status=status, pairs=1, observed_pairs=1, first_cached_tokens=0,
                 repeat_cached_tokens=128 if hit else 0, verified=hit,
                 verified_pairs=int(hit), samples=[{"status": status}])
    sample = dict(e2e_ms=[2], prefill_ms=[1], decode_ms=[1])
    return dict(
        schema_version="vllm-gr.offline.raw.v2", device="npu", distributions={},
        batch_size=1, beam_width=128, input_length=input_length, generated_steps=3,
        failed=0, completed=1, num_prompts=1, miss=sample, hit=sample,
        engine_config=dict(device_id="6", block_size=128, runtime="native-ascend",
                           npu_execution="graph"),
        npu_beam_graph=dict(verified=True, scope="canonical"),
        prefix_cache=dict(cache, scope="canonical"),
        diagnostic=dict(num_prompts=1, miss=sample, hit=sample,
                        prefix_cache=dict(cache, scope="diagnostic")),
    )


@pytest.mark.parametrize("case", ["recovered", "bad_graph", "low_memory"])
def test_matrix_memory_wait_and_retry(tmp_path, case):
    installed, _ = make_mirror(tmp_path)
    for length, attempt in [(128, 2), (512, 2), (1024, 1)]:
        raw = scenario(length)
        if case == "bad_graph" and length == 512:
            raw["npu_beam_graph"]["verified"] = False
        (tmp_path / f"b1-bw128-in{length}.{attempt}.json").write_text(json.dumps(raw))
    output = launch(
        tmp_path, "matrix", success=case == "recovered",
        INSTALLED=installed, BLOCKED=str(int(case == "low_memory")),
        NPU_MEMORY_RETRIES="1", NPU_DEVICE_ID="6", NUM_PROMPTS="1",
        RESULTS_DIR="results",
    )
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[:3] == ["b1-bw128-in128.1.json", "sleep 60", "b1-bw128-in128.1.json"]
    if case == "low_memory":
        assert len(calls) == 3
        assert "memory wait limit reached" in output
        return
    assert calls[3:] == [
        "b1-bw128-in512.1.json", "b1-bw128-in1024.1.json",
        "b1-bw128-in128.2.json", "b1-bw128-in512.2.json",
    ]
    assert len(list((tmp_path / "results").rglob("benchmark.retry.log"))) == 2
    assert "Retrying 2 failed scenarios" in output
    if case == "bad_graph":
        assert "incomplete matrix, no publish" in output
        assert "2 ok, 1 failed" in output
    else:
        assert "PASS 3/3" in output

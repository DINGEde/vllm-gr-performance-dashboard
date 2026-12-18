"""Exercise the host launcher with local Git refs and no Docker daemon or card."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
    script.write_bytes((ROOT / LAUNCHER).read_bytes().replace(b"\r\n", b"\n"))
    for file in (
        "tools/daily_benchmark/run_offline_benchmark_npu.py",
        "tools/daily_benchmark/collect_npu_v2_changes.py",
        "scripts/build_npu_v2_dashboard.py",
    ):
        dest = tmp_path / "dashboard" / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch()
    env = {
        k: os.environ[k]
        for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP")
        if k in os.environ
    }
    result = subprocess.run(
        [BASH, "-c", HOST, "test", *args],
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


def test_check_tracks_main_pins_source_and_blocks_drift(tmp_path):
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
    for module in ["model_runner", "beam_runner", "acl_graph"]:
        (native / f"{module}.py").touch()
    (repo / "vllm_gr/__init__.py").touch()
    requirements = repo / "requirements"
    requirements.mkdir()
    (requirements / "npu.txt").write_bytes(b"-r cpu.txt\n")
    (requirements / "cpu.txt").write_bytes(b"-r common.txt\n")
    installed = commit("requirements/common.txt", "packaging>=1\n")
    git(tmp_path, "clone", "--bare", "-q", "gr", "mirror.git")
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
        ("smoke", {}, "select one allocated NPU_DEVICE_ID"),
        ("matrix", {"NPU_DEVICE_ID": "0,1"}, "select one allocated NPU_DEVICE_ID"),
        ("daily", {"PUSH_DASHBOARD": "0"}, "Use matrix for a local run"),
        ("daily", {"NPU_DEVICE_ID": "6", "NUM_PROMPTS": "16"}, "only a full daily run"),
    ],
)
def test_invalid_jobs_stop_before_docker(tmp_path, mode, settings, message):
    assert message in launch(tmp_path, mode, success=False, **settings)

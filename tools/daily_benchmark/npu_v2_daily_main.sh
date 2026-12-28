#!/usr/bin/env bash
# Host launcher for the native Ascend dashboard. See npu-v2.md.
# check   compare native build inputs and verify the NPU dependency chain without a card
# smoke   test b4-bw256-in1024 on one allocated card, no publishing
# matrix  run the complete matrix locally
# daily   pull dashboard main, test all 30 on one GR SHA, then publish
# GR_BENCH_SHA (optional) pins an exact commit on fetched origin/main for a manual rerun.
# Cron should leave it unset. The container installation marker is always read-only.
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
export PYTHONDONTWRITEBYTECODE=1
mode="${1:-check}"
launcher_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DASHBOARD_DIR="${DASHBOARD_DIR:-$(cd "$launcher_dir/../.." && pwd -P)}"
DASHBOARD_DIR="$(cd -- "$DASHBOARD_DIR" && pwd -P)"
script_dir="$DASHBOARD_DIR/tools/daily_benchmark"
PROJECT_DIR="${PROJECT_DIR:-/home/wangwei/vllm-gr/vllm-gr-benchmark.git}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-gr-native-a2-all2}"
MODEL_PATH="${MODEL_PATH:-/home/wangwei/vllm-gr/models/OneRec-1.7B}"
CATALOG="${CATALOG:-/home/wangwei/vllm-gr/models/video_constraint_triples.json}"
PROMPT="${PROMPT:-tests/resources/single_one_rec_prompt.txt}"
CACHE_CONTROL="${CACHE_CONTROL:-0}"
NPU_DEVICE_ID="${NPU_DEVICE_ID:-}"
RESULTS_DIR="${RESULTS_DIR:-${TMPDIR:-/tmp}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
NUM_PROMPTS="${NUM_PROMPTS:-100}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-4}"
DIAGNOSTIC_PROMPTS="${DIAGNOSTIC_PROMPTS:-100}"
GENERATED_STEPS="${GENERATED_STEPS:-3}"
EXECUTION="${EXECUTION:-graph}"
PER_SCENARIO_TIMEOUT="${PER_SCENARIO_TIMEOUT:-3600}"
NPU_MEMORY_RETRIES="${NPU_MEMORY_RETRIES:-30}"
# batch:beam:input. Keep the historical thirty scenarios.
default_specs="1:128:128 1:128:512 1:128:1024 1:128:5120 1:128:10240 1:256:128 1:256:512 1:256:1024 1:256:5120 1:256:10240 2:128:128 2:128:512 2:128:1024 2:128:5120 2:128:10240 2:256:128 2:256:512 2:256:1024 2:256:5120 2:256:10240 4:128:128 4:128:512 4:128:1024 4:128:5120 4:128:10240 4:256:128 4:256:512 4:256:1024 4:256:5120 4:256:10240"
SCENARIO_SPECS="$default_specs"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

requested_push="${PUSH_DASHBOARD:-1}"
PUSH_DASHBOARD=0
case "$mode" in
  check) ;;
  smoke)
    NUM_PROMPTS=16
    WARMUP_REQUESTS=2
    DIAGNOSTIC_PROMPTS=4
    SCENARIO_SPECS=4:256:1024 ;;
  matrix) ;;
  daily)
    [[ "$requested_push" == 1 ]] || die "PUSH_DASHBOARD is disabled. Use matrix for a local run."
    PUSH_DASHBOARD=1 ;;
  *) die "usage: bash npu_v2_daily_main.sh check|smoke|matrix|daily" ;;
esac
[[ $# -le 1 ]] || die "only one mode is accepted"
[[ "$CACHE_CONTROL" == 0 && "$EXECUTION" == graph && "$GENERATED_STEPS" == 3 ]] ||
  die "this launcher measures standard three-step graph runs"
if [[ "$mode" != check ]]; then
  [[ "$NPU_MEMORY_RETRIES" =~ ^(0|[1-9][0-9]{0,3})$ ]] || die "invalid NPU_MEMORY_RETRIES"
  [[ "$NPU_DEVICE_ID" =~ ^[0-7]$ ]] || die "select one allocated NPU_DEVICE_ID (0..7)"
fi
# Share a lock across manual and cron invocations of this launcher.
command -v flock >/dev/null || die "flock is required"
exec 9>>"${HOME:?}/.npu-v2-daily-main.lock"
flock -n 9 || die "another daily-main job is already running"
read -r -a specs <<< "$SCENARIO_SPECS"
if [[ "$PUSH_DASHBOARD" == 1 ]]; then
  [[ "$CACHE_CONTROL" == 0 && "$SCENARIO_SPECS" == "$default_specs" &&
     "$EXECUTION" == graph && "$GENERATED_STEPS" == 3 && "$NUM_PROMPTS" == 100 &&
     "$WARMUP_REQUESTS" == 4 && "$DIAGNOSTIC_PROMPTS" == 100 ]] ||
    die "only a full daily run can be published"
  [[ "$(git -C "$DASHBOARD_DIR" branch --show-current)" == main &&
     -z "$(git -C "$DASHBOARD_DIR" status --porcelain --untracked-files=no)" ]] ||
    die "publish requires a clean main"
  before_pull="$(git -C "$DASHBOARD_DIR" rev-parse HEAD)"
  git -C "$DASHBOARD_DIR" pull --ff-only origin main
  dashboard_sha="$(git -C "$DASHBOARD_DIR" rev-parse HEAD)"
  [[ "$dashboard_sha" == "$(git -C "$DASHBOARD_DIR" rev-parse FETCH_HEAD)" ]] ||
    die "dashboard main has unpublished commits"
  # A fast-forward can replace this very file. Restart with the matching
  # launcher and driver, releasing the per-user lock before acquiring it again.
  if ! git -C "$DASHBOARD_DIR" diff --quiet "$before_pull" "$dashboard_sha" -- tools/daily_benchmark/npu_v2_daily_main.sh; then
    exec bash "$script_dir/npu_v2_daily_main.sh" daily 9>&-
  fi
fi
for cmd in git docker python3 sha256sum; do
  command -v "$cmd" >/dev/null || die "missing $cmd in PATH"
done
for file in "$script_dir/run_offline_benchmark_npu.py" "$script_dir/collect_npu_v2_changes.py" \
            "$DASHBOARD_DIR/scripts/build_npu_v2_dashboard.py"; do
  [[ -r "$file" ]] || die "missing dashboard file: $file"
done
cid="$(docker inspect --format '{{.Id}}' "$CONTAINER_NAME")"
installed_sha="$(docker exec "$cid" cat /opt/ascend-build/gr.manual.revision)"
[[ "$installed_sha" =~ ^[0-9a-f]{40}$ ]] || die "invalid installation revision in $CONTAINER_NAME"
git -C "$PROJECT_DIR" cat-file -e "$installed_sha^{commit}" ||
  die "host GR checkout does not contain the installed commit $installed_sha"
# Only use files from the fetched commit. No checkout, reset, or changes to the
# developer's working tree, editable install, or manual installation marker.
log "Fetching vllm-gr origin/main"
git -C "$PROJECT_DIR" fetch --no-tags --no-recurse-submodules origin \
    refs/heads/main:refs/remotes/origin/main || die "fetch failed. Skipping benchmark."
main_sha="$(git -C "$PROJECT_DIR" rev-parse --verify 'refs/remotes/origin/main^{commit}')"
git_sha="${GR_BENCH_SHA:-$main_sha}"
revision="origin/main"
if [[ -n "${GR_BENCH_SHA:-}" ]]; then
  [[ "$git_sha" =~ ^[0-9a-f]{40}$ ]] || die "GR_BENCH_SHA requires a full 40-character commit ID"
  [[ "$(git -C "$PROJECT_DIR" rev-parse --verify "$git_sha^{commit}")" == "$git_sha" ]] &&
    git -C "$PROJECT_DIR" merge-base --is-ancestor "$git_sha" "$main_sha" ||
    die "GR_BENCH_SHA is not a commit reachable from fetched origin/main"
  revision="pinned on origin/main"
fi
git_subject="$(git -C "$PROJECT_DIR" log -1 --format=%s "$git_sha")"
git_branch=native-ascend
log "Installed environment GR $installed_sha"
log "Selected benchmark GR $git_sha ($revision)"
# Compare the installed and requested Git objects, including modes.
# Never execute target setup.py or rebuild the running container here.
collect_requirements() {
  python3 - "$PROJECT_DIR" "$installed_sha" "$git_sha" <<'PY'
import json
import subprocess
import sys

repo, installed, target = sys.argv[1:]
def git(*args):
    return subprocess.check_output(["git", "-C", repo, *args])

ci_recipe = "docker/Dockerfile.npu.ci"
protected = (
    "docker/ascend/runtime-constraints.txt",
    "docker/ascend/xllm-ops-info.patch", "tools/npu/build_xllm_binding.py",
    "tools/packaging/apply_gr_cli_patch.py", "docs/cli/patches", "requirements/npu.txt",
)
# Each entry is a directed pair of exact file blobs, never a path-wide exemption.
# GR 22700435 -> 1f9364b (all2) and bde5b1b5 -> e59b28de (all3).
reviewed = {
    "pyproject.toml": {
        ("4845c8fa8ea14882f5ce70d460a6e346dd4f61e8",
         "463b15d9acb9d3db7a783b26827c37b60fee9dac"): "pytest mlu_test marker",
        ("463b15d9acb9d3db7a783b26827c37b60fee9dac",
         "5cc639ab5b6c089018ffc4ffed66acc63ec1f1dc"): "BuildKit vertexes spelling exception (#1259)",
    },
    "setup.py": {
        ("3bd5de9755666c52aa726c7d64cc35d7505e1c4d",
         "53f0ba7cb4bf1b421a4b8afdb1716210c0518ced"): "MLU and sdist target selection",
        ("88e1f3215a59a83206c57659ed8a9060572c6261",
         "1585df6e24789e0faa230fa997fed64de1270b2c"): "warning for unset VLLM_GR_TARGET_DEVICE (#1119)",
    },
    "requirements/cpu.txt": {
        ("9682db6bda711defca7e8364d86d88dbd0d56d8a",
         "0b9529363701de9d0280519cc4f4a6e231193491"): "pandas moved from common",
    },
}
changes = git("diff", "--no-renames", "--raw", "-z", "--no-abbrev", installed, target,
              "--", ci_recipe, *protected, *reviewed).split(b"\0")
blocked = []
for meta, name in zip(changes[::2], changes[1::2]):
    path = name.decode("utf-8")
    if path == ci_recipe:
        print(f"INFO: {path} changed; continuing with the installed image.", file=sys.stderr)
        continue
    old_mode, new_mode, before, after, status = meta.decode("ascii").split()
    reason = reviewed.get(path, {}).get((before, after))
    if reason and status == "M" and old_mode == ":100644" and new_mode == "100644":
        print(f"Reviewed {path}: {reason}", file=sys.stderr)
    else:
        blocked.append(path)
if blocked:
    sys.exit("Native build inputs need review:\n" + "\n".join(blocked))

# Read only the three known files. Their exact include edges are checked in the
# container. Neither pip nor the GR package is invoked at this stage.
print(json.dumps({name: git("show", f"{target}:requirements/{name}").decode("utf-8")
                  for name in ("npu.txt", "cpu.txt", "common.txt")}))
PY
}
declarations="$(collect_requirements)" ||
  die "review/update the $CONTAINER_NAME environment before benchmarking. No publication."
log "Checking npu.txt -> cpu.txt -> common.txt in the container's /opt/venv"
check_deps="$(cat <<'PY'
import json
import re
import sys
from importlib.metadata import PackageNotFoundError, version

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

files = json.load(sys.stdin)
def requirements():
    for file, expected in (("npu.txt", ["cpu.txt"]), ("cpu.txt", ["common.txt"]), ("common.txt", [])):
        includes = []
        for lineno, line in enumerate(files[file].splitlines(), 1):
            line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("-r "):
                includes.append(line[3:].strip())
                continue
            yield f"requirements/{file}:{lineno}", line
        if includes != expected:
            sys.exit(f"requirements/{file}: unsupported requirement include chain {includes!r}")

errors = []
checked = 0
for where, line in requirements():
    try:
        req = Requirement(line)
    except InvalidRequirement:
        errors.append(f"{where}: unsupported requirement or pip option, review manually")
        continue
    if req.marker is not None and not req.marker.evaluate():
        continue
    if req.url or req.extras:
        errors.append(f"{where}: {req.name} uses a URL or extras, review manually")
        continue
    checked += 1
    try:
        found = version(req.name)
    except PackageNotFoundError:
        errors.append(f"{where}: {req}: not installed in /opt/venv")
        continue
    if not req.specifier.contains(found):
        errors.append(f"{where}: {req}: installed {found} in /opt/venv")
        continue
    if canonicalize_name(req.name) in {"pandas", "numpy", "opencv-python-headless", "vllm", "torch", "torch-npu"}:
        print(f"PASS {req}: installed {found}")
    if canonicalize_name(req.name) == "pydantic":
        try:
            from pydantic import TypeAdapter
            if TypeAdapter(int).validate_python(1) != 1:
                raise RuntimeError("unexpected validation result")
        except Exception as exc:
            errors.append(f"pydantic {found}: TypeAdapter test failed: {exc}")
            continue
        print(f"PASS {req}: installed {found}, TypeAdapter.validate_python OK")
if not checked and not errors:
    errors.append("no active NPU requirements found")
if errors:
    for error in errors:
        print(error, file=sys.stderr)
    sys.exit(1)
print(f"PASS NPU requirements: {checked} active declarations satisfied")
PY
)"
if ! docker exec -i -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$cid" \
      /opt/venv/bin/python -I -B -c "$check_deps" <<< "$declarations"; then
  die "NPU Python dependency check failed. No packages changed or data published."
fi
for file in vllm_gr/platforms/npu/{model_runner,beam_runner,acl_graph}.py vllm_gr/__init__.py; do
  git -C "$PROJECT_DIR" cat-file -e "$git_sha:$file" || die "check GR native API: $file"
done
if [[ "$mode" == check ]]; then
  log "PASS check: GR $git_sha, protected inputs unchanged or reviewed, NPU requirements satisfied. No card used or data published."
  exit 0
fi
mkdir -p "$RESULTS_DIR"
job="$(mktemp -d "$RESULTS_DIR/npu-v2-XXXXXXXX")"
run_date="$(date +%F)"
model_tag="$(basename -- "$MODEL_PATH")"
[[ "$model_tag" =~ ^[[:alnum:]_-][[:alnum:]_.-]*$ ]] || die "invalid model directory name"
archive="runs/vllm-gr-npu-v2/910B1/$run_date/$model_tag"
log "Results: $job"
log "Container $CONTAINER_NAME, GR $git_sha, NPU $NPU_DEVICE_ID, control=$CACHE_CONTROL"

stage="$(docker exec "$cid" mktemp -d /opt/gr-local/dashboard.XXXXXXXX)"
[[ "$stage" =~ ^/opt/gr-local/dashboard\.[[:alnum:]]{8}$ ]] || die "invalid temporary directory"
cleanup_stage() {
  docker exec "$cid" rm -rf -- "$stage" || log "WARN: temporary directory retained at $stage"
}
trap cleanup_stage EXIT
src="$stage/gr"
docker exec "$cid" mkdir -p "$src"
git -C "$PROJECT_DIR" -c core.autocrlf=false archive --format=tar "$git_sha" | \
  docker exec -i "$cid" tar -xf - -C "$src" || die "failed to stage GR $git_sha"
for file in vllm_gr/platforms/npu/{model_runner,beam_runner,acl_graph}.py vllm_gr/__init__.py; do
  expected="$(git -C "$PROJECT_DIR" show "$git_sha:$file" | sha256sum)"
  actual="$(docker exec "$cid" sha256sum "$src/$file")"
  [[ "${expected%% *}" == "${actual%% *}" ]] || die "source mismatch: $file"
done
# Preserve the installed runtime package version metadata for this same build.
# The benchmark commit itself is recorded separately in source.git_sha.
docker exec "$cid" /bin/bash -ec '
    if [[ -f /opt/vllm-gr/vllm_gr/_version.py && ! -e "$1/vllm_gr/_version.py" ]]; then
      cp /opt/vllm-gr/vllm_gr/_version.py "$1/vllm_gr/_version.py"
    fi
    printf "%s\n" "$2" > "$1/.dashboard-gr-revision"
  ' stage "$src" "$git_sha"
# Check import resolution in every benchmark process before the driver starts.
docker exec -i "$cid" /bin/bash -ec 'cat > "$1/launch.py"' stage "$stage" <<'PY'
import importlib.util, os, runpy, sys
from pathlib import Path
source = Path(os.environ["GR_BENCH_DIR"]).resolve()
spec = importlib.util.find_spec("vllm_gr")
if not spec or not spec.origin or Path(spec.origin).resolve() != source / "vllm_gr/__init__.py":
    raise RuntimeError(f"GR import mismatch: {spec!r}")
print("GR source:", os.environ["GR_EXPECTED_SHA"], spec.origin, flush=True)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
PY

# Load the same environment as the all2 OneRec test. Run the engine in this
# process so post-canonical event hooks observe the native worker.
native_exec() {
  docker exec -i -e "ASCEND_RT_VISIBLE_DEVICES=$NPU_DEVICE_ID" \
    -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e "GR_EXPECTED_SHA=$git_sha" \
    -e "GR_BENCH_DIR=$src" -e "GR_INSTALLED_SHA=$installed_sha" \
    "$cid" /bin/bash -eo pipefail -c '
      source /opt/gr-env.sh
      cd "$GR_BENCH_DIR"
      test "$(command -v python)" = /opt/venv/bin/python
      test "$VLLM_PLUGINS" = vllm_gr_ascend,vllm_gr
      test "$ASCEND_CUSTOM_OPP_PATH" = /opt/xllm-opp
      test "$(cat /opt/ascend-build/gr.manual.revision)" = "$GR_INSTALLED_SHA"
      test "$(cat .dashboard-gr-revision)" = "$GR_EXPECTED_SHA"
      export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
      exec "$@"
    ' native "$@"
}
native_exec python - "$MODEL_PATH" "$CATALOG" "$PROMPT" "$NPU_DEVICE_ID" <<'PY'
import os, sys
from pathlib import Path
from importlib.metadata import version
import torch, torch_npu, vllm_gr
from vllm.platforms import current_platform
from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
from vllm_gr.platforms.npu.platform import AscendPlatform
if Path(vllm_gr.__file__).resolve().parent != Path(os.environ["GR_BENCH_DIR"]).resolve() / "vllm_gr":
    raise RuntimeError(f"unexpected GR module {vllm_gr.__file__}")
if not isinstance(current_platform, AscendPlatform):
    raise RuntimeError(f"unexpected platform {type(current_platform)}")
if torch.npu.device_count() != 1 or os.environ["ASCEND_RT_VISIBLE_DEVICES"] != sys.argv[4]:
    raise RuntimeError("expected one visible NPU")
for name in sys.argv[1:4]:
    if not Path(name).exists():
        raise FileNotFoundError(name)
print("Native Ascend", torch.npu.get_device_name(0), vllm_gr.__file__,
      {p: version(p) for p in ("torch", "torch-npu", "vllm", "triton-ascend")})
PY
docker cp "$script_dir/run_offline_benchmark_npu.py" "$cid:$stage/driver.py"
change_file=""
if [[ -n "$git_subject" ]] && python3 "$script_dir/collect_npu_v2_changes.py" \
    --repo-dir "$PROJECT_DIR" --summary-root "$DASHBOARD_DIR/runs/vllm-gr-npu-v2/910B1" \
    --current-sha "$git_sha" --current-date "$run_date" --branch "$git_branch" \
    --repository-url "${VLLM_GR_REPO_URL:-https://github.com/vllm-project/vllm-gr}" \
    --output "$job/changes.json"; then
  change_file="$job/changes.json"
fi
extra=()
if [[ "$CACHE_CONTROL" == 1 ]]; then extra+=(--reset-before-repeat); fi
# Validate each attempt before giving it the filename scanned by the builder.
# Failed copies and failed validation cannot leak into the daily snapshot.
validate_scenario() {
  python3 - "$DASHBOARD_DIR/scripts" "$1" "$installed_sha" "$git_sha" "$git_subject" \
    "$git_branch" "$revision" "$change_file" "$CACHE_CONTROL" "$DIAGNOSTIC_PROMPTS" \
    "$NUM_PROMPTS" "$NPU_DEVICE_ID" <<'PY'
import json, math, sys
from pathlib import Path

_, scripts, name, installed, sha, subject, branch, revision, change_file, control, diag, num, card = sys.argv
sys.path.insert(0, scripts)
from build_npu_dashboard import collect_raw_v2_points

path = Path(name)
slug = path.parent.name
raw = json.loads(path.read_text(encoding="utf-8"))
r, = collect_raw_v2_points([path], None)
if r["scenario_key"] != slug or r["failed"] != 0:
    sys.exit(f"Invalid scenario or failed requests: {slug}")
cfg, graph = r["config"], r["graph"]
batches = int(num) // raw["batch_size"]
count = min(int(diag), batches)
expected = "control_zero" if control == "1" else "verified"
if control != "1" and raw["input_length"] <= (cfg.get("block_size") or 0):
    expected = "no_reusable_block"
cache = r.get("prefix_cache", {})
probe = r.get("diagnostic_prefix_cache", {})
fields = ["prefill_ms", "decode_ms"] if raw["generated_steps"] > 1 else ["prefill_ms"]
stage = r["diagnostic_batches"] == count and all(
    len(raw["diagnostic"][side].get(field, [])) == count
    and all(math.isfinite(x) and x > 0 for x in raw["diagnostic"][side].get(field, []))
    for field in fields for side in ("miss", "hit"))
track = cfg["execution"] == "graph" and raw["generated_steps"] > 1
graph_ok = (graph.get("verified") is True and graph.get("scope") == "canonical"
            if track else graph.get("scope") == "disabled")
def evidence(report, pairs):
    return (report.get("status") == expected and report.get("observed_pairs") == pairs
            and report.get("pairs") == pairs and report.get("first_cached_tokens") == 0
            and (report.get("verified") is True and report.get("repeat_cached_tokens", 0) > 0
                 if expected == "verified" else report.get("repeat_cached_tokens") == 0))
ok = (cfg["device_id"] == card
      and cfg["runtime"] == "native-ascend" and r["completed"] == int(num)
      and len(r["miss_samples"]) == len(r["hit_samples"]) == batches
      and stage and graph_ok and evidence(cache, batches) and (not count or evidence(probe, count)))
print("PASS" if ok else "FAIL", slug, "Stage", count if stage else r.get("diagnostic_unavailable"),
      "Decode", graph.get("workers", graph), "Cache", cache.get("status"), probe.get("status"),
      "KV block", cfg.get("block_size"))
if not ok:
    print("Cache evidence:", cache, probe)
    sys.exit(f"Unverified scenario: {slug}")
change = json.loads(Path(change_file).read_text(encoding="utf-8")) if change_file else None
raw["source"] = dict(repository="vllm-gr", branch=branch, git_sha=sha, git_subject=subject,
                     revision_source=f"{revision} (git archive)", installed_gr_sha=installed,
                     change_since_previous=change)
path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
path.replace(path.with_name("vllm-gr-npu-v2.json"))
PY
}

memory_waits=0
run_scenario() {
  local spec=$1 round=$2 batch beam input slug target logfile output pending rc
  IFS=: read -r batch beam input <<< "$spec"
  slug="b$batch-bw$beam-in$input"
  target="$job/$archive/$slug"
  mkdir -p "$target" || die "cannot create $target"
  logfile="$target/benchmark.log"
  if (( round > 1 )); then logfile="$target/benchmark.retry.log"; fi
  output="$stage/$slug.$round.json"
  pending="$target/attempt-$round.partial"
  log "=== $slug (attempt $round)"
  while true; do
    # The driver exits before timing or starting GRLLM if free HBM is too low.
    # Release its NPU context while waiting. Keep one wait budget for this job.
    if native_exec timeout -k 30s "$PER_SCENARIO_TIMEOUT" python "$stage/launch.py" "$stage/driver.py" \
        --output "$output" --model "$MODEL_PATH" --catalog "$CATALOG" \
        --prompt "$PROMPT" --beam-width "$beam" --input-length "$input" --batch-size "$batch" \
        --max-model-len "$MAX_MODEL_LEN" --generated-steps "$GENERATED_STEPS" \
        --execution "$EXECUTION" --num-prompts "$NUM_PROMPTS" --warmup-requests "$WARMUP_REQUESTS" \
        --diagnostic-prompts "$DIAGNOSTIC_PROMPTS" --check-startup-memory "${extra[@]}" \
        </dev/null >>"$logfile" 2>&1; then
      docker cp "$cid:$output" "$pending" && validate_scenario "$pending" && return 0
      break
    else
      rc=$?
    fi
    if (( rc != 75 )); then break; fi
    grep -F '[npu-memory]' "$logfile" | tail -n 1 || true
    (( memory_waits < NPU_MEMORY_RETRIES )) ||
      die "NPU $NPU_DEVICE_ID memory wait limit reached at $slug, no publish"
    memory_waits=$((memory_waits + 1))
    log "NPU $NPU_DEVICE_ID low memory: retry $slug in 60s ($memory_waits/$NPU_MEMORY_RETRIES)"
    sleep 60 || die "memory wait interrupted"
  done
  log "FAILED $slug (attempt $round), see $logfile"
  tail -n 18 "$logfile" >&2 || true
  return 1
}

archived=()
pending_specs=("${specs[@]}")
for round in 1 2; do
  failed=()
  for spec in "${pending_specs[@]}"; do
    if run_scenario "$spec" "$round"; then
      IFS=: read -r batch beam input <<< "$spec"
      archived+=("$job/$archive/b$batch-bw$beam-in$input/vllm-gr-npu-v2.json")
    else
      failed+=("$spec")
    fi
  done
  if (( ${#failed[@]} == 0 || round == 2 )) || [[ "$mode" == smoke ]]; then break; fi
  log "Retrying ${#failed[@]} failed scenarios: ${failed[*]}"
  pending_specs=("${failed[@]}")
done
log "matrix done: ${#archived[@]} ok, ${#failed[@]} failed"
(( ${#archived[@]} > 0 )) || die "no scenarios completed"
python3 "$DASHBOARD_DIR/scripts/build_npu_v2_dashboard.py" \
  --source "$job/runs" --output "$job/docs"
(( ${#failed[@]} == 0 && ${#archived[@]} == ${#specs[@]} )) || die "incomplete matrix, no publish"
python3 - "$job/docs/npu-vllm-gr-v2-data.json" "$run_date" "$git_sha" "${archived[@]}" <<'PY'
import json, sys
from pathlib import Path
_, snapshot, day, sha, *paths = sys.argv
runs = json.loads(Path(snapshot).read_text(encoding="utf-8"))["runs"]
expected = {Path(p).parent.name for p in paths}
if (len(expected) != len(paths) or len(runs) != len(expected)
        or {r["scenario_key"] for r in runs} != expected
        or any(r["date"] != day or r["source_meta"]["git_sha"] != sha for r in runs)):
    sys.exit("Snapshot does not match the verified matrix, no publish")
PY
if [[ "$PUSH_DASHBOARD" == 1 ]]; then
  cd "$DASHBOARD_DIR"
  [[ "$(git branch --show-current)" == main && "$(git rev-parse HEAD)" == "$dashboard_sha" &&
     -z "$(git status --porcelain --untracked-files=no)" ]] ||
    die "dashboard checkout changed during the run. Results retained at $job"
  mkdir -p "$archive"
  published=()
  for file in "${archived[@]}"; do
    slug="$(basename "$(dirname "$file")")"
    mkdir -p "$archive/$slug"
    cp "$file" "$archive/$slug/vllm-gr-npu-v2.json"
    published+=("$archive/$slug/vllm-gr-npu-v2.json")
  done
  python3 scripts/build_npu_v2_dashboard.py --source runs/vllm-gr-npu-v2/910B1 --output docs
  git add -- docs/npu-vllm-gr-v2-data.json docs/npu-vllm-gr-v2.md "${published[@]}"
  if ! git diff --cached --quiet; then
    git commit -m "Add native Ascend NPU V2 benchmark $run_date (GR ${git_sha:0:8})" -- \
      docs/npu-vllm-gr-v2-data.json docs/npu-vllm-gr-v2.md "${published[@]}"
    git pull --rebase origin main
    git push origin main
  fi
else
  log "Local only: $job/docs/npu-vllm-gr-v2-data.json"
fi
log "PASS ${#archived[@]}/${#specs[@]}"

#!/usr/bin/env bash
# Run on the host. The all2 container owns the GR installation and its revision.
# Local samples, logs and snapshots stay together in a new directory per run.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DASHBOARD_DIR="${DASHBOARD_DIR:-$(cd "$script_dir/../.." && pwd -P)}"
PROJECT_DIR="${PROJECT_DIR:-/home/wangwei/vllm-gr/vllm-gr}"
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
# batch:beam:input. Keep the historical thirty scenarios.
default_specs="1:128:128 1:128:512 1:128:1024 1:128:5120 1:128:10240 1:256:128 1:256:512 1:256:1024 1:256:5120 1:256:10240 2:128:128 2:128:512 2:128:1024 2:128:5120 2:128:10240 2:256:128 2:256:512 2:256:1024 2:256:5120 2:256:10240 4:128:128 4:128:512 4:128:1024 4:128:5120 4:128:10240 4:256:128 4:256:512 4:256:1024 4:256:5120 4:256:10240"
SCENARIO_SPECS="${SCENARIO_SPECS:-$default_specs}"

# Keep the existing daily cron command working after deployment. An unpacked
# validation bundle, a different clone or a subset defaults to local output.
if [[ -z "${PUSH_DASHBOARD:-}" ]]; then
  PUSH_DASHBOARD=0
  # pwd -P can resolve /home to /dataset/home. Compare directory identities
  # for both the checkout and the script, even if only one path is resolved.
  production_dir=/home/wangwei/vllm-gr/vllm-gr-performance-dashboard
  if [[ "$DASHBOARD_DIR" -ef "$production_dir" &&
        "$script_dir" -ef "$production_dir/tools/daily_benchmark" &&
        "$CACHE_CONTROL" == 0 && "$SCENARIO_SPECS" == "$default_specs" ]]; then
    PUSH_DASHBOARD=1
  fi
fi

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

[[ "$NPU_DEVICE_ID" =~ ^[0-7]$ ]] || die "select one allocated NPU_DEVICE_ID (0..7)"
[[ "$PUSH_DASHBOARD" =~ ^[01]$ && "$CACHE_CONTROL" =~ ^[01]$ ]] || die "invalid switch"
[[ "$EXECUTION" == graph || "$EXECUTION" == eager ]] || die "invalid EXECUTION"
[[ "$NUM_PROMPTS" =~ ^[1-9][0-9]*$ && "$GENERATED_STEPS" =~ ^[123]$ &&
   "$WARMUP_REQUESTS" =~ ^(0|[1-9][0-9]*)$ && "$DIAGNOSTIC_PROMPTS" =~ ^(0|[1-9][0-9]*)$ ]] ||
  die "invalid request count or generated steps"
read -r -a specs <<< "$SCENARIO_SPECS"
[[ ${#specs[@]} -gt 0 && "$SCENARIO_SPECS" != *$'\n'* ]] || die "invalid scenario list"
declare -A seen=()
for spec in "${specs[@]}"; do
  [[ "$spec" =~ ^([124]):(128|256):([1-9][0-9]*)$ ]] || die "bad batch:beam:input: $spec"
  (( NUM_PROMPTS % BASH_REMATCH[1] == 0 )) || die "NUM_PROMPTS must divide into full batches"
  [[ -z "${seen[$spec]:-}" ]] || die "duplicate scenario $spec"
  seen[$spec]=1
done
if [[ "$PUSH_DASHBOARD" == 1 ]]; then
  [[ "$CACHE_CONTROL" == 0 && "$SCENARIO_SPECS" == "$default_specs" &&
     "$EXECUTION" == graph && "$GENERATED_STEPS" == 3 && "$NUM_PROMPTS" == 100 &&
     "$WARMUP_REQUESTS" == 4 && "$DIAGNOSTIC_PROMPTS" == 100 ]] ||
    die "only a full daily run can be published"
  [[ "$(git -C "$DASHBOARD_DIR" branch --show-current)" == main &&
     -z "$(git -C "$DASHBOARD_DIR" status --porcelain --untracked-files=no)" ]] ||
    die "publish requires a clean main"
  if [[ "${SKIP_PULL:-0}" != 1 ]]; then
    git -C "$DASHBOARD_DIR" pull --ff-only
  fi
fi

# Pin the container ID for the whole job. Never switch branches or stage files
# in the host GR clone. It is used only for commit metadata and PR deltas.
cid="$(docker inspect --format '{{.Id}}' "$CONTAINER_NAME")"
git_sha="$(docker exec "$cid" cat /opt/ascend-build/gr.manual.revision)"
[[ "$git_sha" =~ ^[0-9a-f]{40}$ ]] || die "invalid all2 installation revision"
git_branch=native-ascend
git_subject=""
if git -C "$PROJECT_DIR" cat-file -e "$git_sha^{commit}" 2>/dev/null; then
  git_subject="$(git -C "$PROJECT_DIR" log -1 --format=%s "$git_sha")"
  host_head="$(git -C "$PROJECT_DIR" rev-parse HEAD)"
  if [[ "$host_head" != "$git_sha" ]]; then
    log "Host GR $host_head differs from installed GR $git_sha. Measuring the installed revision."
  fi
  for file in vllm_gr/platforms/npu/{model_runner,beam_runner,acl_graph}.py; do
    expected="$(git -C "$PROJECT_DIR" show "$git_sha:$file" | sha256sum)"
    actual="$(docker exec "$cid" sha256sum "/opt/vllm-gr/$file")"
    [[ "${expected%% *}" == "${actual%% *}" ]] || die "installed $file differs from $git_sha"
  done
elif [[ "$PUSH_DASHBOARD" == 1 ]]; then
  die "installed GR revision absent in PROJECT_DIR"
else
  log "GR revision from installation marker only. Host commit unavailable."
fi
mkdir -p "$RESULTS_DIR"
job="$(mktemp -d "$RESULTS_DIR/npu-v2-XXXXXXXX")"
run_date="$(date +%F)"
model_tag="$(basename -- "$MODEL_PATH")"
[[ "$model_tag" =~ ^[[:alnum:]_-][[:alnum:]_.-]*$ ]] || die "invalid model directory name"
archive="runs/vllm-gr-npu-v2/910B1/$run_date/$model_tag"
log "Results: $job"
log "Container $CONTAINER_NAME, GR $git_sha, NPU $NPU_DEVICE_ID, control=$CACHE_CONTROL"

# Load the same environment as the all2 OneRec test. Run the engine in this
# process so post-canonical event hooks observe the native worker.
native_exec() {
  docker exec -i -e "ASCEND_RT_VISIBLE_DEVICES=$NPU_DEVICE_ID" \
    -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e "GR_EXPECTED_SHA=$git_sha" \
    "$cid" /bin/bash -eo pipefail -c '
      source /opt/gr-env.sh
      cd /opt/vllm-gr
      test "$(command -v python)" = /opt/venv/bin/python
      test "$VLLM_PLUGINS" = vllm_gr_ascend,vllm_gr
      test "$ASCEND_CUSTOM_OPP_PATH" = /opt/xllm-opp
      test "$(cat /opt/ascend-build/gr.manual.revision)" = "$GR_EXPECTED_SHA"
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
if Path(vllm_gr.__file__).resolve().parent != Path("/opt/vllm-gr/vllm_gr"):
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
stage="$(docker exec "$cid" mktemp -d /opt/gr-local/dashboard.XXXXXXXX)"
[[ "$stage" =~ ^/opt/gr-local/dashboard\.[[:alnum:]]{8}$ ]] || die "invalid temporary directory"
cleanup_stage() {
  docker exec "$cid" rm -rf -- "$stage" || log "WARN: temporary directory retained at $stage"
}
trap cleanup_stage EXIT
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
failed=()
archived=()
for spec in "${specs[@]}"; do
  IFS=: read -r batch beam input <<< "$spec"
  slug="b$batch-bw$beam-in$input"
  target="$job/$archive/$slug"
  mkdir -p "$target"
  log "=== $slug"
  # Timeout runs inside Docker so the Python process receives the signal.
  if native_exec timeout -k 30s "$PER_SCENARIO_TIMEOUT" python "$stage/driver.py" \
      --output "$stage/$slug.json" --model "$MODEL_PATH" --catalog "$CATALOG" \
      --prompt "$PROMPT" --beam-width "$beam" --input-length "$input" --batch-size "$batch" \
      --max-model-len "$MAX_MODEL_LEN" --generated-steps "$GENERATED_STEPS" \
      --execution "$EXECUTION" --num-prompts "$NUM_PROMPTS" --warmup-requests "$WARMUP_REQUESTS" \
      --diagnostic-prompts "$DIAGNOSTIC_PROMPTS" "${extra[@]}" \
      </dev/null >"$target/benchmark.log" 2>&1 &&
      docker cp "$cid:$stage/$slug.json" "$target/vllm-gr-npu-v2.json"; then
    archived+=("$target/vllm-gr-npu-v2.json")
  else
    log "FAILED $slug, see $target/benchmark.log"
    tail -n 18 "$target/benchmark.log" >&2
    failed+=("$spec")
  fi
done
log "matrix done: ${#archived[@]} ok, ${#failed[@]} failed"
(( ${#archived[@]} > 0 )) || die "no scenarios completed"
python3 - "$git_sha" "$git_subject" "$git_branch" "$change_file" "${archived[@]}" <<'PY'
import json, sys
from pathlib import Path
_, sha, subject, branch, change_file, *paths = sys.argv
change = json.loads(Path(change_file).read_text(encoding="utf-8")) if change_file else None
for name in paths:
    path = Path(name)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["source"] = dict(repository="vllm-gr", branch=branch, git_sha=sha, git_subject=subject,
                          revision_source="/opt/ascend-build/gr.manual.revision",
                          change_since_previous=change)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

# Keep incomplete measurements available for local inspection. Only publish
# after validating every fresh scenario in the generated snapshot.
python3 "$DASHBOARD_DIR/scripts/build_npu_v2_dashboard.py" \
  --source "$job/runs" --output "$job/docs"
python3 - "$job/docs/npu-vllm-gr-v2-data.json" "$git_sha" "$CACHE_CONTROL" \
  "$DIAGNOSTIC_PROMPTS" "$NUM_PROMPTS" "$NPU_DEVICE_ID" "${archived[@]}" <<'PY'
import json, math, sys
from pathlib import Path
_, snapshot, sha, control, diag, num, card, *paths = sys.argv
runs = json.loads(Path(snapshot).read_text(encoding="utf-8"))["runs"]
by_key = {r["scenario_key"]: r for r in runs}
bad = []
for name in paths:
    slug = Path(name).parent.name
    raw = json.loads(Path(name).read_text(encoding="utf-8"))
    r = by_key[slug]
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
    ok = (r["source_meta"]["git_sha"] == sha and cfg["device_id"] == card
          and cfg["runtime"] == "native-ascend" and r["completed"] == int(num)
          and len(r["miss_samples"]) == len(r["hit_samples"]) == batches
          and stage and graph_ok and evidence(cache, batches) and (not count or evidence(probe, count)))
    print("PASS" if ok else "FAIL", slug, "Stage", count if stage else r.get("diagnostic_unavailable"),
          "Decode", graph.get("workers", graph), "Cache", cache.get("status"), probe.get("status"),
          "KV block", cfg.get("block_size"))
    if not ok:
        print("Cache evidence:", cache, probe)
        bad.append(slug)
if bad:
    sys.exit("Unverified scenarios: " + ", ".join(bad))
PY
(( ${#failed[@]} == 0 )) || die "incomplete matrix, no publish"
if [[ "$PUSH_DASHBOARD" == 1 ]]; then
  cd "$DASHBOARD_DIR"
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
    git commit -m "Add native Ascend NPU V2 benchmark $run_date"
    git pull --rebase origin main
    git push origin main
  fi
else
  log "Local only: $job/docs/npu-vllm-gr-v2-data.json"
fi
log "PASS ${#archived[@]}/${#specs[@]}"

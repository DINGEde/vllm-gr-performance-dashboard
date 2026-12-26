#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
config_file="${BENCHMARK_CONFIG:-$script_dir/benchmark.env}"
if [[ -f "$config_file" ]]; then
  # shellcheck disable=SC1090
  source "$config_file"
fi

default_project_dir="$(cd -- "$script_dir/../.." && pwd -P)"
project_dir="${PROJECT_DIR:-$default_project_dir}"
if [[ -z "${PROJECT_DIR:-}" && ! -d "$project_dir/vllm_gr" ]]; then
  echo "Set PROJECT_DIR to the vLLM-GR checkout mounted in the benchmark container" >&2
  exit 2
fi
source_repository="${SOURCE_REPOSITORY:-https://github.com/vllm-project/vllm-gr}"
source_branch="${SOURCE_BRANCH:-main}"
if [[ -n "${SOURCE_SHA:-}" && ! "$SOURCE_SHA" =~ ^[0-9a-fA-F]{40}$ ]]; then
  echo "SOURCE_SHA must be a full 40-character commit SHA" >&2
  exit 2
fi
container="${CONTAINER_NAME:-vllm-gr-benchmark}"
host_name="${HOST_NAME:-$(hostname -s)}"
# NumPy 2.2.6 dispatch targets available on the L20 host's Xeon Gold 6133.
numpy_disabled_cpu_features="${NPY_DISABLE_CPU_FEATURES-AVX512F,AVX512CD,AVX512_SKX}"
gpu_index="${GPU_INDEX:-0}"
dashboard_dir="${DASHBOARD_DIR:-}"
container_project_dir="${CONTAINER_PROJECT_DIR:-/opt/vllm-gr}"
container_script_dir="${CONTAINER_SCRIPT_DIR:-$container_project_dir/tools/daily_benchmark}"
container_data_dir="${CONTAINER_DATA_DIR:-$container_project_dir/data}"
model_id="${MODEL_ID:-OpenOneRec/OneRec-1.7B}"
hf_endpoint="${HF_ENDPOINT:-https://hf-mirror.com}"
worktree_root="${WORKTREE_ROOT:-$(dirname -- "$project_dir")/vllm-gr-worktrees}"
num_prompts="${NUM_PROMPTS:-100}"
warmup_requests="${WARMUP_REQUESTS:-4}"
max_concurrency="${MAX_CONCURRENCY:-1}"
gpu_idle_limit_mib="${GPU_IDLE_LIMIT_MIB:-1024}"
push_dashboard="${PUSH_DASHBOARD:-0}"
dry_run="${DRY_RUN:-0}"
run_tag="${RUN_TAG:-}"
lightweight_timing="${LIGHTWEIGHT_TIMING:-0}"
diagnostic_prompts="${DIAGNOSTIC_PROMPTS:-20}"
IFS=, read -r -a model_runners <<<"${MODEL_RUNNERS:-v2}"
if [[ ! "${MODEL_RUNNERS:-v2}" =~ ^(v1|v2)(,(v1|v2))?$ ]] || [[ "${MODEL_RUNNERS:-v2}" == v1,v1 || "${MODEL_RUNNERS:-v2}" == v2,v2 ]]; then
  echo "MODEL_RUNNERS must be v1, v2, v1,v2 or v2,v1" >&2
  exit 2
fi
worker_diagnostic_prompts="${WORKER_DIAGNOSTIC_PROMPTS:-20}"
prefill_graph_kv_bound="${VLLM_GR_PREFILL_GRAPH_KV_BOUND:-4096}"
# The Prefill CUDA graph grid vllm-gr captures at startup. A scenario whose
# scheduled Prefill (batch x input tokens) does not fit the grid silently falls
# back to eager Prefill, so the runner widens the grid per scenario when needed.
prefill_graph_max_bucket="${VLLM_GR_PREFILL_GRAPH_MAX_BUCKET:-8192}"
prefill_graph_bucket_step="${VLLM_GR_PREFILL_GRAPH_BUCKET_STEP:-128}"
if [[ ! "$worker_diagnostic_prompts" =~ ^[1-9][0-9]*$ ]]; then
  echo "WORKER_DIAGNOSTIC_PROMPTS must be positive" >&2
  exit 2
fi
auto_restart_container="${AUTO_RESTART_CONTAINER:-1}"
if [[ "$lightweight_timing" != 0 && "$lightweight_timing" != 1 ]]; then
  echo "LIGHTWEIGHT_TIMING must be 0 or 1" >&2
  exit 2
fi
if [[ ! "$diagnostic_prompts" =~ ^[0-9]+$ ]]; then
  echo "DIAGNOSTIC_PROMPTS must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "$prefill_graph_kv_bound" =~ ^[1-9][0-9]*$ ]]; then
  echo "VLLM_GR_PREFILL_GRAPH_KV_BOUND must be a positive integer" >&2
  exit 2
fi
for pair in "VLLM_GR_PREFILL_GRAPH_MAX_BUCKET:$prefill_graph_max_bucket" "VLLM_GR_PREFILL_GRAPH_BUCKET_STEP:$prefill_graph_bucket_step"; do
  if [[ ! "${pair#*:}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${pair%%:*} must be a positive integer" >&2
    exit 2
  fi
done
if (( prefill_graph_max_bucket % prefill_graph_bucket_step )); then
  echo "VLLM_GR_PREFILL_GRAPH_MAX_BUCKET must be divisible by VLLM_GR_PREFILL_GRAPH_BUCKET_STEP" >&2
  exit 2
fi
if [[ "$auto_restart_container" != 0 && "$auto_restart_container" != 1 ]]; then
  echo "AUTO_RESTART_CONTAINER must be 0 or 1" >&2
  exit 2
fi

beam_widths=(64 128 256)
input_lengths=(512 2048 4096)
if [[ -n "$run_tag" && ! "$run_tag" =~ ^[a-z0-9][a-z0-9-]{0,31}$ ]]; then
  echo "RUN_TAG must match ^[a-z0-9][a-z0-9-]{0,31}$" >&2
  exit 2
fi
run_suffix="${run_tag:+-$run_tag}"
run_date="$(TZ=Asia/Shanghai date +%F)"
lock_file="$project_dir/results/daily/.daily-benchmark.lock"
offline_started=0

mkdir -p "$(dirname "$lock_file")"
exec 9>"$lock_file"
if ! flock -n 9; then
  echo "another daily benchmark owns $lock_file; skipping"
  exit 75
fi

cleanup() {
  if [[ "$offline_started" == 1 ]]; then
    docker exec "$container" pkill -TERM -f "run_offline_benchmark.py" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

container_gpu_healthy() {
  timeout 10 docker exec "$container" \
    nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader >/dev/null 2>&1 &&
    timeout 20 docker exec "$container" python3 -c \
      'import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() >= 1 else 1)' \
      >/dev/null 2>&1
}

if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
  echo "container $container is not running" >&2
  exit 2
fi

device_requests="$(docker inspect -f '{{json .HostConfig.DeviceRequests}}' "$container")"
if [[ "$device_requests" != *"\"$gpu_index\""* ]]; then
  echo "container $container is not bound to GPU $gpu_index: $device_requests" >&2
  exit 2
fi

if docker exec "$container" pgrep -f "vllm-gr serve" >/dev/null; then
  echo "an existing vllm-gr service is running; skipping" >&2
  exit 75
fi
if docker exec "$container" pgrep -f "run_offline_benchmark.py" >/dev/null; then
  echo "an existing offline benchmark is running outside this runner; skipping" >&2
  exit 75
fi

if ! container_gpu_healthy; then
  if [[ "$auto_restart_container" != 1 ]]; then
    echo "container $container cannot access CUDA/NVML and AUTO_RESTART_CONTAINER=0" >&2
    exit 2
  fi
  echo "container $container failed the CUDA/NVML health check; restarting it once"
  docker restart --time 20 "$container" >/dev/null
  container_recovered=0
  for _ in $(seq 1 15); do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]] && container_gpu_healthy; then
      container_recovered=1
      break
    fi
    sleep 2
  done
  if [[ "$container_recovered" != 1 ]]; then
    echo "container $container still cannot access CUDA/NVML after restart" >&2
    exit 2
  fi
  echo "container $container CUDA/NVML health check recovered"
fi

gpu_used="$(nvidia-smi --id="$gpu_index" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
if (( gpu_used > gpu_idle_limit_mib )); then
  echo "GPU $gpu_index uses ${gpu_used} MiB (> ${gpu_idle_limit_mib}); skipping"
  exit 75
fi

# The checkout may be used for experiments. Benchmark only the fetched remote
# ref and archive that exact commit, without switching branches or reading
# tracked working-tree files as runtime source.
remote_ref="refs/vllm-gr-benchmark/$source_branch"
git -C "$project_dir" fetch -- "$source_repository" "+refs/heads/$source_branch:$remote_ref"
git_branch="$source_branch"
git_sha="$(git -C "$project_dir" rev-parse --verify "${SOURCE_SHA:-$remote_ref}^{commit}")"
if [[ "$source_repository" == https://github.com/vllm-project/vllm-gr && "$source_branch" == main && -z "${SOURCE_SHA:-}" ]]; then
  printf 'Official vLLM-GR main fetched at %s: %s\n' "$(date -u +%FT%TZ)" "$git_sha"
fi
git_short="${git_sha:0:8}"
git_subject="$(git -C "$project_dir" log -1 --format=%s "$git_sha")"
if [[ "$max_concurrency" != 1 ]]; then
  echo "offline daily benchmark requires MAX_CONCURRENCY=1" >&2
  exit 2
fi
matrix_id="daily-offline-matrix-${run_date}-${git_short}-c1${run_suffix}"
matrix_dir="$project_dir/results/daily/$matrix_id"
if [[ -d "$matrix_dir/source" || -f "$matrix_dir/dataset-verification.json" ]]; then
  # Preserve previous attempts, including raw data and failures, on same-day reruns.
  run_suffix="${run_suffix}-$(date +%H%M%S)-$$"
  matrix_id="daily-offline-matrix-${run_date}-${git_short}-c1${run_suffix}"
  matrix_dir="$project_dir/results/daily/$matrix_id"
fi
container_matrix_dir="$container_project_dir/results/daily/$matrix_id"
mkdir -p "$matrix_dir"
source_change_file="$matrix_dir/source-change.json"
summary_root="${dashboard_dir:-$project_dir/results/daily}/runs/vllm-gr"
if [[ -z "$dashboard_dir" ]]; then
  summary_root="$project_dir/results/daily"
fi
python3 "$script_dir/collect_daily_changes.py" \
  --repo-dir "$project_dir" \
  --summary-root "$summary_root" \
  --current-sha "$git_sha" \
  --current-date "$run_date" \
  --branch "$git_branch" \
  --repository-url "${source_repository%.git}" \
  --output "$source_change_file"

scenario_specs=()
if [[ -n "${SCENARIO_SPECS:-}" ]]; then
  IFS=, read -r -a scenario_specs <<<"$SCENARIO_SPECS"
else
  for beam_width in "${beam_widths[@]}"; do scenario_specs+=("$beam_width:1024"); done
  for input_length in "${input_lengths[@]}"; do scenario_specs+=("128:$input_length"); done
  # Batched rows, at the narrowest width that still shows the effect: beam-128
  # at input-1024 as a two- and a four-request logical batch. These are exactly
  # the widths the engine captures prefill CUDA graphs for, so both rows stay on
  # the graphed path; capture covers no other width, and an uncaptured one falls
  # back to eager prefill without a warning -- measuring a different engine
  # configuration than its neighbours.
  scenario_specs+=("128:1024:2")
  scenario_specs+=("128:1024:4")
  # A customer's typical production shape. It is a distinct row rather than a
  # replacement for the sweep above: beam capacity 1024 with a decoupled
  # per-stage schedule (retained widths 256 -> 512 -> 1024, per-parent candidate
  # widths 256 -> 128 -> 64) and only the top 1000 results returned. The
  # `:customer` suffix is what carries that schedule, since the plain
  # beam:input:batch grammar cannot express it.
  scenario_specs+=("1024:4096:4:customer")
fi

for spec in "${scenario_specs[@]}"; do
  if [[ ! "$spec" =~ ^(64|128|256|1024):[1-9][0-9]*(:[0-9]+)?(:customer)?$ ]]; then
    echo "invalid scenario $spec; expected beam:input or beam:input:batch, optionally followed by :customer, separated by commas" >&2
    exit 2
  fi
  IFS=: read -r beam_width _ batch_size profile <<<"$spec"
  batch_size="${batch_size:-1}"
  case "$beam_width" in
    64|128|256) ;;
    1024)
      if [[ "${profile:-}" != "customer" ]]; then
        # A beam wider than the 256 candidate ceiling is servable only when the
        # per-row candidate width is stated independently, which is exactly what
        # the customer profile does.
        echo "beam width 1024 requires the customer profile; use 1024:<input>:<batch>:customer" >&2
        exit 2
      fi
      ;;
    *)
      echo "unsupported beam width $beam_width; allowed values: 64, 128, 256 (1024 with the customer profile)" >&2
      exit 2
      ;;
  esac
  case "$batch_size" in
    1|2|4) ;;
    *)
      echo "unsupported batch size $batch_size in $spec; the engine captures prefill CUDA graphs for 1, 2 and 4 requests only" >&2
      exit 2
      ;;
  esac
  if (( batch_size > 1 )) && (( num_prompts % batch_size )); then
    echo "NUM_PROMPTS ($num_prompts) must be a multiple of the batch size in $spec" >&2
    exit 2
  fi
done

image="$(docker inspect -f '{{.Config.Image}}' "$container")"
python3 "$script_dir/prepare_native_source.py" --repo "$project_dir" --sha "$git_sha" --output "$matrix_dir/source"
runtime_project_dir="$container_matrix_dir/source"
# Use the exact runtime contract from the pinned snapshot, including for dry runs.
echo "Checking vLLM runtime: container=$container image=$image sha=$git_sha"
if ! docker exec -w "$runtime_project_dir" -e PYTHONPATH="$runtime_project_dir" \
    -e PYTHONDONTWRITEBYTECODE=1 "$container" python3 -c '
from pathlib import Path
from vllm_gr.platforms import compat
if not Path(compat.__file__).resolve().is_relative_to(Path.cwd()):
    raise RuntimeError(f"Expected snapshot compatibility check, got {compat.__file__}")
print(compat.check_vllm_runtime())
' >"$matrix_dir/runtime-check.log" 2>&1; then
  cat "$matrix_dir/runtime-check.log" >&2
  echo "Runtime preflight failed for $container at $git_sha. Check the image before retrying. No scenarios started." >&2
  exit 2
fi
cat "$matrix_dir/runtime-check.log"

docker exec "$container" python3 "$container_script_dir/download_onerec_dataset.py" \
  --data-dir "$container_data_dir" --tasks video --verify-only >"$matrix_dir/dataset-verification.json"

if [[ "$dry_run" == 1 ]]; then
  echo "preflight OK: $matrix_id branch=$git_branch sha=$git_sha scenarios=${#scenario_specs[@]} runners=${model_runners[*]}"
  exit 0
fi

image_digest="$(docker image inspect -f '{{index .RepoDigests 0}}' "$image" 2>/dev/null || true)"
summary_paths=()
failed_count=0
matrix_exit=0
status_file="$matrix_dir/scenario-status.tsv"
printf 'time\tscenario\tstage\texit_code\n' >"$status_file"
record_status() {
  printf '%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$scenario_id" "$1" "$2" >>"$status_file"
}
source_unchanged() {
  # A retry may pin the original immutable commit even after main advances.
  if [[ -n "${SOURCE_SHA:-}" ]]; then return 0; fi
  [[ "$(git -C "$project_dir" rev-parse "$remote_ref")" == "$git_sha" ]]
}
run_offline_sample() {
  docker exec -w "$container_project_dir" "${timing_env[@]}" \
    -e NPY_DISABLE_CPU_FEATURES="$numpy_disabled_cpu_features" \
    -e VLLM_USE_V2_MODEL_RUNNER="$use_v2" \
    -e HF_ENDPOINT="$hf_endpoint" -e HF_HUB_DISABLE_XET=1 \
    -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    "$container" python3 "$container_script_dir/run_offline_benchmark.py" \
    --output "$container_scenario_dir/$1" \
    --data-dir "$container_data_dir" \
    --model "$model_id" \
    --num-prompts "$num_prompts" \
    --warmup-requests "$warmup_requests" \
    --diagnostic-prompts "$2" "${workload_args[@]}" "${@:3}"
}
generate_formal_summary() {
  docker exec -w "$runtime_project_dir" -e PYTHONPATH="$runtime_project_dir" \
    -e VLLM_GR_LIGHTWEIGHT_TIMING=0 \
    -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    "$container" "${summary_args[@]}" "$@"
}
scenario_index=0
scenario_count=$(( ${#scenario_specs[@]} * ${#model_runners[@]} ))
for spec in "${scenario_specs[@]}"; do
 for model_runner in "${model_runners[@]}"; do
  use_v2=0
  if [[ "$model_runner" == v2 ]]; then
    use_v2=1
  fi
  scenario_index=$((scenario_index + 1))
  IFS=: read -r beam_width input_length batch_size profile <<<"$spec"
  batch_size="${batch_size:-1}"
  profile="${profile:-}"
  run_args=()
  if [[ "$profile" == "customer" ]]; then
    # Customer profile: three generated tokens per request, retained widths
    # 256 -> 512 -> 1024, per-parent candidate widths 256 -> 128 -> 64, and the
    # top 1000 results per request. Kept as a separate row so the historical
    # sweep above keeps its exact arguments.
    run_args+=(
      --max-tokens 3
      --dynamic-beam-widths 256,512,1024
      --per-parent-beam-widths 256,128,64
      --result-width 1000
    )
  fi
  workload_args=(--beam-api v1 --beam-width "$beam_width" --input-length "$input_length" --batch-size "$batch_size" "${run_args[@]}")
  # Batch size 1 keeps the historical scenario id, so its rows, run history, and
  # trend line are picked up unchanged; only a batched row gets the extra token.
  scenario_id="daily-offline-${run_date}-${git_short}-bw${beam_width}-in${input_length}"
  if (( batch_size > 1 )); then scenario_id="${scenario_id}-b${batch_size}"; fi
  scenario_id="${scenario_id}-c1${run_suffix}"
  # Keep V1's historical IDs; V2 must never overwrite the same day's V1.
  if [[ "$model_runner" == v2 ]]; then scenario_id="${scenario_id}-mr-v2"; fi
  scenario_dir="$matrix_dir/$scenario_id"
  container_scenario_dir="$container_matrix_dir/$scenario_id"
  mkdir -p "$scenario_dir"
  mkdir -p "$scenario_dir/cpu-timing"
  rm -f "$scenario_dir/cpu-timing"/cpu-timing-*.json

  echo "[$scenario_index/$scenario_count] starting runner=$model_runner beam=$beam_width input=$input_length batch=$batch_size${profile:+ profile=$profile} at $(date --iso-8601=seconds); live log: $scenario_dir/benchmark.log"
  record_status running 0
  if ! source_unchanged; then
    record_status source_changed 2
    failed_count=$((failed_count + 1))
    echo "source changed during matrix; stopping further scenarios and publishing only earlier successes" >&2
    break 2
  fi

  # One logical batch prefills batch_size * input_length tokens (the begin token
  # is already part of input_length). Widen the captured Prefill grid when the
  # default one cannot hold that total: an uncaptured bucket silently falls back
  # to eager Prefill, which run_offline_benchmark.py refuses for the trend.
  scenario_prefill_tokens=$(( batch_size * input_length ))
  scenario_prefill_env=(-e VLLM_GR_PREFILL_GRAPH_MAX_BUCKET="$prefill_graph_max_bucket" -e VLLM_GR_PREFILL_GRAPH_BUCKET_STEP="$prefill_graph_bucket_step")
  if (( scenario_prefill_tokens > prefill_graph_max_bucket )); then
    scenario_max_bucket=$(( (scenario_prefill_tokens + prefill_graph_bucket_step - 1) / prefill_graph_bucket_step * prefill_graph_bucket_step ))
    scenario_prefill_env=(-e VLLM_GR_PREFILL_GRAPH_MAX_BUCKET="$scenario_max_bucket" -e VLLM_GR_PREFILL_GRAPH_BUCKET_STEP="$prefill_graph_bucket_step")
  fi

  offline_started=1
  # Formal samples are always probe-free, even if legacy callers pass 1.
  timing_env=(-e PYTHONPATH="$runtime_project_dir" -e VLLM_GR_LIGHTWEIGHT_TIMING=0 -e VLLM_GR_LIGHTWEIGHT_TIMING_DIR= -e VLLM_GR_PREFILL_GRAPH_KV_BOUND="$prefill_graph_kv_bound" ${scenario_prefill_env[@]+"${scenario_prefill_env[@]}"})
  if run_offline_sample raw-result.json "$diagnostic_prompts" \
    >"$scenario_dir/benchmark.log" 2>&1; then
    benchmark_exit=0
  else
    benchmark_exit=$?
  fi
  offline_started=0
  if ! source_unchanged; then
    record_status source_changed 2
    failed_count=$((failed_count + 1))
    echo "source changed during scenario; discarding this scenario from publication" >&2
    break 2
  fi
  if (( benchmark_exit != 0 )); then
    record_status benchmark_failed "$benchmark_exit"
    failed_count=$((failed_count + 1))
    echo "[$scenario_index/$scenario_count] FAILED benchmark (exit=$benchmark_exit); see $scenario_dir/benchmark.log; continuing" >&2
    continue
  fi

  comparison_args=()
  if [[ "${UNCONSTRAINED_E2E:-0}" == 1 ]]; then
    offline_started=1
    if run_offline_sample unconstrained.json 0 --unconstrained-e2e \
        >"$scenario_dir/unconstrained.log" 2>&1 && [[ -s "$scenario_dir/unconstrained.json" ]]; then
      comparison_args=(--unconstrained-result "$container_scenario_dir/unconstrained.json")
      record_status unconstrained_success 0
    else
      record_status unconstrained_failed 1
      failed_count=$((failed_count + 1))
      echo "Unconstrained E2E failed for $scenario_id; keeping constrained results" >&2
    fi
    offline_started=0
    if ! source_unchanged; then
      record_status source_changed 2
      failed_count=$((failed_count + 1))
      continue
    fi
  fi

  summary_args=(
    python3 "$container_script_dir/generate_summary.py"
    --raw-result "$container_scenario_dir/raw-result.json"
    --dataset-manifest "$container_data_dir/.onerec-manifest.json"
    --output "$container_scenario_dir/vllm-gr-summary.json"
    --run-id "$scenario_id"
    --warmup-requests "$warmup_requests"
    --beam-width "$beam_width"
    --input-length "$input_length"
    --batch-size "$batch_size"
    --cpu-timing-dir "$container_scenario_dir/cpu-timing"
    --execution-mode offline
    --host-name "$host_name"
    --container-name "$container"
    --git-sha "$git_sha"
    --git-subject "$git_subject"
    --git-branch "$git_branch"
    --source-change "$container_matrix_dir/source-change.json"
    --container-image "$image"
  )
  if [[ -n "$image_digest" ]]; then summary_args+=(--container-digest "$image_digest"); fi
  if generate_formal_summary "${comparison_args[@]}" >"$scenario_dir/summary.log" 2>&1; then
    summary_exit=0
  else
    summary_exit=$?
    if (( ${#comparison_args[@]} )) && generate_formal_summary >>"$scenario_dir/summary.log" 2>&1; then
      record_status comparison_summary_failed "$summary_exit"
      failed_count=$((failed_count + 1))
      summary_exit=0
    fi
  fi
  if (( summary_exit != 0 )) || [[ ! -s "$scenario_dir/vllm-gr-summary.json" ]]; then
    if (( summary_exit == 0 )); then summary_exit=1; fi
    record_status summary_failed "$summary_exit"
    failed_count=$((failed_count + 1))
    echo "[$scenario_index/$scenario_count] FAILED summary; raw data retained; see $scenario_dir/summary.log; continuing" >&2
    continue
  fi
  summary_paths+=("$scenario_dir/vllm-gr-summary.json")
  declare -p summary_args workload_args scenario_prefill_env use_v2 batch_size >"$scenario_dir/summary-command.sh"
  record_status success 0
  echo "[$scenario_index/$scenario_count] completed runner=$model_runner beam=$beam_width input=$input_length at $(date --iso-8601=seconds)"
 done
done

# All formal samples finish before any instrumented Worker process starts.
for summary_path in "${summary_paths[@]}"; do
  scenario_dir="$(dirname "$summary_path")"
  scenario_id="$(basename "$scenario_dir")"
  container_scenario_dir="$container_matrix_dir/$scenario_id"
  if ! source_unchanged; then
    record_status worker_source_changed 2
    failed_count=$((failed_count + 1))
    break
  fi
  source "$scenario_dir/summary-command.sh"
  if (( batch_size > 1 && use_v2 == 0 )); then
    record_status worker_skipped 0
    continue
  fi
  mkdir -p "$scenario_dir/worker-diagnostic/cpu-timing"
  record_status worker_running 0
  echo "Worker diagnostic: $scenario_id; separate process"
  offline_started=1
  worker_sample_count="$worker_diagnostic_prompts"
  if (( diagnostic_prompts > worker_sample_count )); then worker_sample_count="$diagnostic_prompts"; fi
  worker_sample_count=$(( (worker_sample_count + batch_size - 1) / batch_size * batch_size ))
  if docker exec -w "$container_project_dir" "${scenario_prefill_env[@]}" \
    -e NPY_DISABLE_CPU_FEATURES="$numpy_disabled_cpu_features" \
    -e PYTHONPATH="$container_script_dir/instrumentation:$runtime_project_dir" \
    -e VLLM_GR_LIGHTWEIGHT_TIMING=1 \
    -e VLLM_USE_V2_MODEL_RUNNER="$use_v2" \
    -e VLLM_GR_LIGHTWEIGHT_TIMING_DIR="$container_scenario_dir/worker-diagnostic/cpu-timing" \
    -e VLLM_GR_PREFILL_GRAPH_KV_BOUND="$prefill_graph_kv_bound" \
    -e HF_ENDPOINT="$hf_endpoint" -e HF_HUB_DISABLE_XET=1 \
    -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    "$container" python3 "$container_script_dir/run_offline_benchmark.py" \
    --output "$container_scenario_dir/worker-diagnostic/raw-result.json" \
    --data-dir "$container_data_dir" --model "$model_id" \
    --num-prompts "$worker_sample_count" --warmup-requests "$warmup_requests" \
    --diagnostic-prompts 0 "${workload_args[@]}" \
    >"$scenario_dir/worker-diagnostic/benchmark.log" 2>&1; then
    worker_exit=0
  else
    worker_exit=$?
  fi
  offline_started=0
  if (( worker_exit == 0 )) && source_unchanged; then
    if ! docker exec -w "$runtime_project_dir" -e PYTHONPATH="$runtime_project_dir" \
      -e VLLM_GR_LIGHTWEIGHT_TIMING=0 \
      -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
      "$container" "${summary_args[@]}" \
      --raw-result "$container_scenario_dir/worker-diagnostic/raw-result.json" \
      --output "$container_scenario_dir/worker-diagnostic/summary.json" \
      >"$scenario_dir/worker-diagnostic/summary.log" 2>&1; then
      record_status worker_summary_failed 1
      failed_count=$((failed_count + 1))
      continue
    fi
    if docker exec -w "$runtime_project_dir" -e PYTHONPATH="$runtime_project_dir" \
      -e VLLM_GR_LIGHTWEIGHT_TIMING=0 \
      -e LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
      "$container" python3 "$container_script_dir/attach_worker_diagnostic.py" \
      --summary "$container_scenario_dir/vllm-gr-summary.json" \
      --worker-dir "$container_scenario_dir/worker-diagnostic" \
      >"$scenario_dir/worker-diagnostic/attach.log" 2>&1; then
      record_status worker_success 0
      continue
    fi
  fi
  record_status worker_failed 1
  failed_count=$((failed_count + 1))
  echo "Worker diagnostic failed for $scenario_id; formal summary retained for publication" >&2
done

if (( failed_count > 0 )); then matrix_exit=1; fi
echo "matrix results: success=${#summary_paths[@]} failed=$failed_count; status=$status_file"

if [[ "$push_dashboard" != 1 ]]; then
  echo "daily benchmark matrix complete: $matrix_id"
  echo "PUSH_DASHBOARD=0; results were kept locally at $matrix_dir"
  exit "$matrix_exit"
fi

if [[ -z "$dashboard_dir" || ! -d "$dashboard_dir/.git" ]]; then
  echo "matrix summaries ready at $matrix_dir"
  echo "dashboard repository is not configured at $dashboard_dir; not publishing"
  exit 2
fi

if (( ${#summary_paths[@]} == 0 )); then
  echo "no successful scenarios to publish; logs retained at $matrix_dir" >&2
  exit "$matrix_exit"
fi

if [[ -n "$(git -C "$dashboard_dir" status --porcelain)" ]]; then
  echo "dashboard working tree is dirty; refusing to publish" >&2
  exit 2
fi
git -C "$dashboard_dir" pull --ff-only

published_files=()
for summary_path in "${summary_paths[@]}"; do
  scenario_id="$(basename "$(dirname "$summary_path")")"
  target_dir="$dashboard_dir/runs/vllm-gr/$host_name/$run_date/$scenario_id"
  mkdir -p "$target_dir"
  cp "$summary_path" "$target_dir/vllm-gr-summary.json"
  published_files+=("$target_dir/vllm-gr-summary.json")
done

git -C "$dashboard_dir" add "${published_files[@]}"
if ! git -C "$dashboard_dir" diff --cached --quiet; then
  git -C "$dashboard_dir" commit -m "Add vllm-gr matrix benchmark $matrix_id"
fi
# Also retry an already committed but previously unsuccessful push.
git -C "$dashboard_dir" push

echo "daily benchmark matrix complete: $matrix_id"
exit "$matrix_exit"

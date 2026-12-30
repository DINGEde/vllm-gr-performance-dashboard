#!/usr/bin/env bash
# Publish the day's sglang VS vllm-gr unconstrained comparison to the dashboard.
#
# Reads the day's raw unconstrained artifacts, builds the sglang.daily.v1
# summaries and the merged vllm-gr unconstrained file, rebuilds the comparison
# page data, commits the new runs/docs and pushes to main.
#
# Usage:
#   publish_dashboard.sh \
#     --sglang-results /home/l30088725/sglang-bench/results \
#     --vllm-gr-results /home/l30088725/vllm-gr-bench/results \
#     --dashboard /home/l30088725/vllm-gr-performance-dashboard \
#     [--date YYYY-MM-DD]
set -euo pipefail

SGLANG_RESULTS=""
VLLM_GR_RESULTS=""
DASHBOARD=""
RUN_DATE="${RUN_DATE:-$(TZ=Asia/Shanghai date +%F)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sglang-results) SGLANG_RESULTS="$2"; shift 2 ;;
    --vllm-gr-results) VLLM_GR_RESULTS="$2"; shift 2 ;;
    --dashboard) DASHBOARD="$2"; shift 2 ;;
    --date) RUN_DATE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$SGLANG_RESULTS" ]] || { echo "--sglang-results is required" >&2; exit 2; }
[[ -n "$VLLM_GR_RESULTS" ]] || { echo "--vllm-gr-results is required" >&2; exit 2; }
[[ -n "$DASHBOARD" ]] || { echo "--dashboard is required" >&2; exit 2; }
[[ -d "$DASHBOARD/.git" ]] || {
  echo "dashboard checkout not found at $DASHBOARD" >&2
  exit 2
}

current_branch="$(git -C "$DASHBOARD" branch --show-current)"
if [[ "$current_branch" != "main" ]]; then
  echo "dashboard checkout must be on branch main (currently: $current_branch); refusing to publish" >&2
  exit 2
fi

# The runners archive the day's artifacts under results/<Shanghai date>/.
SGLANG_DAY="$SGLANG_RESULTS/$RUN_DATE"
VLLM_GR_DAY="$VLLM_GR_RESULTS/$RUN_DATE"
SGLANG_MAIN="$SGLANG_DAY/unconstrained-main.json"
SGLANG_B8="$SGLANG_DAY/unconstrained-b8.json"
VLLM_GR_MAIN="$VLLM_GR_DAY/unconstrained-main.json"
VLLM_GR_B8="$VLLM_GR_DAY/unconstrained-b8.json"
for path in "$SGLANG_MAIN" "$SGLANG_B8" "$VLLM_GR_MAIN" "$VLLM_GR_B8"; do
  [[ -f "$path" ]] || { echo "missing benchmark artifact: $path" >&2; exit 2; }
done

if [[ -n "$(git -C "$DASHBOARD" status --porcelain)" ]]; then
  echo "dashboard working tree is dirty; refusing to publish" >&2
  exit 2
fi
git -C "$DASHBOARD" pull --ff-only origin main

python3 "$DASHBOARD/tools/sglang_benchmark/build_sglang_summary.py" \
  --input "$SGLANG_MAIN" --input-b8 "$SGLANG_B8" --output "$DASHBOARD/runs/sglang"

python3 "$DASHBOARD/tools/sglang_benchmark/merge_vllm_gr_unconstrained.py" \
  --input "$VLLM_GR_MAIN" --input-b8 "$VLLM_GR_B8" \
  --output "$DASHBOARD/runs/vllm-gr-unconstrained"

python3 "$DASHBOARD/scripts/build_sglang_vs_vllm_gr.py" \
  --source "$DASHBOARD/runs" --output "$DASHBOARD/docs"

git -C "$DASHBOARD" add runs/sglang runs/vllm-gr-unconstrained docs
if ! git -C "$DASHBOARD" diff --cached --quiet; then
  git -C "$DASHBOARD" commit -m "Add sglang VS vllm-gr comparison for $RUN_DATE"
fi

# Re-sync with origin/main after committing so a concurrent remote update
# (e.g. the daily matrix bot) does not reject the push; retry on a push race.
for attempt in 1 2 3; do
  git -C "$DASHBOARD" pull --rebase origin main
  if git -C "$DASHBOARD" push; then
    break
  fi
  if [ "$attempt" = 3 ]; then
    echo "failed to push after $attempt attempts" >&2
    exit 1
  fi
done

echo "sglang VS vllm-gr comparison for $RUN_DATE published"

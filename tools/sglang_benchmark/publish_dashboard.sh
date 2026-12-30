#!/usr/bin/env bash
# Publish the day's sglang unconstrained summary to the dashboard.
#
# Reads the day's raw unconstrained artifact, builds the sglang.daily.v1
# summaries merged into runs/sglang/L20/<date>/sglang-unconstrained-e2e.json,
# rebuilds the sglang page data, commits the new runs/docs and pushes to main.
#
# Usage:
#   publish_dashboard.sh \
#     --sglang-results /home/l30088725/sglang-bench/results \
#     --dashboard /home/l30088725/vllm-gr-performance-dashboard \
#     [--date YYYY-MM-DD]
set -euo pipefail

SGLANG_RESULTS=""
DASHBOARD=""
RUN_DATE="${RUN_DATE:-$(TZ=Asia/Shanghai date +%F)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sglang-results) SGLANG_RESULTS="$2"; shift 2 ;;
    --dashboard) DASHBOARD="$2"; shift 2 ;;
    --date) RUN_DATE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$SGLANG_RESULTS" ]] || { echo "--sglang-results is required" >&2; exit 2; }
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

# The runner archives the day's artifacts under results/<Shanghai date>/.
SGLANG_DAY="$SGLANG_RESULTS/$RUN_DATE"
SGLANG_MAIN="$SGLANG_DAY/unconstrained-main.json"
SGLANG_B8="$SGLANG_DAY/unconstrained-b8.json"
[[ -f "$SGLANG_MAIN" ]] || { echo "missing benchmark artifact: $SGLANG_MAIN" >&2; exit 2; }

if [[ -n "$(git -C "$DASHBOARD" status --porcelain)" ]]; then
  echo "dashboard working tree is dirty; refusing to publish" >&2
  exit 2
fi
git -C "$DASHBOARD" pull --ff-only origin main

SGLANG_ARGS=(--input "$SGLANG_MAIN")
if [[ -f "$SGLANG_B8" ]]; then
  SGLANG_ARGS+=(--input-b8 "$SGLANG_B8")
fi
python3 "$DASHBOARD/tools/sglang_benchmark/build_sglang_summary.py" \
  "${SGLANG_ARGS[@]}" --output "$DASHBOARD/runs/sglang"

python3 "$DASHBOARD/scripts/build_sglang_vs_vllm_gr.py" \
  --source "$DASHBOARD/runs" --output "$DASHBOARD/docs"

git -C "$DASHBOARD" add runs/sglang docs
if ! git -C "$DASHBOARD" diff --cached --quiet; then
  git -C "$DASHBOARD" commit -m "Add sglang unconstrained summary for $RUN_DATE"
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

echo "sglang unconstrained summary for $RUN_DATE published"

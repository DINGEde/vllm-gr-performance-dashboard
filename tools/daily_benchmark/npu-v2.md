# Run the NPU V2 dashboard with native Ascend

Run the V2 runner on the **host** after validating the OneRec graph example
in the all2 container. The current reference is GR 22700435 on Ascend 910B1.
The separate legacy NPU runner is unchanged.

## Local validation

Choose an allocated card. The commands below use card 6. Keep the model,
constraint catalog and prompt used for the OneRec graph check.

```bash
export NPU_DEVICE_ID=6
export CONTAINER_NAME=vllm-gr-native-a2-all2
export SCENARIO_SPECS=4:256:1024
export NUM_PROMPTS=16 WARMUP_REQUESTS=2 DIAGNOSTIC_PROMPTS=4
bash tools/daily_benchmark/npu_v2_daily_runner.sh
CACHE_CONTROL=1 bash tools/daily_benchmark/npu_v2_daily_runner.sh
SCENARIO_SPECS=1:128:128 bash tools/daily_benchmark/npu_v2_daily_runner.sh
```

Each invocation creates a new directory below `RESULTS_DIR` (default
`/tmp`). Look for the printed results path. It contains the local
`docs/npu-vllm-gr-v2-data.json`, page and a `runs` tree with one raw JSON
and benchmark log per scenario. No Git checkout is required for local runs.
An incomplete probe returns a failure status and leaves the available
measurements in this directory. Local runs never update the production snapshot.

## Runtime and provenance

- The runner sources `/opt/gr-env.sh`, uses `/opt/venv/bin/python` and
  imports the installed `/opt/vllm-gr` archive. The xLLM operator path is
  `/opt/xllm-opp`. The native platform and one visible card are checked
  before the first scenario. The driver verifies AscendModelRunner.
- The installation writes its commit to
  `/opt/ascend-build/gr.manual.revision`. The runner compares three native
  runtime files with that commit in the host `PROJECT_DIR` when available.
  This checks the runner, beam execution and graph code. Other local edits
  may still affect the result. Keep a separate clean installation for daily runs.
- The host GR checkout supplies Git metadata. Pulling it alone leaves the
  installed GR version unchanged. To measure a new commit, update or rebuild
  the container and rerun the environment and OneRec checks. The first
  native snapshot starts a separate PR comparison series.
- EngineCore runs in process for the post-canonical event hooks. Public
  prefix counters are enabled. This measurement version has its own trend
  boundary. E2E ends after the device fence and excludes lazy detokenization.

## Interpret the smoke run

Sixteen requests at batch four produce four first/repeat pairs. Each
three-step beam call has two Decode steps. Expect 16 measured FULL dispatches
per worker, no fallbacks and no missing shapes. Warmup and stage diagnostics
are outside the measured graph counter window. Prefill TND and BSND are
independent replay counts. Large prompts may have fewer replays than calls.

There are four diagnostic batch pairs. Prefill and Decode event intervals
are collected only in this pass. Device idle is a residual inside each span.

The historical raw keys `miss` and `hit` identify call order. The dashboard
uses First and Repeat. Reset and metric reads are outside E2E timing.
Canonical measurements use deltas in public engine token counters per batch.
Diagnostics use the Prefill schedule per request. A verified batch may still
include a row without reuse. The token ratio measures the fraction of prompt
tokens reused across observed pairs.

- `verified` requires zero reuse on every first call and positive repeat reuse
  for every measured batch or diagnostic row.
- `control_zero` requires zero reuse on both sides when resetting again before
  the repeat. A control cannot be published.
- `no_reusable_block` requires two measured zeros and a prompt at most one KV
  block long. GR needs one last token for Prefill. For 128-token blocks an
  input of 128 has no complete block available for reuse.
- `unavailable` indicates missing or inconsistent evidence. A measured
  violation is a `mismatch`. Inspect raw `prefix_cache.samples` and
  `diagnostic.prefix_cache.samples` to find the affected pair.

## Daily publication after review

To run all 30 scenarios locally in a clean shell, set `NPU_DEVICE_ID`
and `PUSH_DASHBOARD=0` before invoking the runner. Default settings use 100 requests,
four warmup batch pairs and diagnostics for all measured batches. Publishing
uses `PUSH_DASHBOARD=1` on a clean main checkout with the installed GR
revision available locally. The existing daily cron in
`/home/wangwei/vllm-gr/vllm-gr-performance-dashboard` retains automatic
publication for the full matrix. The runner checks the identity of both
directories, so a symlink from `/home` to `/dataset/home` also works.
Other checkouts default to local runs.
Set `PUSH_DASHBOARD=0` to force local execution. The runner requires the full
daily configuration and successful validation before copying results into
the checkout, committing the raw JSON and snapshot, and pushing main.
The legacy runner and its archive remain separate.

Run `python -m pytest tests/test_run_offline_benchmark_npu.py tests/test_npu_v2_dashboard.py`
in the dashboard checkout for CPU and frontend regressions. Validate actual
timing, prefix counters and graph replay on the target NPU as well.

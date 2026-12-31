# Run the NPU V2 dashboard with native Ascend

Run these scripts on the **host** after validating the OneRec graph example
in the all2 container on Ascend 910B1. Use `npu_v2_daily_main.sh` to track
vllm-gr main and `npu_v2_daily_runner.sh` to test the installed GR revision.

## Track vllm-gr main

The former standalone `npu_v2_daily_main_v3.sh` is now
`tools/daily_benchmark/npu_v2_daily_main.sh`. It finds the dashboard checkout
relative to its own location. Set `DASHBOARD_DIR` to override it.
The host needs Bash, Git, Docker, Python 3, `flock` and `sha256sum`. Run as
the user who owns the dashboard checkout and the GR mirror.

By default `PROJECT_DIR` points to the dedicated bare repository
`/home/wangwei/vllm-gr/vllm-gr-benchmark.git`. Reuse it if it exists.
For a new installation, create it once with access to the full main history.

```bash
export PROJECT_DIR=/home/wangwei/vllm-gr/vllm-gr-benchmark.git
git clone --bare --single-branch --branch main https://github.com/vllm-project/vllm-gr.git "$PROJECT_DIR"
```

Use the following commands independently from the dashboard root. The
examples use card 6 and container `vllm-gr-native-a2-all2`. Override
`CONTAINER_NAME`, `MODEL_PATH`, `CATALOG` and `PROMPT` as needed. Model and
catalog paths must be visible inside the container.

```bash
bash tools/daily_benchmark/npu_v2_daily_main.sh check
NPU_DEVICE_ID=6 bash tools/daily_benchmark/npu_v2_daily_main.sh smoke
NPU_DEVICE_ID=6 bash tools/daily_benchmark/npu_v2_daily_main.sh matrix
```

| Mode | Work | Publication |
| --- | --- | --- |
| `check` (default) | Fetch main and check build inputs and Python dependencies without using a card | None |
| `smoke` | Run `4:256:1024` with 16 requests, two warmup pairs and four diagnostic pairs | Local only |
| `matrix` | Run all 30 scenarios on one GR commit | Local only |
| `daily` | Update dashboard main and run all 30 scenarios with the standard settings | Commit and push after validation |
| `pending` | List and validate queued results offline, without Docker | None |
| `publish` | Retry queued results in date order without Docker or a card | Push verified results only |

The first four modes fetch GR into `refs/remotes/origin/main`. Set `GR_BENCH_SHA` to a
full 40-character commit reachable from that ref for a manual rerun.
Leave it unset in cron. The launcher checks the selected source against
`/opt/ascend-build/gr.manual.revision` and verifies the requirements chain
from `npu.txt` through `cpu.txt` to `common.txt` in `/opt/venv`. Changes to
`docker/Dockerfile.npu.ci` are logged for information only. All modes reuse the
installed image, so a passing check does not guarantee parity with a fresh CI build.
An unreviewed change to a protected input (such as runtime constraints or the
xLLM binding) or a dependency mismatch stops the run before publication.
Review the diff and update the installation as needed before retrying.

Both launchers use `npu_v2_native.sh` to check the runtime files for the
measured revision. Before GR #1202 the native backend lived under
`vllm_gr/platforms/npu`. After the split, the device backend lives in
`vllm_ascend_native` and the GR Beam adapter in `vllm_gr/platforms/npu/gr`.
The main launcher accepts the reviewed packaging change for this split only
for the exact old and new versions of `pyproject.toml`. It checks the source
of both packages for split runs. A missing backend file fails the check.
The stage probe follows the selected Beam adapter. Decode graph deltas,
cache evidence, and the canonical E2E window use the same measurement rules.

For measurements, the launcher extracts the selected Git archive into a
temporary container directory, verifies the imported GR path and leaves
`/opt/vllm-gr` intact. The raw result records the measured `source.git_sha`
and the installation's `source.installed_gr_sha`. Logs and results remain
under the printed host directory even if validation fails.

### Memory checks and scenario retries

Before starting each engine (including a retry), the driver reads free and
total HBM on logical NPU 0, the single card selected by `NPU_DEVICE_ID`.
It requires the same 50% of total memory as the engine. If memory is low,
the driver exits with status 75 before timing begins. The host waits 60
seconds and starts the same scenario again on the same card. The driver
releases its device context during the wait. The whole job shares a limit
of 30 waits by default. Set `NPU_MEMORY_RETRIES` to change the limit, or
use 0 to stop on the first low reading. Exhaustion stops publication.
`check` stays card-free.

After the first pass, `matrix` and `daily` retry each failed scenario once.
This includes driver errors, timeouts, failed copies and failed Stage, Graph
or prefix-cache checks. The retry keeps the original GR commit and parameters.
Successful scenarios are retained. The first and second attempts log to
`benchmark.log` and `benchmark.retry.log` in each scenario directory.
Only validated raw results enter the snapshot. If any scenario still fails,
the job exits with a nonzero status and the results stay local. The `smoke`
mode checks memory but does not run a second pass.

### Git retries and recovery

Transient network failures retry after `GIT_RETRY_INTERVAL` seconds (60 by default).
The limits include the first attempt. Defaults are `GIT_FETCH_ATTEMPTS=5`,
`GIT_PUSH_ATTEMPTS=10` and `GIT_NETWORK_TIMEOUT=120` seconds per network command.
Authentication and local permission errors stop immediately. A failed GR fetch
never falls back to stale code. Optionally set `GIT_SSH_443=1` to retry timed-out
`git@github.com:` connections via `ssh.github.com:443`. This requires an
already trusted host key and does not change Git or SSH configuration.

Only `daily` queues a validated 30-scenario batch. The default directory is
`../npu-pending/YYYY-MM-DD` relative to the dashboard checkout. Override its
parent with `NPU_PENDING_DIR` consistently across invocations. Keep the same
origin URL. The manifest records the measured GR revision and raw file SHA-256s.

```bash
bash tools/daily_benchmark/npu_v2_daily_main.sh pending
bash tools/daily_benchmark/npu_v2_daily_main.sh publish
```

`daily` drains the queue before starting a new run and skips an already published
day. An unresolved queue error stops the job. `PUSH_DASHBOARD=0` blocks both
`daily` and `publish`. Publication builds the snapshot in a temporary worktree
from the latest remote main and retries concurrent updates without force pushing.
Matching remote files count as success even after a lost push reply. Different
same-day files stop publication. Verified batches move to `sent/YYYY-MM-DD`.

### Schedule publication

Use a clean dashboard `main` tracking `origin/main` with noninteractive Git
access. Run `daily` with the standard settings in a clean shell. It requires
100 requests, four warmup pairs, diagnostics for all batches, three generated
steps and graph execution. Stage, graph and prefix-cache validation must pass
for all 30 scenarios before publication.

```bash
NPU_DEVICE_ID=6 bash tools/daily_benchmark/npu_v2_daily_main.sh daily
```

Replace any previous benchmark entry for the same job when switching to the
repository launcher. The per-user lock also covers the standalone V3 launcher.

```cron
0 3 * * * cd /home/wangwei/vllm-gr/vllm-gr-performance-dashboard && NPU_DEVICE_ID=6 bash tools/daily_benchmark/npu_v2_daily_main.sh daily >> /tmp/npu_v2_daily_runner.log 2>&1
```

## Local validation of the installed GR revision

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

### Installed runner runtime and provenance

- The runner sources `/opt/gr-env.sh`, uses `/opt/venv/bin/python` and
  imports the installed `/opt/vllm-gr` archive. The xLLM operator path is
  `/opt/xllm-opp`. The native platform and one visible card are checked
  before the first scenario. The driver verifies AscendModelRunner.
- The installation writes its commit to
  `/opt/ascend-build/gr.manual.revision`. The runner compares the native
  runtime files with that commit in the host `PROJECT_DIR` when available.
  This checks the runner, beam execution and graph code. Other local edits
  may still affect the result. Keep a separate clean installation for daily runs.
- The host GR checkout supplies Git metadata. Pulling it alone leaves the
  installed GR version unchanged. Use the main launcher above for compatible
  source updates, or rebuild the container and rerun the checks. The first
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

The historical raw keys `miss` and `hit` identify call order. Gray dashed
lines show unverified historical calls. The dashboard labels verified results
MISS and HIT and shows NA when HIT is unavailable. Reset and metric reads
are outside E2E timing.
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

## Publication with the installed revision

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

Run `python -m pytest tests/test_run_offline_benchmark_npu.py tests/test_npu_v2_dashboard.py tests/test_npu_v2_daily_main.py`
in the dashboard checkout for CPU and frontend regressions. Validate actual
timing, prefix counters and graph replay on the target NPU as well.

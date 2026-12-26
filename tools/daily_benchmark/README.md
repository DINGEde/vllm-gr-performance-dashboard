# vLLM-GR daily performance benchmark toolkit

This toolkit fetches `main`, runs the OneRec offline benchmark matrix, writes JSON summaries in a common format, and publishes the results to the dashboard. It keeps configuration separate from code so you can deploy the same scripts on several servers.

This guide covers data collection. For the MkDocs site, chart builders, and GitHub Pages deployment, see the [repository README](../../README.md).

> **Deploy these scripts to `$PROJECT_DIR/tools/daily_benchmark/`.** The `docker exec` calls in `daily_runner.sh` invoke Python scripts at `$container_project_dir/tools/daily_benchmark/<script>.py` inside the container. The dashboard repository holds the canonical copies. `sync_scripts.sh` copies them one way to the deployment directory on the runner.

## Default benchmark matrix

The matrix has nine scenarios.

- Input length 1024 with beam widths 64, 128, and 256.
- Beam width 128 with input lengths 512, 2048, and 4096.
- Beam width 128 and input length 1024 with batch sizes 2 and 4. See [Multi-request batches](#multi-request-batches).
- Beam width 1024, input length 4096, batch size 4, and the `customer` profile. See [Customer workload](#customer-workload).

The default matrix is defined in `daily_runner.sh`. Set `SCENARIO_SPECS` to replace the entire matrix. Specify each scenario as `beam:input`, `beam:input:batch`, or `beam:input:batch:customer`. Standard beam widths are 64, 128, and 256. Beam width 1024 requires the `customer` profile. Supported batch sizes are 1, 2, and 4.

- Each sample resets the cache, measures a miss, then measures a hit with identical input.
- `MAX_CONCURRENCY=1`
- The runner collects formal E2E samples first. It calls `GRLLM.beam_search(..., output_mode="compact")` for the entire batch and stops the clock after CUDA synchronization. For a pinned SHA that predates the API rename, it prefers `GRLLM.beam_search_v1()`.
- After formal sampling, the runner collects a smaller set of diagnostic samples to help explain day-to-day changes in individual stages.

### Multi-request batches

- **Supported batch sizes are 1, 2, and 4.** Model Runner V2 records the actual Prefill graph capture shapes and dispatch counts so you can check which execution path each scenario used.
- Batch size 1 retains the historical scenario ID, key, sweep axis, and sample array length. Larger batches append `-b{N}` to the scenario ID, use `bw{W}-in{L}-b{B}` as `scenario.key`, and set `sweep.axis` to `batch_size`.
- **`--num-prompts` counts requests.** With batch size 4, 100 requests make 25 logical batch calls. `duration_seconds`, the denominator for throughput, is the total wall-clock duration of those calls.
- Larger batches use the same `_measure_request_diagnostic_v1` path as batch size 1. Each logical batch produces one diagnostic sample. The timing boundaries are phase dispatch or stage completion. A batch still has one Prefill dispatch and one Decode dispatch that each cover all its requests, so the timing scope is the same as for one request. `latency_ms` includes GPU compute, device idle, dispatch, CPU lead, and host overhead for larger batches as well. The eight compute and diagnostic trend charts can display those values.
- Model Runner V2 collects Worker CPU timings in a separate pass with the same batch and beam settings. When running Model Runner V1 manually, the Worker probe still skips larger batches.
- `results.samples` expands `e2el_ms` and `output_tokens` to one entry per request. Requests in the same logical batch complete together and share the batch wall-clock time. Repeating each batch sample `batch_size` times produces the per-request distribution without changing its percentiles.

By default, the GPU runner fetches `main` directly from [vllm-project/vllm-gr](https://github.com/vllm-project/vllm-gr), archives the fetched commit, and measures that snapshot. A failed fetch aborts the run. The runner leaves the checked-out branch in place and reads the constraint table from the working tree as described below.

### Customer workload

The `1024:4096:4:customer` scenario is a separate row in the default matrix. It mirrors a typical production workload for a customer.

| Customer setting | Toolkit setting |
|---|---|
| `batch_size=4` | `--batch-size 4`, or four requests per call |
| `prefill_tokens=4096` | `--input-length 4096`. The dataset provides 4095 tokens and the engine adds `<\|sid_begin\|>` to reach exactly 4096 Prefill tokens. |
| `beam_width=1024` | `--beam-width 1024`, the beam storage capacity per request |
| `dynamic_beam_widths=[256,512,1024]` | `--dynamic-beam-widths 256,512,1024`, the beam width retained at each generation step |
| `per_parent_beam_widths=[256,128,64]` | `--per-parent-beam-widths 256,128,64`, the number of candidates expanded per parent beam |
| `result_width=1000` | `--result-width 1000`, the number of sequences returned per request |
| `max_tokens=3` | `--max-tokens 3` generates three tokens. The toolkit adds start and end boundary tokens, so the reported `max_tokens` is 5. |

- **Candidate width is independent of beam width.** The kernel caps the candidate count `K` per row at 256. Beam width `W=1024` requires an explicit `constraint_table.candidate_width`. The toolkit uses `max(per_parent_beam_widths)=256` for `candidate_width`, `max_top_k`, and `max_logprobs`. This configuration therefore differs from a wider version of the neighboring 128 or 256 beam rows.
- **The runner expands the Prefill CUDA graph grid for this scenario.** The default grid captures up to 8192 tokens, while 4 × 4096 = 16384 exceeds that limit. When `batch_size * input_length` exceeds the grid, the runner sets `VLLM_GR_PREFILL_GRAPH_MAX_BUCKET` to the required size rounded up to a multiple of `VLLM_GR_PREFILL_GRAPH_BUCKET_STEP`. This avoids an unexpected fallback to eager Prefill.
- The single-request Worker CPU timing probe skips its second pass for batch size 4.
- The scenario key is `bw1024-in4096-b4`, and `sweep.axis` is `batch_size`. The summary's `benchmark_args` also records `dynamic_beam_widths`, `per_parent_beam_widths`, `result_width`, `generated_steps`, and `candidate_width`. The dashboard displays these in **Current configuration**.
- The dashboard's **Customer scenario · Typical customer workload** section lists these settings before the first result for the scenario is available.

To run only the customer scenario, use the following command.

```bash
SCENARIO_SPECS=1024:4096:4:customer RUN_TAG=customer-check PUSH_DASHBOARD=0 ./daily_runner.sh
```

Use `beam:input` or `beam:input:batch` for standard scenarios. Beam width `1024` requires the `:customer` suffix because that profile sets the candidate width explicitly.

### Synthetic smoke test without dataset access

The `OpenOneRec-RecIF` dataset requires Hugging Face access. If the runner has no token, use synthetic prompts to exercise the same engine path. The summary marks the results as ineligible for a baseline.

```bash
# Point PYTHONPATH at the vLLM-GR source tree under test and add the virtual
# environment to PATH so torch.compile / Inductor can find its ninja binary.
env PATH=<venv>/bin:$PATH PYTHONPATH=/path/to/vllm-gr CUDA_VISIBLE_DEVICES=0 \
  python tools/daily_benchmark/run_offline_benchmark.py \
    --output /tmp/smoke/raw-result.json \
    --model /path/to/OneRec-1.7B \
    --catalog /path/to/video_constraint_triples.json \
    --num-prompts 8 --warmup-requests 2 --diagnostic-prompts 2 \
    --beam-api v1 --beam-width 128 --input-length 1024 --batch-size 4 \
    --synthetic-prompts \
    --synthetic-prompt-file /path/to/vllm-gr/tests/resources/single_one_rec_prompt.txt

python tools/daily_benchmark/generate_summary.py ... --dataset-kind synthetic-smoke
```

- `--synthetic-prompts` repeats the tokenized text from `--synthetic-prompt-file` to fill `input_length - 1` tokens, using a different starting offset for each request. With no prompt file, it uses deterministic random token IDs.
- The summary sets `dataset.kind=synthetic-smoke`, `representative=false`, `baseline_eligible=false`, and `trend_eligible=false`. The dashboard excludes these results from the baseline and production trends.
- For a customer-scenario smoke test, use `--beam-width 1024 --input-length 4096 --max-tokens 3 --dynamic-beam-widths 256,512,1024 --per-parent-beam-widths 256,128,64 --result-width 1000`. Set `VLLM_GR_PREFILL_GRAPH_MAX_BUCKET=16384` in the environment, since 4 × 4096 exceeds the default capture grid of 8192.

## Toolkit contents

**Entry points**

- `preflight.sh` checks the environment, configuration, dataset, and GPU without starting the model. Run it first.
  Both preflight and normal runs call the pinned checkout's `check_vllm_runtime()`
  inside the configured container before dataset verification. A version mismatch
  stops the matrix before the first scenario. Check `runtime-check.log` in the
  matrix directory and select an image compatible with that commit.
- `sync_scripts.sh` is the cron entry point. It runs `pull --ff-only` in the dashboard checkout, copies the toolkit to the runner with `rsync`, and executes `daily_runner.sh`.
- `daily_runner.sh` runs the formal matrix, summarizes results, and publishes them when configured.
- `install_cron.sh` installs or removes the scheduled job. Repeated installation leaves one job.

**Measurement and summaries**

- `run_offline_benchmark.py` measures offline Beam Search and records the entry point and output mode used.
- `run_benchmark.sh` and `start_service.sh` are older scripts for online serving. The daily job runs the offline path.
- `generate_summary.py` writes `vllm-gr.daily.v1` results.
- `attach_worker_diagnostic.py` adds Worker CPU diagnostic timings to the summary.
- `instrumentation/` contains optional lightweight CPU function timing that avoids I/O on the hot path. `sitecustomize.py` loads the instrumentation.
- `validate_lightweight_timing.py` and `print_matrix_summary.py` help inspect results.

**Data and provenance**

- `download_onerec_dataset.py` fetches and verifies the OneRec dataset.
- `collect_daily_changes.py` records commits and merged PRs since the previous daily snapshot.
- `collect_service_metrics.py` collects service metrics for the online path.
- `prepare_native_source.py` creates a source snapshot for each matrix run.
- `backfill_engine_fields.py` is a one-off tool for historical results and has no caller in the daily workflow.

**Independent A/B tools**

- `ab_runner.sh`, `abs_runner.sh`, `abs_matrix.py`, and `compare_ab.py` run outside the daily workflow.

**Other files**

- `build_package.sh` creates a distributable tar archive under `/tmp` by default.
- `tests/` checks the measurement contract. On Linux, run `python -m pytest tools/daily_benchmark/tests/`.
- `benchmark.env.example` is the runner configuration template.

## Prerequisites

### Host

Install `bash`, `git`, `docker`, `nvidia-smi`, `flock`, `timeout`, and `rsync`.

The host uses Python 3 to run two standard-library-only scripts, `collect_daily_changes.py` and `prepare_native_source.py`. Keep pandas, Torch, and vLLM in the container so their versions come from the benchmark environment.

### Container image

Build the image locally as `vllm-gr:dev`. This image is unavailable from a registry. The following Dockerfile is the example used on the benchmark host. Build it with `docker build -t vllm-gr:dev .` from a build context containing the vLLM-GR checkout.

```dockerfile
FROM vllm/vllm-openai:v0.30.0
RUN python3 -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
WORKDIR /opt/vllm-gr
COPY . /opt/vllm-gr
RUN python3 -m pip install --no-cache-dir -e ".[dev]"
ENV HF_ENDPOINT=https://hf-mirror.com
ENV HF_HOME=/root/.cache/huggingface
```

`pip install -e .` registers `/opt/vllm-gr` as the editable source directory. **Bind-mount the checkout at that exact path.** Otherwise, the container imports the copy baked into the image during `COPY`.

Match the base image to the vLLM-GR revision being measured. The `main` setup documented here uses vLLM 0.30.0 and checks compatibility at startup in `vllm_gr/_env_check.py`. The daily runner uses `MODEL_RUNNERS` to set `VLLM_USE_V2_MODEL_RUNNER`. Running `run_offline_benchmark.py` directly without that environment variable defaults to Model Runner V1.

The image label is set by the `--container-image` default of `vllm-gr:dev` in `generate_summary.py:290`. `daily_runner.sh` leaves that default in place. Update the default if you use a different image name.

### Container instance

The benchmark container on host 10018 was started with settings equivalent to the following.

```bash
docker run -d --name vllm-gr-benchmark-gpu1 \
  --gpus '"device=1"' \
  --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --security-opt label=disable \
  -v "$PROJECT_DIR":/opt/vllm-gr \
  -v /path/to/onerec-data:/opt/vllm-gr/data \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  vllm-gr:dev sleep infinity
```

- Match `--gpus device=N` to `GPU_INDEX` in `benchmark.env`. `daily_runner.sh:94-98` checks the requested index in `DeviceRequests` and aborts on a mismatch.
- NCCL requires `--ipc=host` or a large enough `--shm-size`, along with `--ulimit memlock=-1`.
- The default `RestartPolicy=no` leaves the container stopped after the host reboots. Subsequent cron runs fail with a line in `cron.log` and no email because `MAILTO=""`. Use `--restart unless-stopped` or run `docker start` after a reboot.
- Run Git commands on the host against the bind-mounted checkout. The container image has no Git installation.

### Data and credentials

1. **Model.** Use `OpenOneRec/OneRec-1.7B`, the default in `benchmark.env.example`.
2. **Dataset.** Use `benchmark_data/video/video_test.parquet` from `OpenOneRec/OpenOneRec-RecIF` at `DEFAULT_REVISION` in `download_onerec_dataset.py`. Both the model and dataset repositories require Hugging Face access.
3. **Constraint table.** `run_offline_benchmark.py:610-613` defaults `--catalog` to `/opt/vllm-gr/test_profilling/video_constraint_triples.json`, which maps to `$PROJECT_DIR/test_profilling/video_constraint_triples.json` on the host. The runner relies on that default. The file is about 40 MB, and `test_profilling/` is untracked in vLLM-GR. Engine initialization fails for every scenario if it is missing. The checked-in copy is byte-for-byte identical.

   ```bash
   sha256sum tools/AB_Tests/constraints/video_constraint_triples.json   # d3fb0051...
   mkdir -p test_profilling
   cp tools/AB_Tests/constraints/video_constraint_triples.json test_profilling/video_constraint_triples.json
   ```

4. **Hugging Face credentials.** Root inside the container creates the cache directory. Its host permissions are `drwx------ root root`, so the host user cannot read or write it. Log in from inside the container.

   ```bash
   docker exec -it vllm-gr-benchmark-gpu1 hf auth login
   ```

   This cache contains the actual token. Keep it out of copies and archives.

Keep SSH private keys, Hugging Face tokens, `~/.cache`, and populated `benchmark.env` files on the runner and out of shared packages.

## Configuration

```bash
cd $PROJECT_DIR/tools/daily_benchmark
cp benchmark.env.example benchmark.env
chmod 600 benchmark.env
vi benchmark.env
```

`benchmark.env` is ignored by Git and excluded from script synchronization. Keep it local to its runner.

| Variable | Default | Description |
|---|---|---|
| `PROJECT_DIR` | Unset | Required. Absolute path to the vLLM-GR checkout. See the note below. |
| `CONTAINER_NAME` | `vllm-gr-benchmark` | Name of the running benchmark container. |
| `HOST_NAME` | `$(hostname -s)` | Host label stored in result metadata. |
| `GPU_INDEX` | `0` | Must match `--gpus device=N` for the container. |
| `CONTAINER_PROJECT_DIR` | `/opt/vllm-gr` | Mount point for the host's `PROJECT_DIR` in the container. |
| `CONTAINER_DATA_DIR` | `$CONTAINER_PROJECT_DIR/data` | Dataset path inside the container. |
| `MODEL_ID` | `OpenOneRec/OneRec-1.7B` | |
| `HF_ENDPOINT` | `https://hf-mirror.com` | Use `https://huggingface.co` if the host connects directly to Hugging Face. |
| `DASHBOARD_DIR` | Unset | Dashboard checkout used for publishing when `PUSH_DASHBOARD=1`. |
| `PUSH_DASHBOARD` | `0` | See [Publish to the dashboard](#publish-to-the-dashboard). |
| `NUM_PROMPTS` | `100` | Number of formal request samples per scenario. |
| `WARMUP_REQUESTS` | `4` | |
| `MAX_CONCURRENCY` | `1` | The runner requires `1`. |
| `GPU_IDLE_LIMIT_MIB` | `1024` | Skip the run when GPU memory usage exceeds this threshold. |
| `LIGHTWEIGHT_TIMING` | `0` | Keep this at `0` for production trends. |
| `DIAGNOSTIC_PROMPTS` | `20` | |
| `WORKER_DIAGNOSTIC_PROMPTS` | `20` | Worker diagnostic sample count per scenario. Must be a positive integer. The effective count is the greater of this value and `DIAGNOSTIC_PROMPTS`. |
| `VLLM_GR_PREFILL_GRAPH_KV_BOUND` | `4096` | Engine-side Prefill graph KV bound. |
| `SOURCE_REPOSITORY` | `https://github.com/vllm-project/vllm-gr` | URL of the vLLM-GR repository being measured. Set this to the fork URL when measuring a fork. |
| `SOURCE_BRANCH` | `main` | Branch to fetch from `SOURCE_REPOSITORY`. |
| `VLLM_GR_PREFILL_GRAPH_MAX_BUCKET` | `8192` | Default upper limit for the engine's Prefill capture grid. The runner increases it per scenario if `batch_size × input_length` exceeds the limit. The customer scenario uses 16384. |
| `VLLM_GR_PREFILL_GRAPH_BUCKET_STEP` | `128` | Grid step. The runner rounds each scenario's required size up to a multiple of this value. |
| `AUTO_RESTART_CONTAINER` | `1` | See [Automatic GPU recovery](#automatic-gpu-recovery). |
| `CRON_SCHEDULE` | `30 2 * * *` | |
| `CRON_LOG` | Unset | File that receives cron output. |

Set `PROJECT_DIR` in `benchmark.env` to the vLLM-GR checkout mounted into the benchmark container. When you invoke the scripts directly from a vLLM-GR checkout where the toolkit is deployed, the runner can infer this directory from the script location.

### Settings to review on a different host

Set the host paths and `GPU_INDEX` in `benchmark.env`. Review these settings
before using the scripts on a different machine.

| Location | What to check |
|---|---|
| `NPY_DISABLE_CPU_FEATURES` in `daily_runner.sh` | The default disables `AVX512F,AVX512CD,AVX512_SKX` for the benchmark host's Xeon Gold 6133. Set the value for your host's CPU and NumPy build. Set it to an empty string to remove this override. |
| `LD_LIBRARY_PATH` in `daily_runner.sh` | Check each container invocation. The current paths include the CUDA 13.0 compatibility libraries. Adapt them to your container image and driver. |
| GPU collection in `generate_summary.py` | The GPU query uses `nvidia-smi --id=0`. Pass the configured benchmark device to the query and verify its index in the environment where the query runs. Use the measured device label and count in `environment.hardware` and `environment.gpu.count`, which currently default to `L20` and `1`. |
| Image and checkout defaults in `generate_summary.py` | Check `--container-image` (default `vllm-gr:dev`) and `--repo-dir` (default `/opt/vllm-gr`). |
| `run_offline_benchmark.py` | The default `--catalog` path is under `/opt/vllm-gr/test_profilling/`. Adjust it to match your mounted catalog if needed. |

After the first smoke test, compare the summary's hardware, GPU name, count,
memory, and driver with the device used by the benchmark. Then follow the
[dashboard hardware and timeline settings](../../README.md#running-on-different-hardware-or-a-different-timeline)
to check release grouping and both date cutoffs.

### Optional unconstrained E2E comparison

Set `UNCONSTRAINED_E2E=1` in the host's `benchmark.env` for CUDA builds
supporting `gr.constraint_mode=none`. Each successful scenario gets a second
process with the same source, prompt selection, warmup, batch, beam schedule
and graph settings. It resets the prefix cache before each batch and immediately
repeats that batch. It skips stage and worker timing. Budget for an extra
engine startup per scenario when choosing the cron schedule.

The comparison lives in `unconstrained.json`. The summary checks the prompt
digest and batch count before including `results.latency_ms.e2el_unconstrained`
and `e2el_hit_unconstrained`. The dashboard overlays these on the corresponding
E2E trends. A failed comparison process leaves the original measurements
available for publication and makes the matrix exit nonzero.

### Schedule time zone

The runner computes `run_date` using `TZ=Asia/Shanghai` (`daily_runner.sh:63`), and summaries use the same day boundary. Date buckets therefore stay consistent across hosts. `CRON_SCHEDULE` uses the host's local time zone. If the host uses a different zone, choose a time near 03:30 Beijing time to keep sampling times aligned with the historical series.

## Collect your first results

```bash
# 1. Prepare the checkout and container.
git clone <vllm-gr> "$PROJECT_DIR" && cd "$PROJECT_DIR"
docker run -d ... # See Container instance above.

# 2. Prepare the constraint table.
mkdir -p test_profilling
cp tools/AB_Tests/constraints/video_constraint_triples.json test_profilling/video_constraint_triples.json

# 3. Configure the runner.
cd tools/daily_benchmark
cp benchmark.env.example benchmark.env && chmod 600 benchmark.env && vi benchmark.env

# 4. Check the environment, branch, dataset, and GPU without starting the model.
./preflight.sh
# A successful run should include: preflight OK: ... branch=main sha=... scenarios=9

# 5. Run once manually and keep the results local.
BENCHMARK_CONFIG=$PWD/benchmark.env PUSH_DASHBOARD=0 ./daily_runner.sh

# 6. Install the scheduled job.
./install_cron.sh install && crontab -l
```

To smoke-test one scenario, use the following command.

```bash
SCENARIO_SPECS=128:1024 RUN_TAG=manual-test PUSH_DASHBOARD=0 ./daily_runner.sh
```

To run just the multi-request batch rows, use the following commands.

```bash
SCENARIO_SPECS=128:1024:2 RUN_TAG=batch2-check PUSH_DASHBOARD=0 ./daily_runner.sh
SCENARIO_SPECS=128:1024:4 RUN_TAG=batch4-check PUSH_DASHBOARD=0 ./daily_runner.sh
```

Use batch sizes 1, 2, or 4. The engine captures the Prefill CUDA graph for the exact sizes in `PREFILL_GRAPH_CAPTURE_NUM_REQS = (1, 2, 4)`. vLLM-GR added batch size 2 in `955b712`. Other sizes silently fall back to eager Prefill and use a different execution configuration from neighboring rows.

The formal defaults are `LIGHTWEIGHT_TIMING=0` and `DIAGNOSTIC_PROMPTS=20`. Keep lightweight Worker timing disabled for production trends. Turning it on manually marks the run as ineligible for trends. The diagnostic pass always starts after all formal E2E samples, keeping instrumentation overhead out of the formal measurements.

## Script synchronization and scheduling

The cron entry point is `sync_scripts.sh`. It first runs `git -C "$DASHBOARD_DIR" pull --ff-only`, copies `tools/daily_benchmark/` to `$PROJECT_DIR/tools/daily_benchmark/` with `rsync`, and then executes the runner. Treat the repository as the canonical source. The next successful sync overwrites server-side script edits.

Synchronization preserves local state by excluding `benchmark.env`, `__pycache__/`, `backups/`, `*.bak*`, and `*.before-*`.

If the pull fails, the dashboard checkout is on a branch other than `main`, or `DASHBOARD_DIR` is unset, the sync step warns and the job runs the existing scripts. Set `SYNC_DASHBOARD=0` in `benchmark.env` to disable the sync step.

To preview what the sync would change, use the following command.

```bash
BENCHMARK_CONFIG=$PWD/benchmark.env SYNC_DRY_RUN=1 ./sync_scripts.sh
```

Install or remove the scheduled job with the corresponding command.

```bash
./install_cron.sh install
./install_cron.sh remove
```

Repeated installation leaves one cron entry.

## Publish to the dashboard

`PUSH_DASHBOARD=0` is the default. It saves results locally under `$PROJECT_DIR/results/daily/<matrix_id>/`.

With `PUSH_DASHBOARD=1`, the runner finishes the matrix, commits the results to the `DASHBOARD_DIR` checkout, and rebuilds the site data.

Before enabling publication, check both conditions.

1. **You need push access to the dashboard repository.** For an independent deployment, use a fork you control.
2. **The dashboard working tree must be clean.** `daily_runner.sh:398` refuses to publish when `git status --porcelain` reports any changes. Keep manually generated files and `build_package.sh` output outside the checkout.

> **Give independent publishers for the same hardware separate forks.** The GPU builder selects one point for a given date, scenario, pipeline, ModelRunner, hardware label, and release series. Host name is absent from that key, so overlapping results from two hosts in the same series can replace each other.

If `PUSH_DASHBOARD=1` and `DASHBOARD_DIR` is unset or points outside a Git checkout, the runner finishes the matrix and then exits with status `2` without publishing. Keep publishing disabled until you have confirmed that the runner saves results locally.

## Automatic GPU recovery

The runner checks both `nvidia-smi` and PyTorch CUDA inside the container. If NVML or CUDA fails in an idle, dedicated container, it restarts the container once and checks again. An existing service or offline benchmark prevents the restart. Set `AUTO_RESTART_CONTAINER=0` to disable automatic recovery.

## Distribute the toolkit as an archive

Use a tar archive if the recipient cannot access the repository.

```bash
./build_package.sh [output path]
```

The package includes the files needed for the offline dashboard, including `tests/` and `sync_scripts.sh`. It excludes `benchmark.env`, credentials, caches, results, and legacy online scripts. It also includes a SHA-256 checksum file. The output defaults to `/tmp`. Keep the archive outside the dashboard checkout to avoid blocking publication.

Recipients should unpack the archive into the root of their vLLM-GR checkout, create `benchmark.env`, run `preflight.sh` successfully, and then install the cron job.

## Known limitations

- The summary records the measured source revision in `source.git_sha`. It omits the toolkit revision, so the published results cannot identify the version of `generate_summary.py` that produced them.
- `generate_summary.py:317-322` always queries GPU 0 regardless of `GPU_INDEX`. It also hardcodes `"hardware": "L20"` and `count: 1` in the payload.
- `tracked_clean` defaults to `True` in `generate_summary.py:289`. The runner relies on the default without checking whether the worktree is clean.
- The result directories have no retention policy. Each daily matrix takes about 105 MB, mostly from the source snapshot written by `prepare_native_source.py`.

## Model Runner V2 daily collection

The daily default is `MODEL_RUNNERS=v2`. Set `MODEL_RUNNERS=v1` to measure with
Model Runner V1. Both runners use the persistent Beam Search pipeline selected
by `--beam-api v1`. Current main measures `beam_search` in `compact` mode.
For a run pinned with `SOURCE_SHA`, the toolkit uses `beam_search_v1` when that
entry point exists and checks the actual Worker runner class before measuring.
The results record the method and output mode. The dashboard uses the pipeline
and Model Runner to place each result on its historical line.

V2 captures the full cold batch and the warm batch's uncached suffix.
Prefix caching reuses complete KV blocks and leaves at least one token for
logits. With 64-token KV blocks and block-aligned prompts, batch sizes 1, 2,
and 4 use warm capture sizes of 64, 128, and 256 tokens respectively. The customer row captures the full `4 × 4096 = 16384`
tokens and returns up to 1000 sequences per request, with per-parent candidates
capped at 256. The results include the configured capture sizes, Prefill KV
bound, and graph counters for replay and fallback.
Formal E2E miss/hit is sampled before stage instrumentation. The separate
Worker process uses the same scenario arguments, including batch and dynamic
beam, and rounds its request count up to a whole batch. Stage or Worker
diagnostic failures leave the formal E2E available. The dashboard opens on V2
and provides a runner picker for V1 history.

To validate both the single-request and customer workloads on either side of
the rename, set `SOURCE_SHA` to each commit in turn and run locally:

```bash
MODEL_RUNNERS=v2 SCENARIO_SPECS=128:1024:1,1024:4096:4:customer \
  NUM_PROMPTS=8 WARMUP_REQUESTS=4 DIAGNOSTIC_PROMPTS=4 WORKER_DIAGNOSTIC_PROMPTS=4 \
  RUN_TAG=beam-api-check PUSH_DASHBOARD=0 ./daily_runner.sh
```

`CONTAINER_SCRIPT_DIR` can point at an isolated toolkit copy visible inside
the container for validation; by default it is
`$CONTAINER_PROJECT_DIR/tools/daily_benchmark`.

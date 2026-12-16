# Run the Ascend NPU V2 dashboard

Use [the NPU V2 runner](npu_v2_daily_runner.sh) to collect results for
[the NPU V2 page](../../docs/npu-vllm-gr-v2.md). V2 refers to the `raw.v2`
paired E2E cache miss/hit protocol. ModelRunner V2 is a separate runtime setting.

## Smoke-test in disposable clones

1. Use separate disposable Git clones for `PROJECT_DIR` and `DASHBOARD_DIR`.
   The runner expects a `.git` directory in both. Configure `CONTAINER_NAME`
   and `CONTAINER_WORKDIR` for a prepared Ascend container with the project
   clone mounted. Set `MODEL_PATH`, `CATALOG` and `PROMPT` for that layout.
   The catalog must be visible at the configured path on the host and in the
   container. Check the device allocation and visibility before running. The
   reference script defaults to `NPU_DEVICE_ID=7` and sets device visibility
   inside the container when the value is nonempty. If a scheduler provides
   visibility, preserve its allocation in the benchmark process.
2. Fetch the intended vLLM-GR revision explicitly and verify that the
   container imports it. Use `SKIP_PULL=1` after preparing both clones.
   The default checkout and pull steps only warn on failure and can leave
   stale code in place.
3. With those settings exported, run one scenario from the dashboard clone.
   Ascend scenario order is `batch:beam:input`. Leave the matrix unset only
   when you intend to run all 30 defaults.

   ```bash
   SKIP_PULL=1 PUSH_DASHBOARD=0 SCENARIO_SPECS=1:128:1024 \
     NUM_PROMPTS=4 WARMUP_REQUESTS=4 DIAGNOSTIC_PROMPTS=2 \
     ./tools/daily_benchmark/npu_v2_daily_runner.sh
   ```

`PUSH_DASHBOARD=0` skips the commit and push. The runner still copies its
driver into the project clone, archives results in `runs/vllm-gr-npu-v2/`,
and updates `docs/npu-vllm-gr-v2.md` and `docs/npu-vllm-gr-v2-data.json`
in the dashboard clone. Keep these smoke outputs separate from production.
Check that the archived result contains the expected `source.git_sha`,
`raw.v2` miss/hit samples, and the requested scenario.

## Check Ascend V2 stage and graph telemetry

The daily runner puts the mounted checkout first on `PYTHONPATH` and runs
EngineCore in-process so the diagnostic hooks observe `AscendBeamExecution`.
Check the worker class in `native_model_runner_classes` on the target host.

For the four-prompt smoke run above, inspect the new raw JSON before
publishing. Expect the following results.

- `diagnostic.num_prompts` counts logical batch pairs and should be 2.
  Both `diagnostic.miss` and `diagnostic.hit` should contain two positive
  `prefill_ms` and `decode_ms` values. The diagnostic pass runs separately
  from the official E2E calls. The hit label refers to the repeated call.
- `npu_beam_graph.scope` should be `canonical` and `verified` should be
  true. Each worker should show 16 full Decode dispatches, zero fallbacks
  and no missing shapes. Four batches each make two calls, each with two
  Decode stages. Warmup and diagnostics are outside the counter interval.
- A missing counter or failed timing probe leaves the official E2E data
  intact. Look for `unavailable` in `npu_beam_graph` or `diagnostic` and
  check the runner warnings. An eager run skips the Decode graph check.
  A verified Decode graph makes no claim about Prefill graph replay.

Run `python -m pytest tests/test_run_offline_benchmark_npu.py tests/test_npu_v2_dashboard.py`
in the dashboard checkout for the host-side regression tests. These use
simulated events and RPC reports. Device timing still needs a real Ascend run.

## Adapt hardware labels and publish

For hardware other than 910B1, update the archive and source paths in
`tools/daily_benchmark/npu_v2_daily_runner.sh`, the shared payload device in
`scripts/build_npu_dashboard.py`, the generated page description in
`scripts/build_npu_v2_dashboard.py`, and the labels in
`docs/javascripts/npu-v2-dashboard.js`. Verify the rendered device name and
make sure the builder reads the matching archive path.

The runner calls `scripts/build_npu_v2_dashboard.py` on the host. Publish both
generated `docs/npu-vllm-gr-v2*` snapshots with the corresponding archive.
The [Pages workflow](../../.github/workflows/benchmark-dashboard.yml)
deploys those committed NPU snapshots and separately rebuilds the GPU data.
Follow the [deployment and local preview guide](../../README.md#deploy-your-own-copy)
to check the page before enabling scheduled publishing.

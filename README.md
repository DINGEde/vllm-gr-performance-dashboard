# AgentCache and vllm-gr benchmark artifacts

Compact benchmark artifacts used to build the AgentCache and vllm-gr dashboards.

Full benchmark result directories and raw service logs should stay on the runner hosts.

## View the dashboard locally

The generated Markdown dashboard lives under `docs/` and is meant to be previewed with MkDocs:

```bash
pip install mkdocs==1.6.1
mkdocs serve
```

Then open the URL printed by MkDocs (usually `http://127.0.0.1:8000`).

Useful commands:

```bash
python scripts/build_benchmark_dashboard.py --source runs --output docs
python scripts/build_vllm_gr_dashboard.py --source runs --output docs
python scripts/build_sglang_vs_vllm_gr.py --source runs --output docs
mkdocs serve          # live preview
mkdocs build          # write static HTML into site/
mkdocs build --strict # fail on warnings
```

vllm-gr daily summaries are named `vllm-gr-summary.json` and follow
`schemas/vllm-gr-daily-summary.schema.json`. Synthetic and unqualified runs remain visible in the
vllm-gr page and can be excluded with the qualified-only production-trend filter.

sglang comparison results live in one merged `sglang-unconstrained-e2e.json` per date under
`runs/sglang/L20/<date>/` and carry `schema_version: "sglang-unconstrained-e2e.v1"`, with a
`scenarios` array of per-scenario `sglang.daily.v1` summaries. They cover the
unconstrained-beam E2E miss/hit metrics only (same base model weights, dataset sample and scenario
matrix as the vllm-gr daily runs; no trie/constraint mask) and are built with
`tools/sglang_benchmark/build_sglang_summary.py` from the runner's
`unconstrained-main.json` and `unconstrained-b8.json`. The runner sets
`SGLANG_ENABLE_BEAM_DECODE_GRAPH=1` so beam decode replays captured CUDA graphs.

The unconstrained vllm-gr side of the comparison lives in
`runs/vllm-gr-unconstrained/L20/<date>/vllm-gr-unconstrained-e2e.json` and carries
`schema_version: "vllm-gr.onerec.unconstrained.e2e.v1"`, with one entry per scenario holding
`metrics.e2e_ms.beam_miss` and `metrics.e2e_ms.beam_hit`. `scripts/build_sglang_vs_vllm_gr.py`
pairs both engines on (date, scenario key) and writes the `sglang VS vllm-gr` page
(`docs/sglang-vs-vllm-gr.md`, `docs/sglang-vs-vllm-gr-data.json`): a per-statistic mean Δ% summary
and the full percentile comparison of the shared scenarios. The comparison data stays out of the
vllm-gr GPU page payload, Model Runner picker, run history and stage diagnostics.

## Deploy your own copy

This repository is two halves, and they are deployed separately:

| Half | What it is | Where it is documented |
|---|---|---|
| **Rendering** | The MkDocs site, the builders, and the GitHub Actions job that publishes it | this file |
| **Data production** | The offline benchmark that produces the results displayed on the site | [CUDA GPU guide](tools/daily_benchmark/README.md) and [Ascend NPU V2 guide](tools/daily_benchmark/npu-v2.md) |

You can deploy the site against the existing published data first, and add your own producer later.

### 1. Fork or clone

Fork the repository (or clone it and push it to a repository you control). You need push access to
the repository, because the site is published from it.

### 2. Set the site identity

Edit `mkdocs.yml`:

```yaml
site_name: <your dashboard name>
site_description: <one line about what it shows>
```

### 3. Turn on GitHub Pages

In the repository: **Settings → Pages → Build and deployment → Source → GitHub Actions**.

This is not optional and is easy to miss. The workflow publishes with `actions/deploy-pages`, which
fails unless Pages is set to be deployed by Actions rather than from a branch.

### 4. Push to `main`

The workflow runs on pushes to `main` that touch `runs/**`, `schemas/**`, `scripts/**`, `docs/**`,
`mkdocs.yml`, or the workflow itself. Editing only the root `README.md` or `tools/**` does not
trigger a deploy.

It then rebuilds the dashboard data from `runs/`, runs `mkdocs build --strict`, and deploys. The
committed `docs/vllm-gr.md` and `docs/vllm-gr-dashboard-data.json` are snapshots; **the live site
uses the copies CI regenerates from `runs/`.**

The Ascend runner builds the NPU V2 Markdown and JSON snapshots on the runner host.
Pages deploys the committed snapshots. See [NPU V2 publication](tools/daily_benchmark/npu-v2.md#adapt-hardware-labels-and-publish).

### Pin the same tool versions as CI

The workflow pins Python 3.11 and `mkdocs==1.6.1`. Match them locally if you want a local
`mkdocs build --strict` to mean the same thing as a green CI run — a newer MkDocs can turn a new
warning into a failure, and `--strict` promotes warnings to errors.

### Do not rename the pages

`docs/javascripts/vllm-gr-dashboard.js` resolves its data with
`new URL("../vllm-gr-dashboard-data.json", window.location.href)` — a **relative** path that assumes
the page is exactly one level deep. `docs/javascripts/dashboard.js` fetches `dashboard-data.json`
from the same directory. Renaming or moving pages in `mkdocs.yml`'s `nav`, or nesting one deeper,
breaks the fetch with a 404 that shows up only at runtime, not at build time.

### Running on different hardware or a different timeline

For a CUDA deployment, first set the runner's host options and make sure the
generated summary identifies the device you actually measured.
See [CUDA host and summary settings](tools/daily_benchmark/README.md#settings-to-review-on-a-different-host).
Then adapt the GPU page and its data selection.

| Location | What to check |
|---|---|
| `scripts/build_vllm_gr_dashboard.py` | Replace the L20 labels in the payload and page intro. Set `DISPLAY_START_DATE` for the history you want to include. |
| `docs/javascripts/vllm-gr-dashboard.js` | Use the correct device labels in the chart and run details. Set `PERSISTENT_BEAM_TREND_START_DATE` for the persistent Beam Search trend. It filters chart points even after the Python builder includes them. |
| `dashboard_release()` in the Python builder and `isVllm034()` in the JavaScript | Both currently identify the vLLM 0.34 series using the hardware label `L20` and the recorded runtime version. Update both predicates for your hardware and release series. Otherwise an H20 or H100 vLLM 0.34 result is classified as historical. |
| `scripts/benchmark_dashboard_schema.py` | Review `CANONICAL_L20_HARDWARE` and `NPU_MACHINE_TO_HARDWARE` if you also use the site-wide hardware filter. |

Smoke-test one workload and verify the archived hardware and runtime fields,
the release series and the earliest expected date in the rendered page.
For Ascend, use the [NPU V2 hardware and publication guide](tools/daily_benchmark/npu-v2.md).

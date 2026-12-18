(function () {
  // ------------------------------------------------------ device toggle ----
  // Three-button dashboard switch injected on the NPU page only (this page is
  // the former "v2" dashboard, now the canonical NPU page). The GPU page
  // renders the same three-button toggle from npu-dashboard.js, and the sglang
  // vs vllm-gr page renders it from sglang-vs-vllm-gr.js, so the dashboards
  // never overwrite one another. The legacy NPU page is hidden from navigation.
  function siblingPageUrl(name) {
    const path = window.location.pathname;
    if (/\/[^/]*\.html$/i.test(path)) return name + ".html";
    return "../" + name + "/";
  }

  function injectDeviceToggle() {
    const root = document.getElementById("npu-v2-dashboard");
    if (!root) return false;
    const buttons = [
      ["gpu", "vllm-gr", "GPU"],
      ["npu", "npu-vllm-gr-v2", "NPU"],
      ["sglang", "sglang-vs-vllm-gr", "sglang"],
    ].map(
      ([device, page, label]) =>
        `<button type="button" class="npu-device-btn${device === "npu" ? " is-active" : ""}" data-page="${page}">${label}</button>`
    ).join("");
    root.insertAdjacentHTML(
      "afterbegin",
      `<div class="npu-device-toggle" role="group" aria-label="Dashboard">${buttons}</div>`
    );
    root.querySelectorAll(".npu-device-btn").forEach((button) => {
      button.addEventListener("click", () => {
        window.location.href = siblingPageUrl(button.getAttribute("data-page"));
      });
    });
    return true;
  }

  // ------------------------------------------------------------ helpers ----
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function number(value) {
    return typeof value === "number" && Number.isFinite(value) ? value : null;
  }

  function fmt(value, digits) {
    const numeric = number(value);
    if (numeric === null) return "N/A";
    if (digits !== undefined) return numeric.toFixed(digits);
    if (Math.abs(numeric) >= 1000) return numeric.toFixed(0);
    if (Math.abs(numeric) >= 100) return numeric.toFixed(1);
    if (Math.abs(numeric) >= 10) return numeric.toFixed(2);
    return numeric.toFixed(3);
  }

  function kpi(label, value, suffix, hint) {
    return `<div class="vgr-kpi"><p>${escapeHtml(label)}</p><strong>${escapeHtml(value)}${suffix ? ` <small>${escapeHtml(suffix)}</small>` : ""}</strong>${hint ? `<span>${escapeHtml(hint)}</span>` : ""}</div>`;
  }

  function rawDistribution(run, measurement, name) {
    const source =
      measurement === "canonical"
        ? run.distributions
        : run.diagnostic_distributions;
    return source?.[name] || {};
  }

  function cachedDistributions(run, measurement, name) {
    const state = name.endsWith("_hit") ? "hit" : "miss";
    if (!cacheStates(run, measurement !== "canonical").includes(state)) return {};
    return rawDistribution(run, measurement, name);
  }

  function latencyText(value) {
    return number(value) === null ? "NA" : `${fmt(value)} ms`;
  }

  // A measurement or sampling version change starts a new line.
  function measurementVersion(run, metric) {
    const version = run.pipeline_version || "unversioned";
    return metric.measurement === "diagnostic"
      ? `${version}@${run.diagnostic_version || "legacy-events"}`
      : version;
  }

  // The raw.v2 suffixes identify the two calls. Verify each pass separately
  // before treating the second call as a prefix-cache hit.
  const CACHE_STATES = ["miss", "hit"];
  const CACHE_LABELS = { miss: "MISS", hit: "HIT" };
  const CALL_LABELS = { miss: "First", hit: "Repeat" };
  const MISS_ONLY = ["miss"];
  const UNVERIFIED = [];

  function cacheStates(run, diagnostic = false) {
    const info = diagnostic ? run.diagnostic_prefix_cache : run.prefix_cache;
    if (info?.scope !== (diagnostic ? "diagnostic" : "canonical")
        || !Number.isInteger(info.pairs) || info.pairs <= 0 || info.observed_pairs !== info.pairs
        || !(info.tokens_per_side > 0) || info.first_cached_tokens !== 0) return UNVERIFIED;
    if (info.status === "verified" && info.verified === true && info.verified_pairs === info.pairs
        && info.repeat_cached_tokens > 0 && info.repeat_cached_tokens < info.tokens_per_side) return CACHE_STATES;
    if (["no_reusable_block", "control_zero"].includes(info.status)
        && info.repeat_cached_tokens === 0) return MISS_ONLY;
    return UNVERIFIED;
  }

  function cacheStatus(run, diagnostic = false) {
    const info = diagnostic ? run.diagnostic_prefix_cache : run.prefix_cache;
    const label = diagnostic ? "Diagnostic cache · per request" : "E2E cache · per batch";
    if (!info || info.scope !== (diagnostic ? "diagnostic" : "canonical")) return label + " · N/A";
    const count = info.pairs ? ` · ${info.verified_pairs}/${info.pairs} pairs` : "";
    const states = cacheStates(run, diagnostic);
    if (states === MISS_ONLY) {
      const reason = info.status === "control_zero" ? "reset control · zero reuse" : "no reusable KV block";
      return label + " · " + reason + " · 0% reuse · HIT NA";
    }
    if (info.status === "mismatch") return label + " · mismatch" + count;
    if (states === UNVERIFIED) return label + " · N/A" + count;
    const share = (100 * info.repeat_cached_tokens / info.tokens_per_side).toFixed(2);
    return label + " · verified" + count + ` · ${share}% repeat tokens reused`;
  }

  function cacheDetails(info) {
    if (!info) return null;
    const details = [info.detail];
    if (info.tokens_per_side > 0) {
      const percent = (100 * info.repeat_cached_tokens / info.tokens_per_side).toFixed(2);
      details.push(`${info.observed_pairs}/${info.pairs} pairs observed`,
        `first ${info.first_cached_tokens}/${info.tokens_per_side} tokens reused`,
        `repeat ${info.repeat_cached_tokens}/${info.tokens_per_side} tokens reused (${percent}%)`);
    }
    return details.filter(Boolean).join(" · ");
  }

  function graphStatus(run) {
    const graph = run.graph || {};
    if (run.config?.execution === "eager" || graph.scope === "disabled") return "Decode graph disabled";
    if (graph.unavailable) return "Decode graph · N/A";
    if (graph.scope !== "canonical" || !graph.workers?.length) {
      return graph.full_dispatches == null ? "Decode graph · N/A" : "Decode graph · unverified totals";
    }
    return graph.verified === true ? "Decode graph · verified" : "Decode graph · replay mismatch";
  }

  function prefillStatus(worker) {
    const p = worker?.prefill_replays;
    if (!p || ![p.TND, p.BSND, p.calls].every(n => Number.isInteger(n) && n >= 0)
        || !p.calls || p.TND + p.BSND > p.calls) return "N/A";
    return `TND ${p.TND} · BSND ${p.BSND} · ${p.calls} calls`;
  }

  function stageStatus(run) {
    if (run.diagnostic_requested === 0) return "Stage timing disabled";
    if (run.diagnostic_unavailable || run.diagnostic_distributions?.prefill_ms_miss?.mean == null
        || run.diagnostic_distributions?.decode_ms_miss?.mean == null) return "Stage timing · N/A";
    return run.diagnostic_batches == null ? "Stage timing available" : `Stage timing · ${run.diagnostic_batches} batch pairs`;
  }

  // ------------------------------------------------------------ latest -----
  function renderLatest(root, run) {
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No runs match the current filters.</div>';
      return;
    }
    const scenario = run.scenario || {};
    const config = run.config || {};
    const kpis = CORE_LATENCIES.map(([key, label, measurement]) => {
      const dist = cachedDistributions(run, measurement, key);
      const scope = measurement === "canonical" ? "offline batch" : "diagnostic sample";
      const hint = dist.mean == null ? "" : `P50 ${latencyText(dist.p50)} · P90 ${latencyText(dist.p90)} · ${scope}`;
      return kpi(`Avg ${latencyLabel(key, label)}`, dist.mean == null ? "NA" : fmt(dist.mean), dist.mean == null ? "" : "ms", hint);
    }).join("");
    const tags = [
      `<span>batch ${escapeHtml(scenario.batch_size ?? "?")}</span>`,
      `<span>beam ${escapeHtml(scenario.beam_width ?? "?")}</span>`,
      `<span>input ${escapeHtml(scenario.input_len ?? "?")} tokens</span>`,
      `<span>${escapeHtml(config.execution || "unknown")} requested</span>`,
      `<span>constraint ${escapeHtml(config.constraint_table_backend || "npu")}</span>`,
      `<span>${escapeHtml(graphStatus(run))}</span>`,
      run.graph?.workers?.length === 1 && config.runtime === "native-ascend"
        ? `<span>Prefill graph · ${escapeHtml(prefillStatus(run.graph.workers[0]))}</span>` : "",
      `<span>${escapeHtml(stageStatus(run))}</span>`,
      `<span>${escapeHtml(cacheStatus(run))}</span>`,
      `<span>${escapeHtml(cacheStatus(run, true))}</span>`,
      `<span>${escapeHtml(run.completed ?? 0)} passed / ${escapeHtml(run.failed ?? 0)} failed</span>`,
    ].join("");
    root.innerHTML = `
      <div class="vgr-hero-copy">
        <div class="vgr-hero-label"><span>${escapeHtml(run.date)} · Ascend 910B1 NPU</span></div>
        <h2>${escapeHtml(scenario.label || run.scenario_key)}</h2>
        <p>${escapeHtml(run.model)} · ${escapeHtml(run.pipeline_version || "unversioned")} · ${escapeHtml(run.measurement_mode || "legacy")} measurement</p>
        <div class="vgr-tags">${tags}</div>
      </div>
      <div class="vgr-kpi-grid">${kpis}</div>
    `;
  }

  // ------------------------------------------------------ config -----------
  function renderConfig(root, run) {
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No run selected.</div>';
      return;
    }
    const scenario = run.scenario || {};
    const config = run.config || {};
    const graph = run.graph || {};
    const rows = [
      ["Device", "Ascend 910B1 NPU"],
      ["Runtime", config.runtime],
      ["GR revision", run.source_meta?.git_sha],
      ["Model runner", config.runner_classes?.join(", ")],
      ["Visible NPU ID", config.device_id],
      ["Package versions", Object.entries(config.versions || {}).map(([k,v]) => k + " " + v).join(", ")],
      ["KV block size (tokens)", config.block_size],
      ["Requested execution", config.execution],
      ["Constraint table backend", config.constraint_table_backend],
      ["Pipeline version", run.pipeline_version],
      ["Measurement mode", run.measurement_mode],
      ["Model", config.model || run.model],
      ["Catalog", config.catalog],
      ["Prompt", config.prompt],
      ["Batch size", scenario.batch_size ?? config.batch_size],
      ["Beam width", scenario.beam_width],
      ["Input length", `${scenario.input_len} tokens`],
      ["Generated steps", config.generated_steps],
      ["Max tokens", config.max_tokens],
      ["Max model len", config.max_model_len],
      ["Memory utilization", config.gpu_memory_utilization],
      ["Single request", config.single_request],
      ["Measured requests / warmup batch pairs", `${run.num_prompts} / ${run.warmup_requests}`],
      ["Completed / failed", `${run.completed} / ${run.failed}`],
      ["Aggregate output tokens", run.aggregate_output_tokens],
      ["Cumulative first-call time", run.duration_seconds != null ? `${fmt(run.duration_seconds)} s` : null],
      ["Prefix reuse · E2E", cacheStatus(run)],
      ["Engine counters", cacheDetails(run.prefix_cache)],
      ["Prefix reuse · stage timing", cacheStatus(run, true)],
      ["Prefill scheduling", cacheDetails(run.diagnostic_prefix_cache)],
      ["Stage timing", stageStatus(run)],
      ["Stage timing details", run.diagnostic_unavailable || run.diagnostic_version],
      ["Beam decode graph", graphStatus(run)],
      ["Graph counters unavailable", graph.unavailable],
      ["Captured shapes · worker 0", (graph.captured_shapes || []).map((shape) => `${shape[0]}x${shape[1]}`).join(", ") || "N/A"],
      ...(graph.workers || []).map((worker, rank) => [
        `Measured Decode · worker ${rank}`,
        `${worker.full_dispatches}/${worker.expected} replays · ${worker.fallbacks} fallbacks` +
          (worker.missing_shapes?.length ? ` · missing ${worker.missing_shapes.map((s) => s.join("x")).join(", ")}` : ""),
      ]),
      ...(graph.workers || []).map((worker, rank) => [
        `Measured Prefill · worker ${rank}`, prefillStatus(worker),
      ]),
      ["Legacy full dispatches", graph.scope ? null : graph.full_dispatches],
      ["Legacy fallbacks", graph.scope ? null : graph.fallbacks],
      ["Started / finished", config.started_at && config.finished_at ? `${config.started_at} → ${config.finished_at}` : null],
      ["Result file", run.source],
    ].filter(([, value]) => value !== undefined && value !== null && value !== "");
    root.innerHTML = `<dl class="vgr-config-grid">${rows.map(([label, value]) => `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value)}</dd></div>`).join("")}</dl>`;
  }

  // ------------------------------------------------ miss/hit breakdown ------
  const MISS_HIT_ROWS = [
    ["Prefill device span", "prefill_ms_miss", "prefill_ms_hit", "stage"],
    ["Prefill NPU compute", "prefill_gpu_compute_ms_miss", "prefill_gpu_compute_ms_hit", "npu-compute"],
    ["Prefill device wait", "prefill_device_idle_ms_miss", "prefill_device_idle_ms_hit", "npu-wait"],
    ["Decode device span", "decode_ms_miss", "decode_ms_hit", "stage"],
    ["Decode NPU compute", "decode_gpu_compute_ms_miss", "decode_gpu_compute_ms_hit", "npu-compute"],
    ["Decode device wait", "decode_device_idle_ms_miss", "decode_device_idle_ms_hit", "npu-wait"],
    ["Prefill sample return", "prefill_output_consumed_ms_miss", "prefill_output_consumed_ms_hit", "diagnostic"],
    ["Host overhead", "host_overhead_ms_miss", "host_overhead_ms_hit", "diagnostic"],
  ];

  function renderMissHitBreakdown(root, run, percentile) {
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No run selected.</div>';
      return;
    }
    const latency = run.diagnostic_distributions || {};
    const hasBreakdown = ["prefill_gpu_compute_ms_miss", "decode_gpu_compute_ms_hit"].some((key) => latency[key]);
    if (!hasBreakdown) {
      root.innerHTML = '<div class="vgr-empty">No NPU-compute breakdown was collected for this run. Select a run with the diagnostic stage sample for the full split.</div>';
      return;
    }
    const labels = CACHE_LABELS;
    const cell = (key) => {
      const value = number(cachedDistributions(run, "diagnostic", key)[percentile]);
      return value === null ? '<span class="vgr-na">NA</span>' : `${escapeHtml(fmt(value))} <small>ms</small>`;
    };
    root.innerHTML = `
      <div class="vgr-breakdown-wrap">
        <table class="vgr-breakdown-table">
          <thead><tr><th scope="col">Metric</th><th scope="col">${labels.miss}</th><th scope="col">${labels.hit}</th></tr></thead>
          <tbody>${MISS_HIT_ROWS.map(([label, missKey, hitKey, kind]) => `
            <tr class="is-${escapeHtml(kind)}"><th scope="row">${escapeHtml(label)}<small>${escapeHtml(kind)}</small></th><td>${cell(missKey)}</td><td>${cell(hitKey)}</td></tr>
          `).join("")}</tbody>
        </table>
      </div>
      <p class="vgr-breakdown-note">${escapeHtml(percentile.toUpperCase())} · diagnostic sample only · ${escapeHtml(run.date)} · device wait = device span − measured NPU compute</p>
    `;
  }

  // ------------------------------------------------------ trend chart ------
  function yDomain(values) {
    if (!values.length) return { min: 0, max: 1 };
    let min = Math.min(...values);
    let max = Math.max(...values);
    if (min === max) {
      const pad = Math.abs(min) * 0.15 || 1;
      min = Math.max(0, min - pad);
      max += pad;
    } else {
      const pad = (max - min) * 0.12;
      min = Math.max(0, min - pad);
      max += pad;
    }
    return { min, max };
  }

  // Plot older call-order measurements on the same axes, but never count
  // them as cache evidence or join them to the verified series.
  function trendSeries(runs, metric, percentile) {
    const result = [];
    const diagnostic = metric.measurement === "diagnostic";
    CACHE_STATES.forEach((state, seriesIndex) => {
      if (metric.cache_state && metric.cache_state !== state) return;
      const key = `${metric.key}_${state}`;
      const history = [];
      const points = [];
      for (const run of runs) {
        // Only runs predating cache telemetry use the raw first/repeat keys.
        // A measured zero-reuse repeat or mismatch must remain a gap.
        const legacy = (diagnostic ? run.diagnostic_prefix_cache : run.prefix_cache) == null;
        const dist = legacy ? rawDistribution(run, metric.measurement, key)
          : cachedDistributions(run, metric.measurement, key);
        const value = number(dist[percentile]);
        if (value !== null) (legacy ? history : points).push({ run, value });
      }
      if (history.length) {
        result.push({ label: `${CALL_LABELS[state]} (unverified)`, seriesIndex, style: "is-unverified", points: history });
      }
      if (points.length) {
        result.push({ label: CACHE_LABELS[state], seriesIndex, style: "is-verified", points });
      }
    });
    return result;
  }

  function lineChart(runs, metric, percentile, seriesPoints = trendSeries(runs, metric, percentile)) {
    const allValues = seriesPoints.flatMap((entry) => entry.points.map((point) => point.value));
    if (!allValues.length) return '<div class="vgr-empty">NA</div>';

    const width = 1040;
    const height = 360;
    const left = 72;
    const right = 28;
    const top = 28;
    const bottom = 88;
    const plotW = width - left - right;
    const plotH = height - top - bottom;
    const domain = yDomain(allValues);
    const mixedScenarios = new Set(runs.map((run) => run.scenario_key)).size > 1;
    const dates = [...new Set(runs.map((run) => run.date))].sort();
    const dateIndex = new Map(dates.map((value, index) => [value, index]));
    const x = (date) => {
      const index = dateIndex.get(date) || 0;
      return left + (dates.length === 1 ? plotW / 2 : (index / (dates.length - 1)) * plotW);
    };
    const labelStep = Math.max(1, Math.ceil(dates.length / Math.floor(plotW / 46)));
    const labelIndexes = dates.map((_, index) => index).filter((index) => index % labelStep === 0);
    const lastIndex = dates.length - 1;
    if (labelIndexes[labelIndexes.length - 1] !== lastIndex) {
      if (labelIndexes.length > 1 && lastIndex - labelIndexes[labelIndexes.length - 1] < labelStep) labelIndexes.pop();
      labelIndexes.push(lastIndex);
    }
    const labeledDates = new Set(labelIndexes.map((index) => dates[index]));
    const y = (value) => top + (1 - (value - domain.min) / (domain.max - domain.min)) * plotH;
    const grid = [];
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = domain.max - ((domain.max - domain.min) * tick) / 4;
      const yy = top + (plotH * tick) / 4;
      grid.push(`<line x1="${left}" y1="${yy}" x2="${width - right}" y2="${yy}" class="vgr-grid-line"/>`);
      grid.push(`<text x="${left - 12}" y="${yy + 4}" text-anchor="end" class="vgr-axis-label">${escapeHtml(fmt(value))}</text>`);
    }
    // Track each scenario independently, including in the all-scenarios view.
    const segments = seriesPoints.map(({ label, style, points, seriesIndex }) => {
      points.sort((a, b) => a.run.date.localeCompare(b.run.date));
      const last = new Map();
      return points.map((point) => {
        const previous = last.get(point.run.scenario_key);
        last.set(point.run.scenario_key, point);
        if (!previous || Date.parse(point.run.date) - Date.parse(previous.run.date) !== 86400000
            || measurementVersion(previous.run, metric) !== measurementVersion(point.run, metric)) return "";
        return `<line x1="${x(previous.run.date)}" y1="${y(previous.value)}" x2="${x(point.run.date)}" y2="${y(point.value)}" class="vgr-trend-line is-series-${seriesIndex} ${style}"><title>${label}</title></line>`;
      }).join("");
    }).join("");
    const marks = seriesPoints.map(({ label, style, points, seriesIndex }) => points.map((point) => {
      const xx = x(point.run.date);
      const yy = y(point.value);
      const title = `${point.run.date} · ${label} · ${fmt(point.value)} ${metric.unit} · ${point.run.scenario_key} · ${cacheStatus(point.run, metric.measurement === "diagnostic")} · ${measurementVersion(point.run, metric)} · ${point.run.source || ""}`;
      const marker = seriesIndex === 0
        ? `<circle cx="${xx}" cy="${yy}" r="6"><title>${escapeHtml(title)}</title></circle>`
        : `<rect x="${xx - 5.5}" y="${yy - 5.5}" width="11" height="11" transform="rotate(45 ${xx} ${yy})"><title>${escapeHtml(title)}</title></rect>`;
      const yOffset = seriesIndex === 0 ? -13 : 22;
      const valueLabel = !mixedScenarios && labeledDates.has(point.run.date)
        ? `<text x="${xx}" y="${yy + yOffset}" text-anchor="middle" class="vgr-value-label">${escapeHtml(fmt(point.value))}</text>`
        : "";
      return `<g class="vgr-point is-series-${seriesIndex} ${style}">${marker}${valueLabel}</g>`;
    }).join("")).join("");
    const xLabels = labelIndexes.map((index) => `<text x="${x(dates[index])}" y="${height - 58}" text-anchor="middle" class="vgr-axis-label">${escapeHtml(dates[index].slice(5))}</text>`).join("");
    const legend = seriesPoints.map(({ label, style, seriesIndex }, position) => `<g transform="translate(${left + position * 155}, ${height - 34})" class="vgr-series-legend is-series-${seriesIndex}"><line x1="0" y1="0" x2="24" y2="0" class="vgr-trend-line is-series-${seriesIndex} ${style}"/><text x="31" y="4" class="vgr-axis-label">${label}</text></g>`).join("");
    return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(metric.label)} ${escapeHtml(percentile)} daily trend"><text x="18" y="${top + plotH / 2}" transform="rotate(-90 18 ${top + plotH / 2})" text-anchor="middle" class="vgr-axis-title">${escapeHtml(metric.label)} (${escapeHtml(metric.unit)})</text>${grid.join("")}${segments}${marks}${xLabels}${legend}<text x="${left + plotW / 2}" y="${height - 4}" text-anchor="middle" class="vgr-axis-title">Run date</text></svg>`;
  }

  function renderTrendGrid(root, runs, percentile, metrics) {
    root.innerHTML = metrics.map((meta) => {
      const base = meta.label.replace(/ (first|repeat|miss|hit)$/i, "");
      const label = meta.cache_state ? `${base} ${CACHE_LABELS[meta.cache_state]}` : base;
      const series = trendSeries(runs, meta, percentile);
      const verified = series.some((item) => item.style === "is-verified");
      const metric = { ...meta, label: base };
      return `
      <article class="vgr-trend-card">
        <div class="vgr-trend-card-head">
          <div><strong>${escapeHtml(label)}</strong>${verified ? "" : ' <span class="vgr-trend-na" title="No verified measurement">NA</span>'}</div>
          <span>${escapeHtml(metric.measurement || "canonical")} · ${escapeHtml(percentile.toUpperCase())}</span>
        </div>
        ${series.length ? `<div class="vgr-chart">${lineChart(runs, metric, percentile, series)}</div>` : ""}
      </article>
      `;
    }).join("");
  }

  // ------------------------------------------------------ latency profile --
  const CORE_LATENCIES = [
    ["e2e_ms", "E2E", "canonical"],
    ["prefill_ms", "Prefill", "stage"],
    ["decode_ms", "Decode", "stage"],
  ].flatMap(([base, label, measurement]) =>
    CACHE_STATES.map((state) => [`${base}_${state}`, label, measurement]));

  function latencyLabel(key, label) {
    const state = key.endsWith("_hit") ? "hit" : "miss";
    return `${label} ${CACHE_LABELS[state]}`;
  }

  const LATENCY_KEYS = [
    ...CORE_LATENCIES,
    ["prefill_gpu_compute_ms_miss", "Prefill NPU compute", "npu-compute"],
    ["decode_gpu_compute_ms_miss", "Decode NPU compute", "npu-compute"],
    ["prefill_device_idle_ms_miss", "Prefill device wait", "npu-wait"],
    ["decode_device_idle_ms_miss", "Decode device wait", "npu-wait"],
    ["prefill_output_consumed_ms_miss", "Prefill sample return", "diagnostic"],
    ["prefill_dispatch_ms_miss", "Prefill dispatch wait", "diagnostic"],
    ["prefill_cpu_lead_ms_miss", "Estimated CPU lead", "diagnostic"],
    ["host_overhead_ms_miss", "Host overhead", "diagnostic"],
  ];

  function renderLatencyGrid(root, run) {
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No run selected.</div>';
      return;
    }
    const stats = [["mean", "Mean"], ["p50", "P50"], ["p90", "P90"], ["p95", "P95"], ["p99", "P99"]];
    root.innerHTML = `<div class="vgr-latency-cards">${LATENCY_KEYS.map(([key, label, measurement]) => {
      const dist = cachedDistributions(run, measurement, key);
      if (dist.mean == null && measurement !== "canonical" && measurement !== "stage") return "";
      const values = dist.mean == null ? '<span class="vgr-na">NA</span>'
        : `<dl>${stats.map(([stat, name]) => `<dt>${name}</dt><dd>${latencyText(dist[stat])}</dd>`).join("")}</dl>`;
      return `<article class="vgr-latency-card"><div><strong>${escapeHtml(latencyLabel(key, label))}</strong><small>${escapeHtml(measurement)}</small></div>${values}</article>`;
    }).join("")}</div>`;
  }

  // ------------------------------------------------------ beam execution ---
  function renderBeamProfile(root, run) {
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No run selected.</div>';
      return;
    }
    const latency = run.diagnostic_distributions || {};
    if (!latency.prefill_ms_miss || !latency.decode_ms_miss) {
      root.innerHTML = '<div class="vgr-empty">E2E only: no stage breakdown was collected for this run.</div>';
      return;
    }
    const labels = CACHE_LABELS;
    root.innerHTML = `<div class="vgr-beam-profile-grid">${CACHE_STATES.map((state) => {
      const label = `${labels[state]} average`;
      const prefill = cachedDistributions(run, "diagnostic", `prefill_ms_${state}`).mean;
      const decode = cachedDistributions(run, "diagnostic", `decode_ms_${state}`).mean;
      const e2e = cachedDistributions(run, "diagnostic", `e2e_ms_${state}`).mean;
      if ([prefill, decode, e2e].some((value) => number(value) === null)) {
        return `<article class="vgr-profile-card"><div class="vgr-profile-title"><strong>${label}</strong><span>NA</span></div></article>`;
      }
      const parts = [["Avg Prefill", prefill, "is-prefill"], ["Avg Decode", decode, "is-decode"]];
      const total = parts.reduce((sum, part) => sum + (number(part[1]) || 0), 0);
      const segments = parts.map(([partLabel, value, className]) => `<span class="${className}" style="width:${total ? 100 * value / total : 0}%" title="${escapeHtml(partLabel)}: ${fmt(value)} ms"></span>`).join("");
      return `<article class="vgr-profile-card"><div class="vgr-profile-title"><strong>${escapeHtml(label)}</strong><span>${fmt(e2e)} ms Avg E2E</span></div><div class="vgr-stack-bar">${segments}</div><div class="vgr-profile-legend">${parts.map(([partLabel, value, className]) => `<span><i class="${className}"></i>${escapeHtml(partLabel)} <strong>${fmt(value)} ms</strong></span>`).join("")}</div></article>`;
    }).join("")}</div>`;
  }

  // ------------------------------------------------ stage execution --------
  // Additive decomposition of the diagnostic sample: prefill + decode + host
  // overhead closes to E2E, and each device span splits into NPU compute plus
  // device wait. The device spans are a hardware-unvalidated first draft of
  // torch.npu.Event timing, so this figure is indicative rather than calibrated.
  const STAGE_E2E_KEY = { miss: "e2e_ms_miss", hit: "e2e_ms_hit" };
  const STAGE_SEGMENTS = [
    ["prefill-gpu", "Prefill NPU compute", "prefill_gpu_compute_ms"],
    ["prefill-idle", "Prefill device idle", "prefill_device_idle_ms"],
    ["decode-gpu", "Decode NPU compute", "decode_gpu_compute_ms"],
    ["decode-idle", "Decode device idle", "decode_device_idle_ms"],
    ["host", "Host overhead", "host_overhead_ms"],
  ];
  const STAGE_BASE_KEYS = [
    "prefill_ms", "prefill_gpu_compute_ms", "prefill_device_idle_ms",
    "decode_ms", "decode_gpu_compute_ms", "decode_device_idle_ms",
    "host_overhead_ms",
  ];
  // Host-side spans the timeline panels also draw; present on every raw.v2
  // diagnostic sample. stageComplete requires them so the panels never render
  // half a timeline.
  const STAGE_PANEL_KEYS = [
    "prefill_dispatch_ms", "prefill_cpu_lead_ms", "prefill_output_consumed_ms",
  ];
  const STAGE_ANCHOR_TEXT = {
    e2e_ms: [
      "request_started, the instrumented beam_search_v1 call start",
      "request_finished, end of the diagnostic call (Ascend V2 includes a final fence)",
      "instrumented call wall time including frontend dispatch, Prefill, Decode and terminal collection",
    ],
    prefill_dispatch_ms: [
      "beam_started, after the post-synchronize submit anchor",
      "prefill_worker_started, entry to the PREFILL execute",
      "host wall from submit to Prefill execution entry",
    ],
    prefill_cpu_lead_ms: [
      "first_decode_started, the first DECODE execute entry on the host clock",
      "prefill_gpu_ready = prefill_worker_started + prefill_ms",
      "how far the CPU advanced into first-Decode preparation before the NPU finished Prefill",
    ],
    prefill_output_consumed_ms: [
      "beam_started",
      "host return from PREFILL sample",
      "submit boundary through the output-producing Prefill sample; the NPU runner has no separate async output queue, so this marks the Prefill sample boundary",
    ],
    prefill_ms: [
      "prefill_stage_start_event",
      "prefill_end_event, after the output-producing PREFILL sample",
      "entry to the PREFILL execute → sample completion; excludes frontend dispatch",
    ],
    prefill_gpu_compute_ms: [
      "prefill_model_start_event + prefill_sample_pair[0]",
      "prefill_execute_end_event + prefill_sample_pair[1]",
      "execute and sample windows, including preparation and launch gaps within those windows",
    ],
    prefill_device_idle_ms: [
      "residual prefill_ms − prefill_gpu_compute_ms",
      "same, not an independent event",
      "unattributed time inside the Prefill span",
    ],
    decode_ms: [
      "decode_start_event, recorded at the first DECODE execute entry",
      "decode_end_event, after the last Decode sample",
      "entry to the first DECODE execute → last Decode sample completion; excludes Prefill by stream ordering",
    ],
    decode_gpu_compute_ms: [
      "start of each decode compute pair",
      "end of each such pair",
      "sum of per-stage execute + sample/beam-advance windows on the NPU",
    ],
    decode_device_idle_ms: [
      "residual decode_ms − decode_gpu_compute_ms",
      "same, not an independent event",
      "unattributed time inside the Decode span",
    ],
    host_overhead_ms: [
      "e2e − prefill − decode",
      "same, not an independent event",
      "frontend dispatch, EngineCore queueing, and terminal collection outside both device spans",
    ],
  };
  // Anchor-table rows in draw order: the container first, then host lanes, then
  // device lanes. The lane column tells the reader which clock each row lives on.
  const STAGE_ANCHOR_ROWS = [
    ["e2e_ms", "both"],
    ["prefill_dispatch_ms", "host"],
    ["prefill_cpu_lead_ms", "host"],
    ["prefill_output_consumed_ms", "host"],
    ["host_overhead_ms", "host"],
    ["prefill_ms", "device"],
    ["prefill_gpu_compute_ms", "device"],
    ["prefill_device_idle_ms", "device"],
    ["decode_ms", "device"],
    ["decode_gpu_compute_ms", "device"],
    ["decode_device_idle_ms", "device"],
  ];
  // (lane, row label, [bar spec]) where a bar spec is
  // (duration key, start endpoint, end endpoint, fill slot, projected?).
  const STAGE_LAYER_ROWS = [
    ["host", "dispatch", [["prefill_dispatch_ms", "dispatch_end", 0, "host", false]]],
    ["host", "look-ahead", [["prefill_cpu_lead_ms", "lead_start", "prefill", "host", false]]],
    ["host", "output", [["prefill_output_consumed_ms", "dispatch_end", "consumed", "host", false]]],
    ["host", "overhead", [
      ["host_overhead_head", "dispatch_end", 0, "host", true],
      ["host_overhead_tail", "decode", "overhead_tail", "host", true],
    ]],
    ["device", "prefill", [
      ["prefill_gpu_compute_ms", 0, "prefill_gpu_compute", "prefill-gpu", false],
      ["prefill_device_idle_ms", "prefill_gpu_compute", "prefill", "prefill-idle", false],
    ]],
    ["device", "decode", [
      ["decode_gpu_compute_ms", "prefill", "decode_gpu_compute", "decode-gpu", false],
      ["decode_device_idle_ms", "decode_gpu_compute", "decode", "decode-idle", false],
    ]],
  ];
  // The head/tail split of host_overhead needs the offset of beam_started from
  // request_started, which is never instrumented, so the measured dispatch span
  // is substituted for the head and the remainder becomes the tail.
  const STAGE_BAR_ALIASES = {
    host_overhead_head: "head ≈dispatch",
    host_overhead_tail: "tail ≈wrap-up",
  };
  const STAGE_NOTES = {
    bandA: "The colored segments are event windows and residuals. The rows use the mean of a separate instrumented run.",
    sharedAxis: "The two device spans are shown consecutively for comparison. Gaps between spans fall into the wall-time residual. Host positions are estimates.",
    deviceIdle: "Pale segments represent time outside the recorded execution and sampling windows. They cannot establish NPU inactivity or its cause.",
    projected: "Semi-transparent bars approximate the split of the host residual using the dispatch duration. CPU lead assumes the host and device start together.",
  };
  const STAGE_GEOM = {
    width: 1040, labelW: 150, right: 26,
    bandATop: 52, bandARowH: 46, bandAGap: 34,
    rowH: 34, gap: 10, groupGap: 24, titleH: 30,
    barInlineMin: 46, inlineMin: 96, leaderMin: 10,
    residualLimit: 1e-6,
  };

  function stageMean(run, measurement, key) {
    return number(cachedDistributions(run, measurement, key).mean);
  }

  function stageComplete(run) {
    for (const state of cacheStates(run, true)) {
      if (stageMean(run, "diagnostic", STAGE_E2E_KEY[state]) === null) return false;
      for (const base of STAGE_BASE_KEYS) {
        if (stageMean(run, "diagnostic", `${base}_${state}`) === null) return false;
      }
      for (const base of STAGE_PANEL_KEYS) {
        if (stageMean(run, "diagnostic", `${base}_${state}`) === null) return false;
      }
    }
    return true;
  }

  function stageResidual(run) {
    let worst = 0;
    for (const state of cacheStates(run, true)) {
      const values = {};
      for (const base of STAGE_BASE_KEYS) {
        const value = stageMean(run, "diagnostic", `${base}_${state}`);
        if (value === null) return Infinity;
        values[base] = value;
      }
      const e2e = stageMean(run, "diagnostic", STAGE_E2E_KEY[state]);
      if (e2e === null) return Infinity;
      worst = Math.max(
        worst,
        Math.abs(values.prefill_ms - (values.prefill_gpu_compute_ms + values.prefill_device_idle_ms)),
        Math.abs(values.decode_ms - (values.decode_gpu_compute_ms + values.decode_device_idle_ms)),
        Math.abs(e2e - (values.prefill_ms + values.decode_ms + values.host_overhead_ms)),
      );
    }
    return worst;
  }

  function stageFrame(run) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const state of cacheStates(run, true)) {
      const dispatch = stageMean(run, "diagnostic", `prefill_dispatch_ms_${state}`);
      const prefill = stageMean(run, "diagnostic", `prefill_ms_${state}`);
      const decode = stageMean(run, "diagnostic", `decode_ms_${state}`);
      const overhead = stageMean(run, "diagnostic", `host_overhead_ms_${state}`);
      const e2e = stageMean(run, "diagnostic", STAGE_E2E_KEY[state]);
      lo = Math.min(lo, -dispatch);
      hi = Math.max(hi, prefill + decode + Math.max(overhead - dispatch, 0), e2e);
    }
    const scale = (STAGE_GEOM.width - STAGE_GEOM.labelW - STAGE_GEOM.right) / (hi - lo);
    // Aim for eight intervals, leaving room for the longest ms label; choose a
    // readable 1/2/5 step and build the ruler once for all three SVGs.
    const labelWidth = (`${Number(hi.toPrecision(12))} ms`.length * 7) + 24;
    const minimumStep = Math.max((hi - lo) / 8, Math.max(100, labelWidth) / scale);
    const magnitude = 10 ** Math.floor(Math.log10(minimumStep));
    const step = [1, 2, 5, 10].find((factor) => factor * magnitude >= minimumStep) * magnitude;
    const ticks = Array.from({ length: Math.floor(hi / step) + 1 }, (_, index) => Number((index * step).toPrecision(12)));
    return { lo, hi, scale, ticks, x: (value) => STAGE_GEOM.labelW + (value - lo) * scale };
  }

  function renderStageBandA(root, run, frame) {
    const geom = STAGE_GEOM;
    const states = cacheStates(run, true);
    const height = geom.bandATop + states.length * (geom.bandARowH + geom.bandAGap) + 30;
    const labels = CACHE_LABELS;
    const parts = [`<svg viewBox="0 0 ${geom.width} ${height}" role="img" aria-label="Diagnostic E2E decomposition for ${states.map((s) => labels[s]).join(" and ")}">`];
    for (const tick of frame.ticks) {
      parts.push(`<line x1="${frame.x(tick).toFixed(2)}" y1="${geom.bandATop - 14}" x2="${frame.x(tick).toFixed(2)}" y2="${height - 30}" class="vgr-grid-line"/>`);
      parts.push(`<text x="${frame.x(tick).toFixed(2)}" y="${geom.bandATop - 20}" text-anchor="end" class="vgr-axis-label">${tick} ms</text>`);
    }
    parts.push(`<line x1="${frame.x(0).toFixed(2)}" y1="${geom.bandATop - 14}" x2="${frame.x(0).toFixed(2)}" y2="${height - 30}" class="vgr-stage-zero"/>`);
    states.forEach((state, index) => {
      const y = geom.bandATop + index * (geom.bandARowH + geom.bandAGap);
      const e2e = stageMean(run, "diagnostic", STAGE_E2E_KEY[state]);
      parts.push(`<text x="0" y="${y + 18}" class="vgr-stage-strong">${labels[state].toUpperCase()}</text>`);
      parts.push(`<text x="0" y="${y + 36}" class="vgr-axis-label">E2E ${escapeHtml(fmt(e2e, 2))} ms</text>`);
      let cursor = frame.x(0);
      STAGE_SEGMENTS.forEach(([slot, label, base]) => {
        const value = stageMean(run, "diagnostic", `${base}_${state}`) || 0;
        const width = value * frame.scale;
        parts.push(`<g class="vgr-stage-fill-${slot}">`);
        parts.push(`<rect x="${cursor.toFixed(2)}" y="${y}" width="${Math.max(width, 0.6).toFixed(2)}" height="${geom.bandARowH}" rx="2"><title>${escapeHtml(`${label}: ${fmt(value)} ms`)}</title></rect>`);
        if (width >= 46) {
          parts.push(`<text x="${(cursor + width / 2).toFixed(2)}" y="${y + 21}" text-anchor="middle" class="vgr-stage-value">${escapeHtml(fmt(value, 2))}</text>`);
          parts.push(`<text x="${(cursor + width / 2).toFixed(2)}" y="${y + 36}" text-anchor="middle" class="vgr-stage-name">${escapeHtml(label.split(" ")[0])}</text>`);
        }
        parts.push("</g>");
        cursor += width;
      });
    });
    parts.push("</svg>");
    return parts.join("");
  }

  function stageEndpoints(run, state) {
    const value = (base) => stageMean(run, "diagnostic", `${base}_${state}`);
    const dispatch = value("prefill_dispatch_ms");
    const prefill = value("prefill_ms");
    const decode = value("decode_ms");
    const overhead = value("host_overhead_ms");
    const tail = Math.max(overhead - dispatch, 0);
    const prefillGpu = value("prefill_gpu_compute_ms");
    const decodeGpu = value("decode_gpu_compute_ms");
    return {
      ends: {
        dispatch_end: -dispatch,
        lead_start: prefill - value("prefill_cpu_lead_ms"),
        consumed: -dispatch + value("prefill_output_consumed_ms"),
        prefill_gpu_compute: prefillGpu,
        prefill,
        decode_gpu_compute: prefill + decodeGpu,
        decode: prefill + decode,
        overhead_tail: prefill + decode + tail,
      },
      durations: {
        prefill_dispatch_ms: dispatch,
        prefill_cpu_lead_ms: value("prefill_cpu_lead_ms"),
        prefill_output_consumed_ms: value("prefill_output_consumed_ms"),
        host_overhead_head: dispatch,
        host_overhead_tail: tail,
        prefill_gpu_compute_ms: prefillGpu,
        prefill_device_idle_ms: value("prefill_device_idle_ms"),
        decode_gpu_compute_ms: decodeGpu,
        decode_device_idle_ms: value("decode_device_idle_ms"),
      },
    };
  }

  function stageSpan(endpoints, start, end) {
    const resolve = (endpoint) => (typeof endpoint === "string" ? endpoints.ends[endpoint] : endpoint);
    const first = resolve(start);
    const second = resolve(end);
    return second < first ? [second, first] : [first, second];
  }

  // A row that hangs a leader label underneath needs extra room, or the label
  // lands on the next group header. The decision is taken over BOTH states so the
  // miss and hit panels keep identical row heights and stay comparable row by row.
  function stagePanelExtra(endpoints, scale) {
    const extra = {};
    STAGE_LAYER_ROWS.forEach(([, name, specs]) => {
      const thinnest = Math.min(...Object.keys(endpoints).map((state) => Math.min(...specs.map(([, start, end]) => {
        const [a, b] = stageSpan(endpoints[state], start, end);
        return (b - a) * scale;
      }))));
      extra[name] = thinnest < STAGE_GEOM.inlineMin ? 18 : 0;
    });
    return extra;
  }

  function renderStagePanel(run, state, frame) {
    const geom = STAGE_GEOM;
    const points = {};
    cacheStates(run, true).forEach((item) => { points[item] = stageEndpoints(run, item); });
    const endpoints = points[state];
    const extra = stagePanelExtra(points, frame.scale);
    const height = geom.titleH + geom.groupGap + 30
      + STAGE_LAYER_ROWS.reduce((sum, [, name]) => sum + geom.rowH + geom.gap + extra[name], 0);
    const plotW = geom.width - geom.labelW - geom.right;
    const label = CACHE_LABELS[state];
    const parts = [`<svg viewBox="0 0 ${geom.width} ${height}" role="img" aria-label="${label} host and device timeline on one shared axis">`];
    parts.push(`<rect x="${geom.labelW}" y="${geom.titleH - 16}" width="${plotW}" height="${height - geom.titleH - 2}" class="vgr-stage-panel" rx="4"/>`);
    parts.push(`<text x="0" y="${geom.titleH - 20}" class="vgr-stage-strong">${label.toUpperCase()}</text>`);
    for (const tick of frame.ticks) {
      parts.push(`<line x1="${frame.x(tick).toFixed(2)}" y1="${geom.titleH - 16}" x2="${frame.x(tick).toFixed(2)}" y2="${height - 20}" class="vgr-grid-line"/>`);
      parts.push(`<text x="${frame.x(tick).toFixed(2)}" y="${geom.titleH - 20}" text-anchor="end" class="vgr-axis-label">${tick} ms</text>`);
    }
    parts.push(`<line x1="${frame.x(0).toFixed(2)}" y1="${geom.titleH - 16}" x2="${frame.x(0).toFixed(2)}" y2="${height - 20}" class="vgr-stage-zero"/>`);
    parts.push(`<text x="${frame.x(0).toFixed(2)}" y="${height - 7}" text-anchor="middle" class="vgr-axis-label">PREFILL execute entry (0)</text>`);
    let y = geom.titleH;
    STAGE_LAYER_ROWS.forEach(([lane, name, specs]) => {
      if (name === "dispatch") {
        parts.push(`<text x="0" y="${y - 8}" class="vgr-stage-lane-group">HOST clock · perf_counter_ns</text>`);
      }
      if (lane === "device" && name === "prefill") {
        y += geom.groupGap;
        parts.push(`<text x="0" y="${y - 8}" class="vgr-stage-lane-group">DEVICE clock · single FIFO NPU stream</text>`);
      }
      parts.push(`<text x="0" y="${y + 21}" class="vgr-stage-lane">${escapeHtml(name)}</text>`);
      specs.forEach(([key, start, end, slot, projected]) => {
        const [a, b] = stageSpan(endpoints, start, end);
        const x0 = frame.x(a);
        const width = Math.max((b - a) * frame.scale, 1);
        const label = STAGE_BAR_ALIASES[key] || key;
        const caption = `${fmt(endpoints.durations[key], 2)} ms`;
        parts.push(`<g class="vgr-stage-fill-${slot}">`);
        parts.push(`<rect x="${x0.toFixed(2)}" y="${y}" width="${width.toFixed(2)}" height="${geom.rowH}" rx="2"${projected ? ' class="vgr-stage-projected"' : ""}><title>${escapeHtml(`${label} = ${caption}`)}</title></rect>`);
        if (width >= geom.inlineMin) {
          parts.push(`<text x="${(x0 + width / 2).toFixed(2)}" y="${y + 15}" text-anchor="middle" class="vgr-stage-name">${escapeHtml(label)}</text>`);
          parts.push(`<text x="${(x0 + width / 2).toFixed(2)}" y="${y + 28}" text-anchor="middle" class="vgr-stage-value">${escapeHtml(caption)}</text>`);
        }
        parts.push("</g>");
        if (width < geom.inlineMin) {
          parts.push(`<line x1="${(x0 + width / 2).toFixed(2)}" y1="${y + geom.rowH}" x2="${(x0 + width / 2).toFixed(2)}" y2="${y + geom.rowH + 6}" class="vgr-stage-leader"/>`);
          parts.push(`<text x="${(x0 + width / 2).toFixed(2)}" y="${y + geom.rowH + 16}" text-anchor="middle" class="vgr-stage-leader">${escapeHtml(`${label} ${caption}`)}</text>`);
        }
      });
      y += geom.rowH + geom.gap + extra[name];
    });
    parts.push("</svg>");
    return parts.join("");
  }

  function renderStageAnchorTable(root, run) {
    const labels = CACHE_LABELS;
    const rows = STAGE_ANCHOR_ROWS.map(([key, lane]) => {
      const [start, end, engine] = STAGE_ANCHOR_TEXT[key] || ["", "", ""];
      // Three decimals here, two on the bars: the table is the value of record,
      // while the inline label has to stay readable inside a 30 px segment.
      const cell = (state) => {
        const value = stageMean(run, "diagnostic", `${key}_${state}`);
        return value == null ? "NA" : escapeHtml(fmt(value, 3));
      };
      return `<tr><th scope="row"><code>${escapeHtml(key)}</code></th><td>${escapeHtml(lane)}</td><td>${cell("miss")}</td><td>${cell("hit")}</td><td><code>${escapeHtml(start)}</code></td><td><code>${escapeHtml(end)}</code></td><td>${escapeHtml(engine)}</td></tr>`;
    }).join("");
    return `
      <h3>Start and end anchors</h3>
      <div class="vgr-breakdown-wrap vgr-stage-anchors">
        <table class="vgr-breakdown-table">
          <thead><tr><th scope="col">Metric</th><th scope="col">Lane</th><th scope="col">${labels.miss} mean</th><th scope="col">${labels.hit} mean</th><th scope="col">Start anchor</th><th scope="col">End anchor</th><th scope="col">Engine-side semantics</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="vgr-breakdown-note">Means over the diagnostic sample. The two device spans and the wall-time residual sum to diagnostic E2E. Event windows have not been calibrated against a device profile.</p>
    `;
  }

  function renderStageFigure(root, run) {
    if (!root) return;
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No run selected.</div>';
      return;
    }
    const latency = run.diagnostic_distributions;
    if (!latency) {
      root.innerHTML = '<div class="vgr-empty">No diagnostic stage sample was recorded for this run, so the stage decomposition cannot be drawn.</div>';
      return;
    }
    const states = cacheStates(run, true);
    if (!states.length) {
      root.innerHTML = '<div class="vgr-empty">MISS / HIT · NA · diagnostic cache evidence unavailable</div>';
      return;
    }
    if (!stageComplete(run)) {
      root.innerHTML = '<div class="vgr-empty">This run does not instrument prefill, decode, host overhead, the three host-side spans and the NPU device split together, so the stage figure is not drawn.</div>';
      return;
    }
    const residual = stageResidual(run);
    if (!(residual < STAGE_GEOM.residualLimit)) {
      root.innerHTML = `<div class="vgr-empty">This run fails the additivity gate (residual ${escapeHtml(fmt(residual * 1000, 3))} us): prefill + decode + host overhead no longer closes to E2E, so the stage figure is not drawn.</div>`;
      return;
    }
    const frame = stageFrame(run);
    const legend = STAGE_SEGMENTS.map(([slot, label]) => `<span><i class="vgr-stage-fill-${slot}"></i>${escapeHtml(label)}</span>`).join("");
    root.innerHTML = `
      <div class="vgr-stage">
        <div class="vgr-profile-legend">${legend}</div>
        <div class="vgr-chart">${renderStageBandA(root, run, frame)}</div>
        <p class="vgr-breakdown-note">${escapeHtml(STAGE_NOTES.bandA)}</p>
        <div class="vgr-chart">${renderStagePanel(run, "miss", frame)}</div>
        ${states.includes("hit") ? `<div class="vgr-chart">${renderStagePanel(run, "hit", frame)}</div>`
          : '<p class="vgr-breakdown-note">HIT · NA</p>'}
        <p class="vgr-breakdown-note">${escapeHtml(STAGE_NOTES.sharedAxis)}</p>
        <p class="vgr-breakdown-note">${escapeHtml(STAGE_NOTES.deviceIdle)}</p>
        <p class="vgr-breakdown-note">${escapeHtml(STAGE_NOTES.projected)}</p>
        ${renderStageAnchorTable(root, run)}
      </div>
    `;
  }

  // ------------------------------------------------------ daily delivery ----
  function renderDailyChange(root, run) {
    if (!run) {
      root.innerHTML = '<div class="vgr-empty">No run selected.</div>';
      return;
    }
    const change = run.source_meta?.change_since_previous || {};
    const prs = Array.isArray(change.pull_requests) ? change.pull_requests : [];
    let html;
    if (prs.length) {
      html = prs.map((pr) => `<a class="vgr-pr-chip" href="${escapeHtml(pr.url)}" target="_blank" rel="noopener">PR #${escapeHtml(pr.number)} · ${escapeHtml(pr.title)}</a>`).join("");
    } else if (change.initial_baseline) {
      html = '<span class="vgr-muted">No earlier NPU v2 snapshot with git metadata yet; this run establishes the baseline.</span>';
      } else if (run.source_meta?.revision_source && !run.source_meta.change_since_previous) {
        html = '<span class="vgr-muted">Commit comparison unavailable for this installation.</span>';
      } else if (!run.source_meta) {
      html = '<span class="vgr-muted">This run predates git-metadata capture and has no merged-PR information.</span>';
    } else {
      html = '<span class="vgr-muted">No merged PR was detected for this daily snapshot.</span>';
    }
    root.innerHTML = `<div class="vgr-pr-list">${html}</div>`;
  }

  // ------------------------------------------------------ run history ------
  function renderRunHistory(root, runs, selectedId, onSelect) {
    if (!runs.length) {
      root.innerHTML = '<div class="vgr-empty">No runs match the current filters.</div>';
      return;
    }
    root.innerHTML = `<div class="vgr-run-list">${runs.slice().reverse().map((run) => {
      const active = run.runId === selectedId ? " is-active" : "";
      const labels = CACHE_LABELS;
      const results = CACHE_STATES.map((state) => {
        const mean = cachedDistributions(run, "canonical", `e2e_ms_${state}`).mean;
        return `<small>${labels[state]} · ${latencyText(mean)}</small>`;
      }).join("");
      return `<div class="vgr-run-row${active}"><button type="button" class="vgr-run-select" data-run-id="${escapeHtml(run.runId)}"><span class="vgr-run-date">${escapeHtml(run.date)}</span><span class="vgr-run-main"><strong>${escapeHtml(run.scenario.label || run.scenario_key)}</strong><small>${escapeHtml(run.model)} · ${escapeHtml(run.pipeline_version || "unversioned")} · Ascend 910B1 NPU</small></span><span class="vgr-run-result">${results}</span></button></div>`;
    }).join("")}</div>`;
    root.querySelectorAll(".vgr-run-select").forEach((button) => {
      button.addEventListener("click", () => onSelect(button.getAttribute("data-run-id")));
    });
  }

  // ------------------------------------------------------ init -------------
  function initDashboard(data) {
    const root = document.getElementById("npu-v2-dashboard");
    if (!root) return;
    const scenarioSelect = document.getElementById("npu-v2-scenario");
    if (!scenarioSelect) return; // empty state page: no controls, nothing to fill
    const percentileSelect = document.getElementById("npu-v2-percentile");
    const count = document.getElementById("npu-v2-count");
    const latest = document.getElementById("npu-v2-latest");
    const dailyChange = document.getElementById("npu-v2-daily-change");
    const missHitBreakdown = document.getElementById("npu-v2-miss-hit-breakdown");
    const coreTrendGrid = document.getElementById("npu-v2-core-trend-grid");
    const diagnosticTrendGrid = document.getElementById("npu-v2-diagnostic-trend-grid");
    const missHitTitle = document.getElementById("npu-v2-miss-hit-title");
    const coreTrendsTitle = document.getElementById("npu-v2-core-trends-title");
    const diagnosticTrendsTitle = document.getElementById("npu-v2-diagnostic-trends-title");
    const latencyGrid = document.getElementById("npu-v2-latency-grid");
    const beamProfile = document.getElementById("npu-v2-beam-profile");
    const stageFigure = document.getElementById("npu-v2-stage-figure");
    const config = document.getElementById("npu-v2-config");
    const history = document.getElementById("npu-v2-run-history");

    const runs = data.runs || [];
    const scenarioMeta = new Map((data.scenarios || []).map((item) => [item.key, item]));
    const coreMetrics = data.core_metrics || [];
    const diagnosticMetrics = data.diagnostic_metrics || [];
    const percentiles = data.percentiles || ["mean", "p50", "p90", "p95", "p99"];

    // Attach scenario metadata (label, batch/beam/input) to each run so
    // renderers read the same shape they would on the GPU dashboard.
    function decorate(run) {
      const meta = scenarioMeta.get(run.scenario_key) || {};
      run.scenario = {
        key: run.scenario_key,
        label: meta.label || run.scenario_key,
        batch_size: meta.batch_size,
        beam_width: meta.beam_width,
        input_len: meta.input_len,
      };
      run.runId = `${run.scenario_key}/${run.date}`;
      return run;
    }
    runs.forEach(decorate);

    let selectedId = runs.length ? runs[runs.length - 1].runId : null;

    window.setDashboardScenarioOptions(scenarioSelect, data.scenarios || [], (scenario) => scenario.batch_size ?? 1);
    const scenariosWithRuns = [...new Set(runs.map((run) => run.scenario_key))];
    if (scenariosWithRuns.length) scenarioSelect.value = scenariosWithRuns[scenariosWithRuns.length - 1];
    percentileSelect.innerHTML = percentiles.map((item) => `<option value="${escapeHtml(item)}">${escapeHtml(item.toUpperCase())}</option>`).join("");
    percentileSelect.value = "mean";

    function filteredRuns() {
      return runs.filter((run) => scenarioSelect.value === "all" || run.scenario_key === scenarioSelect.value);
    }

    function selectedRun(runsForScenario) {
      return runsForScenario.find((run) => run.runId === selectedId)
        || runsForScenario[runsForScenario.length - 1]
        || null;
    }

    function refresh() {
      const scenarioRuns = filteredRuns();
      const selected = selectedRun(scenarioRuns);
      if (selected) selectedId = selected.runId;
      const percentile = percentileSelect.value;
      const statLabel = percentile.toUpperCase();
      count.textContent = `${scenarioRuns.length} run${scenarioRuns.length === 1 ? "" : "s"} shown`;
      const labels = CACHE_LABELS;
      missHitTitle.textContent = `Prefill and Decode · ${labels.miss} / ${labels.hit} · ${statLabel}`;
      coreTrendsTitle.textContent = `${coreMetrics.length} core metric trends · ${statLabel}`;
      diagnosticTrendsTitle.textContent = `${diagnosticMetrics.length} compute and wait trends · ${statLabel}`;
      renderLatest(latest, selected);
      renderDailyChange(dailyChange, selected);
      renderConfig(config, selected);
      renderMissHitBreakdown(missHitBreakdown, selected, percentile);
      renderTrendGrid(coreTrendGrid, scenarioRuns, percentile, coreMetrics);
      renderTrendGrid(diagnosticTrendGrid, scenarioRuns, percentile, diagnosticMetrics);
      renderLatencyGrid(latencyGrid, selected);
      renderBeamProfile(beamProfile, selected);
      // Deliberately not passed `percentile`: the decomposition is additive for
      // means only.
      renderStageFigure(stageFigure, selected);
      renderRunHistory(history, scenarioRuns, selectedId, (runId) => {
        selectedId = runId;
        refresh();
      });
    }

    [scenarioSelect, percentileSelect].forEach((control) => control.addEventListener("change", refresh));
    refresh();
  }

  // ------------------------------------------------------ boot -------------
  async function boot() {
    const hasRoot = injectDeviceToggle();
    if (!hasRoot) return;
    const root = document.getElementById("npu-v2-dashboard");
    try {
      const embedded = document.getElementById("npu-v2-inline-data");
      if (embedded) {
        initDashboard(JSON.parse(embedded.textContent));
        return;
      }
      const url = new URL("../npu-vllm-gr-v2-data.json", window.location.href);
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) throw new Error(`Failed to load npu-vllm-gr-v2-data.json (${response.status})`);
      initDashboard(await response.json());
    } catch (error) {
      root.insertAdjacentHTML("afterbegin", `<div class="vgr-empty is-error">${escapeHtml(error.message)}</div>`);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();

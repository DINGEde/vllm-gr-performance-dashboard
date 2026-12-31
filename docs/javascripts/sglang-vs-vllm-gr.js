(function () {
  const METRIC_ORDER = ["miss", "hit"];
  const METRIC_LABELS = {
    miss: "E2E miss",
    hit: "E2E hit",
  };
  const DIMENSIONS = [
    { key: "beam", label: "Beam" },
    { key: "input", label: "Input" },
    { key: "batch", label: "Batch" },
  ];

  // --------------------------------------------------- dashboard toggle ----
  // Three-button dashboard switch rendered on this page too, so the sglang
  // page is always reachable from the GPU / NPU dashboards' own switch.
  function siblingPageUrl(name) {
    const path = window.location.pathname;
    if (/\/[^/]*\.html$/i.test(path)) return name + ".html";
    return "../" + name + "/";
  }

  function injectDashboardToggle() {
    const root = document.getElementById("sglang-vs-vllm-gr-dashboard");
    if (!root || root.querySelector(".npu-device-toggle")) return;
    const buttons = [
      ["gpu", "vllm-gr", "GPU"],
      ["npu", "npu-vllm-gr-v2", "NPU"],
      ["sglang", "sglang-vs-vllm-gr", "sglang"],
    ].map(
      ([key, page, label]) =>
        `<button type="button" class="npu-device-btn${key === "sglang" ? " is-active" : ""}" data-page="${page}">${label}</button>`
    ).join("");
    root.insertAdjacentHTML(
      "afterbegin",
      `<div class="npu-device-toggle" role="group" aria-label="Dashboard">${buttons}</div>`
    );
    root.querySelectorAll(".npu-device-btn").forEach((button) => {
      button.addEventListener("click", () => {
        const page = button.getAttribute("data-page");
        if (page === "sglang-vs-vllm-gr") return;
        window.location.href = siblingPageUrl(page);
      });
    });
  }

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

  function ms(value) {
    const numeric = number(value);
    return numeric === null ? "N/A" : numeric.toFixed(2);
  }

  function deltaCell(sglangValue, vllmgrValue) {
    const s = number(sglangValue);
    const v = number(vllmgrValue);
    if (s === null || v === null || s === 0) {
      return '<td class="vgr-delta-cell"><span class="vgr-na">N/A</span></td>';
    }
    const pct = ((v - s) / s) * 100;
    const cls = pct < 0 ? "is-faster" : pct > 0 ? "is-slower" : "";
    const sign = pct > 0 ? "+" : "";
    const title = `vllm-gr - sglang: ${(v - s).toFixed(2)} ms`;
    return `<td class="vgr-delta-cell ${cls}" title="${escapeHtml(title)}">${escapeHtml(sign + pct.toFixed(1) + "%")}</td>`;
  }

  function renderTable(root, scenarios, metrics, statistic, statisticLabel) {
    if (!root) return;
    if (!scenarios.length) {
      root.innerHTML = '<div class="vgr-empty">No values are available for this selection.</div>';
      return;
    }
    const columns = METRIC_ORDER.filter((metric) => metrics.includes(metric));
    const header = [`<th scope="col">Scenario</th>`]
      .concat(
        columns.flatMap((metric) => {
          const label = escapeHtml(METRIC_LABELS[metric] || metric);
          return [
            `<th scope="col">sglang ${label} (ms)</th>`,
            `<th scope="col">vllm-gr ${label} (ms)</th>`,
            `<th scope="col">Δ ${label}</th>`,
          ];
        })
      )
      .join("");
    const rows = scenarios.map((scenario) => {
      const cells = [`<th scope="row">${escapeHtml(scenario.key)}</th>`];
      for (const metric of columns) {
        const sglangValue = number(scenario?.[metric]?.[statistic]);
        const vllmgrValue = number(scenario?.vllmgr?.[metric]?.[statistic]);
        cells.push(`<td>${sglangValue === null ? '<span class="vgr-na">N/A</span>' : escapeHtml(ms(sglangValue))}</td>`);
        cells.push(`<td>${vllmgrValue === null ? '<span class="vgr-na">N/A</span>' : escapeHtml(ms(vllmgrValue))}</td>`);
        cells.push(deltaCell(sglangValue, vllmgrValue));
      }
      return `<tr>${cells.join("")}</tr>`;
    }).join("");
    root.innerHTML = `<p class="vgr-breakdown-note">${escapeHtml(statisticLabel)} · milliseconds · sglang vs vllm-gr unconstrained · Δ = (vllm-gr - sglang) / sglang (%)</p><div class="vgr-breakdown-wrap"><table class="vgr-breakdown-table vgr-compare-table"><thead><tr>${header}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function dimensionValues(scenarios, key) {
    return [...new Set(scenarios.map((scenario) => scenario[key]))]
      .filter((value) => value !== undefined && value !== null)
      .sort((a, b) => a - b);
  }

  function renderFilters(root, scenarios) {
    if (!root) return;
    const dimHtml = DIMENSIONS.map(({ key, label }) => {
      const options = dimensionValues(scenarios, key)
        .map((value) => `<label class="sglang-filter-option"><input type="checkbox" data-dim="${key}" value="${escapeHtml(value)}" checked><span>${escapeHtml(value)}</span></label>`)
        .join("");
      return `<div class="sglang-filter-group"><span class="sglang-filter-label">${escapeHtml(label)}</span>${options}</div>`;
    }).join("");
    const compareHtml = `<div class="sglang-filter-group"><span class="sglang-filter-label">对比</span><label class="sglang-filter-option"><input type="checkbox" data-filter="better-than-vllmgr"><span>sglang 优于 vllm-gr</span></label></div>`;
    root.innerHTML = dimHtml + compareHtml;
  }

  function sglangBeatsVllmgr(scenario, statistic) {
    const vllmgr = scenario?.vllmgr;
    if (!vllmgr) return false;
    return ["miss", "hit"].some((metric) => {
      const s = number(scenario?.[metric]?.[statistic]);
      const v = number(vllmgr?.[metric]?.[statistic]);
      return s !== null && v !== null && s < v;
    });
  }

  function checkedValues(root, key) {
    if (!root) return null;
    const values = new Set();
    root.querySelectorAll(`input[type="checkbox"][data-dim="${key}"]`).forEach((input) => {
      if (input.checked) values.add(input.value);
    });
    return values;
  }

  function initDashboard(data) {
    const root = document.getElementById("sglang-vs-vllm-gr-dashboard");
    if (!root) return;
    const dateSelect = document.getElementById("sglang-vs-date");
    const statisticSelect = document.getElementById("sglang-vs-statistic");
    const count = document.getElementById("sglang-vs-count");
    const status = document.getElementById("sglang-vs-status");
    const filters = document.getElementById("sglang-vs-filters");
    const table = document.getElementById("sglang-vs-table");
    const dates = Array.isArray(data.dates) ? data.dates : [];
    const statistics = Array.isArray(data.percentiles)
      ? data.percentiles
      : ["mean", "p50", "p90", "p95", "p99"];
    if (!dates.length) {
      if (count) count.textContent = "No sglang dates";
      return;
    }
    dateSelect.innerHTML = dates
      .map((date) => `<option value="${escapeHtml(date)}">${escapeHtml(date)}</option>`)
      .join("");
    dateSelect.value = dates[0];
    statisticSelect.innerHTML = statistics
      .map((statistic) => `<option value="${escapeHtml(statistic)}">${escapeHtml(statistic.toUpperCase())}</option>`)
      .join("");
    statisticSelect.value = statistics[0];
    let filterDate = null;

    function applyFilters() {
      const day = data.days?.[dateSelect.value];
      if (!day) return;
      const scenarios = day.scenarios || [];
      const selected = {};
      for (const { key } of DIMENSIONS) selected[key] = checkedValues(filters, key);
      const betterOnly = !!(filters && filters.querySelector('input[data-filter="better-than-vllmgr"]')?.checked);
      const filtered = scenarios.filter(
        (scenario) =>
          DIMENSIONS.every(({ key }) => !selected[key] || selected[key].has(String(scenario[key]))) &&
          (!betterOnly || sglangBeatsVllmgr(scenario, statisticSelect.value))
      );
      const statistic = statisticSelect.value;
      const metrics = Array.isArray(day.metrics) ? day.metrics : METRIC_ORDER;
      if (count) {
        count.textContent = `${filtered.length} / ${scenarios.length} scenario${scenarios.length === 1 ? "" : "s"}`;
      }
      renderTable(table, filtered, metrics, statistic, statisticSelect.selectedOptions[0]?.textContent || statistic);
    }

    function render() {
      const day = data.days?.[dateSelect.value];
      if (!day) {
        if (status) status.innerHTML = '<div class="vgr-empty">No sglang data for this date.</div>';
        if (filters) filters.innerHTML = "";
        if (table) table.innerHTML = "";
        if (count) count.textContent = "";
        return;
      }
      const scenarios = day.scenarios || [];
      const engine = day.engine || {};
      if (status) {
        const ref = day.vllmgr_ref_date
          ? ` · vs vllm-gr ${escapeHtml(day.vllmgr_ref_date)}${day.vllmgr_ref_sha ? ` (${escapeHtml(String(day.vllmgr_ref_sha).slice(0, 10))})` : ""}`
          : "";
        status.innerHTML = `<p class="vgr-compare-meta">${escapeHtml(day.date)} · sglang ${escapeHtml(engine.version || "unknown")}${engine.hardware ? ` · ${escapeHtml(engine.hardware)}` : ""}${ref}</p>`;
      }
      if (filterDate !== day.date) {
        filterDate = day.date;
        renderFilters(filters, scenarios);
      }
      applyFilters();
    }

    if (filters) {
      filters.addEventListener("change", (event) => {
        if (event.target && event.target.matches && event.target.matches('input[type="checkbox"]')) applyFilters();
      });
    }
    dateSelect.addEventListener("change", render);
    statisticSelect.addEventListener("change", applyFilters);
    render();
  }

  async function boot() {
    const root = document.getElementById("sglang-vs-vllm-gr-dashboard");
    if (!root) return;
    try {
      const url = new URL("../sglang-vs-vllm-gr-data.json", window.location.href);
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) throw new Error(`Failed to load sglang-vs-vllm-gr-data.json (${response.status})`);
      initDashboard(await response.json());
    } catch (error) {
      root.insertAdjacentHTML("afterbegin", `<div class="vgr-empty is-error">${escapeHtml(error.message)}</div>`);
    }
  }

  function start() {
    injectDashboardToggle();
    boot();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();

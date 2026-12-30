(function () {
  const METRIC_ORDER = ["miss", "hit", "prefill_miss", "prefill_hit", "prefill", "decode"];
  const METRIC_LABELS = {
    miss: "E2E miss",
    hit: "E2E hit",
    prefill_miss: "Prefill miss",
    prefill_hit: "Prefill hit",
    prefill: "Avg Prefill",
    decode: "Decode total (token 1+)",
  };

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
    return numeric === null ? "N/A" : numeric.toFixed(1);
  }

  function renderTable(root, scenarios, metrics, statistic, statisticLabel) {
    if (!root) return;
    if (!scenarios.length) {
      root.innerHTML = '<div class="vgr-empty">No values are available for this selection.</div>';
      return;
    }
    const columns = METRIC_ORDER.filter((metric) => metrics.includes(metric));
    const header = [`<th scope="col">Scenario</th>`]
      .concat(columns.map((metric) => `<th scope="col">${escapeHtml(METRIC_LABELS[metric] || metric)} (ms)</th>`))
      .join("");
    const rows = scenarios.map((scenario) => {
      const cells = [`<th scope="row">${escapeHtml(scenario.key)}</th>`];
      for (const metric of columns) {
        const value = number(scenario?.[metric]?.[statistic]);
        cells.push(`<td>${value === null ? '<span class="vgr-na">N/A</span>' : escapeHtml(ms(value))}</td>`);
      }
      return `<tr>${cells.join("")}</tr>`;
    }).join("");
    root.innerHTML = `<p class="vgr-breakdown-note">${escapeHtml(statisticLabel)} · milliseconds</p><div class="vgr-breakdown-wrap"><table class="vgr-breakdown-table vgr-compare-table"><thead><tr>${header}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function initDashboard(data) {
    const root = document.getElementById("sglang-vs-vllm-gr-dashboard");
    if (!root) return;
    const dateSelect = document.getElementById("sglang-vs-date");
    const statisticSelect = document.getElementById("sglang-vs-statistic");
    const count = document.getElementById("sglang-vs-count");
    const status = document.getElementById("sglang-vs-status");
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

    function render() {
      const day = data.days?.[dateSelect.value];
      if (!day) {
        if (status) status.innerHTML = '<div class="vgr-empty">No sglang data for this date.</div>';
        if (table) table.innerHTML = "";
        return;
      }
      const statistic = statisticSelect.value;
      const scenarios = day.scenarios || [];
      const metrics = Array.isArray(day.metrics) ? day.metrics : METRIC_ORDER;
      const engine = day.engine || {};
      if (count) {
        count.textContent = `${scenarios.length} scenario${scenarios.length === 1 ? "" : "s"}`;
      }
      if (status) {
        status.innerHTML = `<p class="vgr-compare-meta">${escapeHtml(day.date)} · sglang ${escapeHtml(engine.version || "unknown")}${engine.hardware ? ` · ${escapeHtml(engine.hardware)}` : ""}</p>`;
      }
      renderTable(table, scenarios, metrics, statistic, statisticSelect.selectedOptions[0]?.textContent || statistic);
    }

    dateSelect.addEventListener("change", render);
    statisticSelect.addEventListener("change", render);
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

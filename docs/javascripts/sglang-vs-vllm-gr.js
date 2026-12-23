(function () {
  const METRICS = ["miss", "hit", "prefill_miss", "prefill_hit", "prefill", "decode"];
  // --------------------------------------------------- dashboard toggle ----
  // Three-button dashboard switch rendered on this page too, so the comparison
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

  function signedPct(value) {
    const numeric = number(value);
    if (numeric === null) return "N/A";
    return `${numeric < 0 ? "\u2212" : "+"}${Math.abs(numeric).toFixed(1)}%`;
  }

  function range(minValue, maxValue) {
    const lo = number(minValue);
    const hi = number(maxValue);
    if (lo === null || hi === null) return "N/A";
    return `${signedPct(lo)} ~ ${signedPct(hi)}`;
  }

  function deltaClass(value) {
    const numeric = number(value);
    if (numeric === null) return "";
    return numeric < 0 ? " is-faster" : " is-slower";
  }

  function groupedSummary(scenarios, metric, statistic) {
    const groups = new Map();
    for (const scenario of scenarios) {
      const delta = number(scenario?.[metric]?.[statistic]?.delta_pct);
      if (delta === null) continue;
      const key = `${scenario.beam}:${scenario.batch}`;
      if (!groups.has(key)) {
        groups.set(key, { beam: scenario.beam, batch: scenario.batch, values: [] });
      }
      groups.get(key).values.push(delta);
    }
    return [...groups.values()]
      .map((group) => ({
        beam: group.beam,
        batch: group.batch,
        avg: group.values.reduce((sum, value) => sum + value, 0) / group.values.length,
        min: Math.min(...group.values),
        max: Math.max(...group.values),
      }))
      .sort((left, right) => left.beam - right.beam || left.batch - right.batch);
  }

  function renderSummary(root, scenarios, metric, statistic) {
    const rows = groupedSummary(scenarios, metric, statistic);
    if (!rows.length) {
      root.innerHTML = '<div class="vgr-empty">No values are available for this selection.</div>';
      return;
    }
    const body = rows.map((row) => `<tr>
        <th scope="row">${escapeHtml(row.beam)}</th>
        <td>${escapeHtml(row.batch)}</td>
        <td class="vgr-delta-cell${deltaClass(row.avg)}">${escapeHtml(signedPct(row.avg))}</td>
        <td>${escapeHtml(range(row.min, row.max))}</td>
      </tr>`).join("");
    root.innerHTML = `<div class="vgr-breakdown-wrap"><table class="vgr-breakdown-table vgr-compare-summary-table">
      <thead><tr><th scope="col">Beam</th><th scope="col">Batch</th><th scope="col">Mean &Delta;% (${escapeHtml(statistic.toUpperCase())})</th><th scope="col">Min ~ Max &Delta;% (${escapeHtml(statistic.toUpperCase())})</th></tr></thead>
      <tbody>${body}</tbody>
    </table></div>`;
  }

  function cell(entry) {
    const value = entry || {};
    const sglang = number(value.sglang);
    const vllm = number(value.vllm_gr);
    const delta = number(value.delta_pct);
    if (sglang === null || vllm === null) return '<span class="vgr-na">N/A</span>';
    return `${escapeHtml(ms(sglang))} <span class="vgr-compare-arrow">&rarr;</span> ${escapeHtml(ms(vllm))} <small class="vgr-delta${deltaClass(delta)}">(${escapeHtml(signedPct(delta))})</small>`;
  }

  function renderScenarios(root, scenarios, metric, statistics) {
    const header = [`<th scope="col">Scenario</th>`]
      .concat(statistics.map((statistic) => `<th scope="col">${escapeHtml(statistic.toUpperCase())}</th>`))
      .join("");
    const rows = scenarios.map((scenario) => {
      const cells = [`<th scope="row">${escapeHtml(scenario.key)}</th>`];
      for (const statistic of statistics) {
        cells.push(`<td>${cell(scenario?.[metric]?.[statistic])}</td>`);
      }
      return `<tr>${cells.join("")}</tr>`;
    }).join("");
    root.innerHTML = `<div class="vgr-breakdown-wrap"><table class="vgr-breakdown-table vgr-compare-table">
      <thead><tr>${header}</tr></thead><tbody>${rows}</tbody>
    </table></div>`;
  }

  function bindToggle(toggle, root) {
    if (!toggle || !root) return;
    toggle.addEventListener("click", () => {
      const expanded = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!expanded));
      root.hidden = expanded;
      toggle.textContent = expanded ? "Show per-scenario table" : "Hide per-scenario table";
    });
  }

  function initDashboard(data) {
    const root = document.getElementById("sglang-vs-vllm-gr-dashboard");
    if (!root) return;
    const dateSelect = document.getElementById("sglang-vs-date");
    const statisticSelect = document.getElementById("sglang-vs-statistic");
    const count = document.getElementById("sglang-vs-count");
    const status = document.getElementById("sglang-vs-status");
    const dates = Array.isArray(data.dates) ? data.dates : [];
    const statistics = Array.isArray(data.percentiles)
      ? data.percentiles
      : ["mean", "p50", "p90", "p95", "p99"];
    const sections = {};
    for (const metric of METRICS) {
      sections[metric] = {
        summary: document.getElementById(`sglang-vs-${metric}-summary`),
        scenarios: document.getElementById(`sglang-vs-${metric}-scenarios`),
        toggle: document.getElementById(`sglang-vs-${metric}-scenarios-toggle`),
      };
    }
    if (!dates.length) {
      if (count) count.textContent = "No comparison dates";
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
    for (const metric of METRICS) {
      bindToggle(sections[metric].toggle, sections[metric].scenarios);
    }

    function render() {
      const day = data.days?.[dateSelect.value];
      if (!day) {
        if (status) status.innerHTML = '<div class="vgr-empty">No comparison data for this date.</div>';
        return;
      }
      const statistic = statisticSelect.value;
      const scenarios = day.scenarios || [];
      const engines = day.engines || {};
      const sglangVersion = engines.sglang?.version || "unknown";
      const vllmVersion = engines.vllm_gr?.version || "unknown";
      if (count) {
        count.textContent = `${scenarios.length} shared scenario${scenarios.length === 1 ? "" : "s"}`;
      }
      if (status) {
        status.innerHTML = `<p class="vgr-compare-meta">${escapeHtml(day.date)} · sglang ${escapeHtml(sglangVersion)} · vllm-gr ${escapeHtml(vllmVersion)}</p>`;
      }
      for (const metric of METRICS) {
        renderSummary(sections[metric].summary, scenarios, metric, statistic);
        renderScenarios(sections[metric].scenarios, scenarios, metric, statistics);
      }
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

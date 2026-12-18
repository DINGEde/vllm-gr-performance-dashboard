(function () {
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

  function renderSummary(root, day, percentiles) {
    const rows = percentiles.map((percentile) => {
      const miss = day.summary?.miss?.[percentile] || {};
      const hit = day.summary?.hit?.[percentile] || {};
      return `<tr>
        <th scope="row">${escapeHtml(percentile.toUpperCase())}</th>
        <td class="vgr-delta-cell${deltaClass(miss.avg)}">${escapeHtml(signedPct(miss.avg))}</td>
        <td>${escapeHtml(range(miss.min, miss.max))}</td>
        <td class="vgr-delta-cell${deltaClass(hit.avg)}">${escapeHtml(signedPct(hit.avg))}</td>
        <td>${escapeHtml(range(hit.min, hit.max))}</td>
      </tr>`;
    }).join("");
    root.innerHTML = `<div class="vgr-breakdown-wrap"><table class="vgr-breakdown-table vgr-compare-table">
      <thead><tr><th scope="col">Statistic</th><th scope="col">Miss mean &Delta;%</th><th scope="col">Miss min ~ max</th><th scope="col">Hit mean &Delta;%</th><th scope="col">Hit min ~ max</th></tr></thead>
      <tbody>${rows}</tbody>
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

  function renderScenarios(root, day, percentiles) {
    const header = [`<th scope="col">Scenario</th>`]
      .concat(percentiles.map((p) => `<th scope="col">Miss ${escapeHtml(p.toUpperCase())}</th>`))
      .concat(percentiles.map((p) => `<th scope="col">Hit ${escapeHtml(p.toUpperCase())}</th>`))
      .join("");
    const rows = (day.scenarios || []).map((scenario) => {
      const cells = [`<th scope="row">${escapeHtml(scenario.key)}</th>`];
      for (const side of ["miss", "hit"]) {
        for (const percentile of percentiles) {
          cells.push(`<td>${cell(scenario?.[side]?.[percentile])}</td>`);
        }
      }
      return `<tr>${cells.join("")}</tr>`;
    }).join("");
    root.innerHTML = `<div class="vgr-breakdown-wrap"><table class="vgr-breakdown-table vgr-compare-table">
      <thead><tr>${header}</tr></thead><tbody>${rows}</tbody>
    </table></div>`;
  }

  function initDashboard(data) {
    const root = document.getElementById("sglang-vs-vllm-gr-dashboard");
    if (!root) return;
    const dateSelect = document.getElementById("sglang-vs-date");
    const count = document.getElementById("sglang-vs-count");
    const status = document.getElementById("sglang-vs-status");
    const summaryRoot = document.getElementById("sglang-vs-summary");
    const scenariosRoot = document.getElementById("sglang-vs-scenarios");
    const dates = Array.isArray(data.dates) ? data.dates : [];
    const percentiles = Array.isArray(data.percentiles)
      ? data.percentiles
      : ["mean", "p50", "p90", "p95", "p99"];
    if (!dates.length) {
      if (count) count.textContent = "No comparison dates";
      return;
    }
    dateSelect.innerHTML = dates
      .map((date) => `<option value="${escapeHtml(date)}">${escapeHtml(date)}</option>`)
      .join("");
    dateSelect.value = dates[0];

    function render() {
      const day = data.days?.[dateSelect.value];
      if (!day) {
        if (status) status.innerHTML = '<div class="vgr-empty">No comparison data for this date.</div>';
        return;
      }
      const engines = day.engines || {};
      const sglangVersion = engines.sglang?.version || "unknown";
      const vllmVersion = engines.vllm_gr?.version || "unknown";
      if (count) {
        count.textContent = `${day.scenarios.length} shared scenario${day.scenarios.length === 1 ? "" : "s"}`;
      }
      if (status) {
        status.innerHTML = `<p class="vgr-compare-meta">${escapeHtml(day.date)} · sglang ${escapeHtml(sglangVersion)} · vllm-gr ${escapeHtml(vllmVersion)}</p>`;
      }
      renderSummary(summaryRoot, day, percentiles);
      renderScenarios(scenariosRoot, day, percentiles);
    }

    dateSelect.addEventListener("change", render);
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

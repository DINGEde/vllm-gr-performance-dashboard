# vllm-gr NPU Performance

Daily offline beam-search performance on Ascend `910B1`. MISS means zero prefix tokens reused. HIT means measured prefix reuse. E2E checks each batch. Prefill and Decode use a separate per-request check.

<div class="vgr-dashboard" id="npu-v2-dashboard">
  <div class="vgr-toolbar">
    <div class="vgr-control"><label for="npu-v2-scenario">Scenario</label><select id="npu-v2-scenario"></select></div>
    <div class="vgr-control"><label for="npu-v2-percentile">Statistic</label><select id="npu-v2-percentile"></select></div>
    <p class="vgr-count" id="npu-v2-count"></p>
  </div>
  <div id="npu-v2-status"></div>
  <section class="vgr-latest" id="npu-v2-latest"></section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Daily delivery</p><h2>PRs included in this daily snapshot</h2></div><p>Metric movement is shown only in the daily trend charts below.</p></div><div id="npu-v2-daily-change"></div></section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Reproducibility</p><h2>Current configuration</h2></div><p>Exact parameters for the selected run.</p></div><div id="npu-v2-config"></div></section>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Selected run · NPU timeline</p><h2 id="npu-v2-miss-hit-title">Prefill and Decode</h2></div><p>Device wait is the residual outside the measured execution and sampling windows.</p></div>
    <div id="npu-v2-miss-hit-breakdown" aria-live="polite"></div>
  </section>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Established metrics</p><h2 id="npu-v2-core-trends-title">Core performance history</h2></div><p>Hollow gray points show unverified calls. Dashed lines mark changes in measurement or sampling.</p></div>
    <div class="vgr-trend-grid" id="npu-v2-core-trend-grid" aria-live="polite"></div>
  </section>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">NPU computation first</p><h2 id="npu-v2-diagnostic-trends-title">Compute and wait history</h2></div><p>NPU compute and device-wait metrics appear first; all earlier diagnostics remain available after them.</p></div>
    <div class="vgr-trend-grid" id="npu-v2-diagnostic-trend-grid" aria-live="polite"></div>
  </section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Measurement</p><h2>Latency profile</h2></div></div><div id="npu-v2-latency-grid"></div></section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Beam execution</p><h2>Prefill & Decode</h2></div><p>NPU device-timeline phases for the selected run.</p></div><div id="npu-v2-beam-profile"></div></section>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Stage execution</p><h2>Additive stage decomposition · mean only</h2></div><p>Arithmetic means over the diagnostic sample: the decomposition is additive for means, so the Statistic selector above does not apply to this section.</p></div>
    <div id="npu-v2-stage-figure" aria-live="polite"></div>
  </section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read and compare the values.</p></div><div class="vgr-methodology"><p><strong>Offline E2E</strong> measures each batch from the Beam API call through a final <code>torch.npu.synchronize()</code>. Prompt preparation, cache reset and lazy output materialization are excluded.</p><p><strong>Stage timing</strong> uses compute-stream events after the canonical run. Ascend V2 records Prefill and every Decode execute and sample window. The compute windows include preparation, model forward or replay and candidate selection. Device wait is the residual within each span. It cannot measure hardware utilization. Host overhead is the time outside both spans, including synchronization and transfers.</p><p><strong>Host timing</strong> measures dispatch to Prefill entry and host return from Prefill sample. CPU lead is an estimate. Asynchronous device work can finish later.</p><p><strong>Decode graph</strong> compares per-worker counters after warmup and before diagnostics. Verification requires the requested shapes, every expected Decode replay and zero additional fallbacks on every worker. Native Prefill reports TND and BSND replay counts separately over the same calls. Prefill may run eagerly. Missing counters are shown as unavailable.</p><p><strong>Prefix cache</strong> compares a call after cache reset with the same batch repeated. MISS and HIT require zero reuse on the first call and positive reuse on every repeat. E2E uses batch counters, so a HIT can include individual misses. Stage diagnostics check each request during Prefill. Reuse percentages count tokens across complete pairs. A prompt must keep its last token for Prefill. With no reusable KV block or a reset before both calls, two measured misses appear as MISS 1 and MISS 2. First and Repeat show call order when cache evidence is missing or inconsistent. Latencies include all calls.</p><p><strong>Daily trend</strong> keeps one run per scenario and calendar day for 30 days. Gaps indicate missing observations.</p></div></section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Evidence</p><h2>Run history</h2></div><p>Select a run to inspect its configuration.</p></div><div id="npu-v2-run-history"></div></section>
</div>

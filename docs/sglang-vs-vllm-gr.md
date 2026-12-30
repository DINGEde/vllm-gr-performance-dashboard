# sglang Performance

Daily unconstrained beam-search latency of sglang on GPU `L20`. Each scenario lists the sglang offline E2E miss (cold cache) and hit (warm cache) latency in milliseconds for the selected statistic.

<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">
  <div class="vgr-toolbar">
    <div class="vgr-control"><label for="sglang-vs-date">Date</label><select id="sglang-vs-date"></select></div>
    <div class="vgr-control"><label for="sglang-vs-statistic">Statistic</label><select id="sglang-vs-statistic"></select></div>
    <p class="vgr-count" id="sglang-vs-count"></p>
  </div>
  <div id="sglang-vs-status"></div>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Latency</p><h2>Per-scenario latency</h2></div><p>sglang offline E2E miss/hit latencies in milliseconds for the selected statistic.</p></div>
    <div id="sglang-vs-table" aria-live="polite"></div>
  </section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the values.</p></div><div class="vgr-methodology"><p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p><p><strong>E2E miss</strong>: cold-cache beam latency. <strong>E2E hit</strong>: warm-cache beam latency for the identical prompt. <strong>Stage latencies</strong> (prefill/decode, when present) are diagnostic-only CUDA-event intervals.</p></div></section>
</div>

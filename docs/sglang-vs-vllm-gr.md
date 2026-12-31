# sglang Performance

Daily unconstrained beam-search latency of sglang on GPU `L20`, compared against vllm-gr's unconstrained E2E (the blue dashed baseline on the GPU page). Each scenario lists the sglang and vllm-gr E2E miss (cold cache) and hit (warm cache) latency in milliseconds for the selected statistic; delta = (vllm-gr - sglang) / sglang shown as a percentage, where a negative delta means vllm-gr is faster and a positive delta means sglang is faster.

<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">
  <div class="vgr-toolbar">
    <div class="vgr-control"><label for="sglang-vs-date">Date</label><select id="sglang-vs-date"></select></div>
    <div class="vgr-control"><label for="sglang-vs-statistic">Statistic</label><select id="sglang-vs-statistic"></select></div>
    <p class="vgr-count" id="sglang-vs-count"></p>
  </div>
  <div id="sglang-vs-status"></div>
  <div id="sglang-vs-filters" class="sglang-filter-bar" aria-live="polite"></div>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Latency</p><h2>Per-scenario latency</h2></div><p>sglang vs vllm-gr unconstrained E2E miss/hit latencies in milliseconds for the selected statistic; Δ = (vllm-gr - sglang) / sglang (%), negative (green) = vllm-gr faster.</p></div>
    <div id="sglang-vs-table" aria-live="polite"></div>
  </section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the values.</p></div><div class="vgr-methodology"><p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p><p><strong>vllm-gr baseline</strong>: vllm-gr unconstrained E2E (<code>e2el_unconstrained</code> miss / <code>e2el_hit_unconstrained</code> hit), same date when available, otherwise the closest vllm-gr date carrying that field. <strong>Δ</strong> = (vllm-gr - sglang) / sglang as a percentage; negative (green) = vllm-gr faster, positive (red) = sglang faster. <strong>sglang better than vllm-gr</strong>: sglang is faster on miss or hit (either one).</p><p><strong>E2E miss</strong>: cold-cache beam latency. <strong>E2E hit</strong>: warm-cache beam latency for the identical prompt.</p></div></section>
</div>

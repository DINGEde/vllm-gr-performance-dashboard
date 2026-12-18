# sglang VS vllm-gr

Unconstrained beam-search comparison between sglang and vllm-gr on GPU `L20`. Both engines run the same base model weights, dataset sample and scenario matrix with no trie/constraint mask. Values are canonical offline E2E miss/hit latencies in milliseconds; deltas are (vllm-gr − sglang) / sglang × 100.

<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">
  <div class="vgr-toolbar">
    <div class="vgr-control"><label for="sglang-vs-date">Date</label><select id="sglang-vs-date"></select></div>
    <div class="vgr-control"><label for="sglang-vs-statistic">Statistic</label><select id="sglang-vs-statistic"></select></div>
    <p class="vgr-count" id="sglang-vs-count"></p>
  </div>
  <div id="sglang-vs-status"></div>
  <section class="vgr-section" id="sglang-vs-miss">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Summary</p><h2>E2E miss</h2></div><p>Per-scenario difference (vllm-gr − sglang) / sglang × 100, grouped by beam width and batch size, for the statistic selected above.</p></div>
    <div id="sglang-vs-miss-summary" aria-live="polite"></div>
    <p class="vgr-compare-note">Values are (vllm-gr − sglang) / sglang × 100; negative values mean vllm-gr is faster.</p>
    <div class="vgr-compare-toggle-row"><button type="button" class="vgr-compare-toggle" id="sglang-vs-miss-scenarios-toggle" aria-expanded="false" aria-controls="sglang-vs-miss-scenarios">Show per-scenario table</button></div>
    <div id="sglang-vs-miss-scenarios" class="vgr-compare-scenarios" hidden aria-live="polite"></div>
  </section>
  <section class="vgr-section" id="sglang-vs-hit">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Summary</p><h2>E2E hit</h2></div><p>Per-scenario difference (vllm-gr − sglang) / sglang × 100, grouped by beam width and batch size, for the statistic selected above.</p></div>
    <div id="sglang-vs-hit-summary" aria-live="polite"></div>
    <p class="vgr-compare-note">Values are (vllm-gr − sglang) / sglang × 100; negative values mean vllm-gr is faster.</p>
    <div class="vgr-compare-toggle-row"><button type="button" class="vgr-compare-toggle" id="sglang-vs-hit-scenarios-toggle" aria-expanded="false" aria-controls="sglang-vs-hit-scenarios">Show per-scenario table</button></div>
    <div id="sglang-vs-hit-scenarios" class="vgr-compare-scenarios" hidden aria-live="polite"></div>
  </section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the comparison.</p></div><div class="vgr-methodology"><p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p><p><strong>vllm-gr</strong>: unconstrained beam search through <code>GRLLM.beam_search</code> with <code>constraint_mode=none</code>, timed as <code>reset_prefix_cache &#8594; timed miss &#8594; timed hit</code> with one outer monotonic clock and a final CUDA fence.</p><p><strong>Comparison</strong>: both engines run the same base model weights, dataset sample (100 prompts) and scenario matrix on GPU L20. The difference is <code>(vllm-gr − sglang) / sglang × 100</code> per scenario; the summary table groups that difference by beam width and batch size and lists the group mean together with the group minimum and maximum. Negative values mean vllm-gr is faster.</p></div></section>
</div>

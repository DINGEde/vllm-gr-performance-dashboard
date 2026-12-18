# sglang VS vllm-gr

Unconstrained beam-search comparison between sglang and vllm-gr on GPU `L20`. Both engines run the same base model weights, dataset sample and scenario matrix with no trie/constraint mask. Values are canonical offline E2E miss/hit latencies in milliseconds; deltas are vllm-gr minus sglang in percent.

<div class="vgr-dashboard" id="sglang-vs-vllm-gr-dashboard">
  <div class="vgr-toolbar">
    <div class="vgr-control"><label for="sglang-vs-date">Date</label><select id="sglang-vs-date"></select></div>
    <p class="vgr-count" id="sglang-vs-count"></p>
  </div>
  <div id="sglang-vs-status"></div>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Summary</p><h2>Mean difference by statistic</h2></div><p>Average, minimum and maximum of the per-scenario difference (vllm-gr minus sglang, in percent) for every statistic.</p></div>
    <div id="sglang-vs-summary" aria-live="polite"></div>
  </section>
  <section class="vgr-section">
    <div class="vgr-section-head"><div><p class="vgr-kicker">Per-scenario</p><h2>Full statistic comparison</h2></div><p>Each cell shows sglang&rarr;vllm-gr (difference percent) in milliseconds.</p></div>
    <div id="sglang-vs-scenarios" aria-live="polite"></div>
  </section>
  <section class="vgr-section"><div class="vgr-section-head"><div><p class="vgr-kicker">Methodology</p><h2>Metric definitions</h2></div><p>How to read the comparison.</p></div><div class="vgr-methodology"><p><strong>sglang</strong>: unconstrained beam search through <code>sglang.Engine.generate</code> (run with <code>SGLANG_ENABLE_BEAM_DECODE_GRAPH=1</code>), timed as <code>flush_cache &#8594; timed beam miss &#8594; untimed plain seed &#8594; timed beam hit</code> with one outer monotonic clock and a final CUDA fence.</p><p><strong>vllm-gr</strong>: unconstrained beam search through <code>GRLLM.beam_search</code> with <code>constraint_mode=none</code>, timed as <code>reset_prefix_cache &#8594; timed miss &#8594; timed hit</code> with one outer monotonic clock and a final CUDA fence.</p><p><strong>Comparison</strong>: both engines run the same base model weights, dataset sample (100 prompts) and scenario matrix on GPU L20. The difference is <code>(vllm-gr − sglang) / sglang × 100</code> per scenario; the summary table lists its mean, minimum and maximum across the shared scenarios. Negative values mean vllm-gr is faster.</p></div></section>
</div>

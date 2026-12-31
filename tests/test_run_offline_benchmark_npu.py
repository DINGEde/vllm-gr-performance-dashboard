from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
BENCHMARK = WORKTREE / "tools" / "daily_benchmark" / "run_offline_benchmark_npu.py"
NPU_BUILDER = WORKTREE / "scripts" / "build_npu_dashboard.py"

RAW_V2_SCHEMA = "vllm-gr.offline.raw.v2"


def load_benchmark():
    spec = importlib.util.spec_from_file_location("run_offline_benchmark_npu", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_npu_builder():
    spec = importlib.util.spec_from_file_location("build_npu_dashboard", NPU_BUILDER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark():
    return load_benchmark()


@pytest.mark.cpu_test
def test_startup_memory_uses_visible_device_and_unrounded_bytes(benchmark, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "6")
    npu = Mock()
    npu.device_count.return_value = 1
    total = 60 * 1024**3
    npu.mem_get_info.return_value = (total // 2 - 1, total)
    assert not benchmark.has_startup_memory(npu)
    npu.mem_get_info.assert_called_once_with(0)
    npu.mem_get_info.return_value = (total // 2, total)
    assert benchmark.has_startup_memory(npu)
    npu.mem_get_info.return_value = (0, 0)
    with pytest.raises(RuntimeError, match="invalid NPU memory"):
        benchmark.has_startup_memory(npu)
    npu.device_count.return_value = 2
    with pytest.raises(RuntimeError, match="one visible"):
        benchmark.has_startup_memory(npu)


@pytest.mark.cpu_test
def test_low_memory_exits_before_engine_or_timing(benchmark, monkeypatch, tmp_path):
    import sys
    from unittest.mock import Mock

    output = tmp_path / "out.json"
    npu = Mock()
    npu.device_count.return_value = 1
    npu.mem_get_info.return_value = (1876, 6096)
    monkeypatch.setattr(benchmark, "_get_npu", lambda: npu)
    monkeypatch.setattr(benchmark, "_npu_event_sanity", lambda: pytest.fail("started timing"))
    monkeypatch.setattr(sys, "argv", [
        "driver.py", "--output", str(output), "--catalog", "catalog.json",
        "--prompt", "prompt.txt", "--beam-width", "128", "--input-length", "128",
        "--check-startup-memory",
    ])
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    assert benchmark.main() == 75
    assert not output.exists()


@pytest.mark.cpu_test
def test_distribution_ms_percentiles_and_unit(benchmark) -> None:
    d = benchmark.distribution_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert d["unit"] == "ms"
    assert d["mean"] == pytest.approx(3.0)
    assert d["p50"] == pytest.approx(3.0)
    # p90, p95, p99 are monotonic across the sample.
    assert d["p90"] <= d["p95"] <= d["p99"]
    assert set(d) == {"mean", "std", "p50", "p90", "p95", "p99", "unit"}


@pytest.mark.cpu_test
def test_distribution_ms_single_value_is_stable(benchmark) -> None:
    d = benchmark.distribution_ms([7.5])
    assert d["mean"] == pytest.approx(7.5)
    assert d["p50"] == pytest.approx(7.5)
    assert d["p99"] == pytest.approx(7.5)


@pytest.mark.cpu_test
def test_distribution_ms_rejects_empty_sample(benchmark) -> None:
    with pytest.raises(ValueError, match="empty"):
        benchmark.distribution_ms([])


@pytest.mark.cpu_test
def test_parse_int_list(benchmark) -> None:
    assert benchmark.parse_int_list("widths", "1,2,3") == [1, 2, 3]
    assert benchmark.parse_int_list("widths", " 64 , 128 ") == [64, 128]
    assert benchmark.parse_int_list("widths", None) is None
    with pytest.raises(ValueError):
        benchmark.parse_int_list("widths", "1,,3")
    with pytest.raises(ValueError):
        benchmark.parse_int_list("widths", "1,abc")


@pytest.mark.cpu_test
def test_build_beam_schedule_defaults(benchmark) -> None:
    s = benchmark.build_beam_schedule(beam_width=128, generated_steps=3)
    assert s["generated_steps"] == 3
    assert s["dynamic_beam_widths"] is None
    assert s["per_parent_beam_widths"] is None
    assert s["candidate_width"] == 128
    assert s["final_width"] == 128


@pytest.mark.cpu_test
def test_build_beam_schedule_decoupled_candidates(benchmark) -> None:
    s = benchmark.build_beam_schedule(
        beam_width=256,
        generated_steps=3,
        dynamic_beam_widths=[64, 128, 256],
        per_parent_beam_widths=[64, 128, 64],
    )
    assert s["candidate_width"] == 128
    assert s["final_width"] == 256


@pytest.mark.cpu_test
def test_build_beam_schedule_rejects_mismatched_width_list(benchmark) -> None:
    with pytest.raises(ValueError, match="one width per generated token"):
        benchmark.build_beam_schedule(
            beam_width=128, generated_steps=3, dynamic_beam_widths=[64, 128]
        )


@pytest.mark.cpu_test
def test_build_beam_schedule_rejects_oversized_beam_without_decoupling(benchmark) -> None:
    # beam_width 512 needs a per-parent candidate schedule to stay under the
    # 256-candidate operator ceiling; the bare schedule must fail loudly.
    with pytest.raises(ValueError, match="256 operator ceiling"):
        benchmark.build_beam_schedule(beam_width=512, generated_steps=3)


@pytest.mark.cpu_test
def test_build_beam_schedule_rejects_out_of_range_generated_steps(benchmark) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        benchmark.build_beam_schedule(beam_width=128, generated_steps=4)


@pytest.mark.cpu_test
def test_make_prompt_pads_to_input_len_minus_one(benchmark, tmp_path: Path) -> None:
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            if text == "\n":
                return [99]
            return [10, 20, 30]

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("abc", encoding="utf-8")
    tokens = benchmark.make_prompt(FakeTokenizer(), prompt, input_len=5)
    # input_len includes the begin token appended by beam_search_v1, so the
    # submitted prompt is input_len - 1 tokens, left-padded with newlines.
    assert tokens == [99, 10, 20, 30]


@pytest.mark.cpu_test
def test_make_prompt_truncates_oversized_source(benchmark, tmp_path: Path) -> None:
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            if text == "\n":
                return [99]
            return [10, 20, 30, 40, 50]

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("abcde", encoding="utf-8")
    assert benchmark.make_prompt(FakeTokenizer(), prompt, input_len=3) == [40, 50]


@pytest.mark.cpu_test
def test_make_prompt_rejects_input_len_below_two(benchmark, tmp_path: Path) -> None:
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [10]

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("a", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 2"):
        benchmark.make_prompt(FakeTokenizer(), prompt, input_len=1)


@pytest.mark.cpu_test
def test_benchmark_distributions_feed_the_v2_collector(benchmark, tmp_path: Path) -> None:
    builder = load_npu_builder()
    e2e_miss = benchmark.distribution_ms([100.0, 110.0, 120.0])
    e2e_hit = benchmark.distribution_ms([40.0, 44.0, 48.0])
    raw = {
        "schema_version": RAW_V2_SCHEMA,
        "device": "npu",
        "beam_width": 8,
        "batch_size": 1,
        "input_length": 256,
        "model": "/models/qwen2.5-7b-instruct",
        "distributions": {"e2e_ms_miss": e2e_miss, "e2e_ms_hit": e2e_hit},
        "miss": {"e2e_ms": [100.0, 110.0, 120.0]},
        "hit": {"e2e_ms": [40.0, 44.0, 48.0]},
        "num_prompts": 3,
    }
    path = tmp_path / "npu-raw-v2.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    points = builder.collect_raw_v2_points([tmp_path], None)
    assert len(points) == 1
    point = points[0]
    assert point["scenario_key"] == "b1-bw8-in256"
    assert point["distributions"]["e2e_ms_miss"]["mean"] == pytest.approx(110.0)
    assert point["distributions"]["e2e_ms_hit"]["p50"] == pytest.approx(44.0)


@pytest.mark.cpu_test
def test_raw_v2_document_contract_is_present(benchmark) -> None:
    # The raw document is assembled inline in main(), so its shape is pinned
    # against the exact collector/UI contract rather than executed (there is no
    # Ascend device here to run main() on).
    source = BENCHMARK.read_text(encoding="utf-8")
    assert '"schema_version": "vllm-gr.offline.raw.v2"' in source
    assert '"device": "npu"' in source
    # Canonical miss/hit E2E pair the collector reads for the daily trend.
    assert 'f"e2e_ms_{cache_state}"' in source
    # Diagnostic distributions carry every stage the v2 page charts.
    for field in (
        "e2e_ms",
        "prefill_ms",
        "decode_ms",
        "prefill_gpu_compute_ms",
        "decode_gpu_compute_ms",
        "prefill_device_idle_ms",
        "decode_device_idle_ms",
        "prefill_dispatch_ms",
        "prefill_cpu_lead_ms",
        "host_overhead_ms",
        "prefill_output_consumed_ms",
    ):
        assert f'"{field}"' in source, field
    assert '"npu_beam_graph"' in source
    assert '"engine_config"' in source
    assert '"constraint_table_backend": "platform"' in source
    assert '"npu_execution": args.execution' in source


@pytest.mark.cpu_test
@pytest.mark.parametrize("failure", [
    None, "stage", "graph", "fallback", "eager", "disabled",
    "control", "short", "no_metrics", "stale", "cold_reuse", "no_reuse", "mixed_rows", "no_frame",
])
@pytest.mark.parametrize("split", [False, True])
def test_ascend_v2_telemetry(benchmark, monkeypatch, tmp_path, failure, split):
    """Exercise the actual CLI, timing hooks, raw output and snapshot without an NPU."""
    import sys
    from types import SimpleNamespace as NS

    calls = []
    stream = object()
    tick = 0

    def advance():
        nonlocal tick
        tick += 1
        return tick

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, value):
            assert value is stream
            self.tick = advance()

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return float(other.tick - self.tick)

    class Client:
        def submit_once(self):
            calls.append("submit")

        def wait_final(self):
            calls.append("wait")

    class Owner:
        runner = NS(device="npu:0")

        def execute(self, frame):
            self.pending = (frame.gr_stage_metadata["row"], None, None)

        def sample(self):
            self.pending = None

    original = Owner.execute, Owner.sample, Client.submit_once, Client.wait_final

    class Engine:
        llm_engine = NS(vllm_config=NS(cache_config=NS(block_size=512 if failure == "short" else 128)))
        def __enter__(self):
            self.replays = 0
            self.queries = self.hits = 0
            return self

        def __exit__(self, *args):
            pass

        def get_tokenizer(self):
            return object()

        def reset_prefix_cache(self):
            self.repeat = False
            return True

        def get_metrics(self):
            calls.append("snapshot")
            if failure == "no_metrics":
                raise RuntimeError("offline")
            return [
                NS(name="vllm:prefix_cache_queries", labels={"engine": "0"}, value=self.queries),
                NS(name="vllm:prefix_cache_hits", labels={"engine": "0"}, value=self.hits),
            ]

        def collective_rpc(self, name):
            assert name == "get_gr_beam_graph_runtime_stats"
            calls.append(("rpc", self.replays))
            if failure == "graph":
                raise RuntimeError("counters offline")
            fallback = int(failure == "fallback" and self.replays > 4)
            return [{
                "captured_shapes": [(4, 128)],
                "full_dispatches": self.replays - fallback,
                "replays": {"TND": self.replays // 4, "BSND": self.replays // 4},
                "fallbacks": 5 + fallback,
                "gr_prefill_kv_bounds": {(512, 4): 128},
            }]

        def beam_search(self, prompts, params, **kwargs):
            client, owner = Client(), Owner()
            ids = tuple(p["cache_salt"] for p in prompts)
            assert len(set(ids)) == 4
            if self.repeat:
                assert ids == self.last_ids
            self.last_ids = ids
            reused = (self.repeat and failure not in ("no_reuse", "short")) or failure == "cold_reuse"
            cached = [384 if reused else 0] * 4
            if failure == "mixed_rows":
                cached[0] = 0
            if failure != "stale":
                self.queries += 4 * 512
                self.hits += sum(cached)
            self.repeat = True
            client.submit_once()
            for kind in ("prefill", "decode", "decode"):
                if failure == "stage" and kind == "decode":
                    continue
                metadata = NS(kind=NS(value=kind), stage_index=0,
                              request_ids=ids, num_prompt_tokens_by_request=(512,) * 4)
                scheduled = dict(reversed(list(zip(ids, (512 - n for n in cached)))))
                owner.execute(NS(gr_stage_metadata={"row": metadata},
                                 num_scheduled_tokens={} if failure == "no_frame" else scheduled))
                owner.sample()
            self.replays += 2
            client.wait_final()
            return [NS(sequences=[1]) for _ in prompts]

    def clock():
        calls.append("clock")
        return advance() * 1_000_000

    def current_stream(device):
        assert device == "npu:0"
        return stream

    npu = NS(current_stream=current_stream, Event=Event, synchronize=lambda: calls.append("sync"))
    monkeypatch.setattr(benchmark, "_get_npu", lambda: npu)
    monkeypatch.setattr(benchmark, "time", NS(perf_counter_ns=clock))
    monkeypatch.setattr(benchmark, "build_v1_constraint_config", lambda **kw: ({}, {}))
    monkeypatch.setattr(benchmark, "verify_npu_runner", lambda llm: ["FakeV2Runner"])
    monkeypatch.setattr(benchmark, "make_prompt", lambda *a: [1] * 511)
    factory = NS(from_pretrained=lambda *a, **kw: object())
    if split:
        (tmp_path / "vllm_ascend_native").mkdir()
    beam_module = "gr.beam.runner" if split else "beam_runner"
    for name, module in {
        "vllm_gr": NS(__file__=str(tmp_path / "vllm_gr/__init__.py")),
        "transformers": NS(AutoConfig=factory, AutoTokenizer=factory),
        "vllm.inputs": NS(tokens_input=lambda ids, **kw: dict(prompt_token_ids=ids, **kw)),
        "vllm_gr.entrypoints.llm": NS(GRLLM=lambda **kw: Engine()),
        "vllm_gr.sampling_params": NS(BeamSearchParams=NS),
        "vllm_gr.entrypoints.beam_search.client": NS(BeamSearchClient=Client),
        f"vllm_gr.platforms.npu.{beam_module}": NS(AscendBeamExecution=Owner),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    output = tmp_path / "vllm-gr-npu-v2.json"
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.delenv("NPU_STAGE_DEBUG", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "driver", *(["--reset-before-repeat"] if failure == "control" else []), "--output", str(output), "--catalog", "catalog", "--prompt", "prompt",
        "--beam-width", "128", "--batch-size", "4", "--input-length", "512",
        "--warmup-requests", "1", "--diagnostic-prompts", "0" if failure == "disabled" else "1",
        "--execution", "eager" if failure == "eager" else "graph",
    ])
    assert benchmark.main() == 0
    assert original == (Owner.execute, Owner.sample, Client.submit_once, Client.wait_final)
    raw = json.loads(output.read_text(encoding="utf-8"))
    point, = load_npu_builder().collect_raw_v2_points([output], None)
    assert len(point["miss_samples"]) == len(point["hit_samples"]) == 25
    if failure in ("control", "short"):
        expected = "control_zero" if failure == "control" else "no_reusable_block"
        assert point["config"]["block_size"] == (128 if failure == "control" else 512)
        assert point["config"]["reset_before_repeat"] is (failure == "control")
        for block in (point["prefix_cache"], point["diagnostic_prefix_cache"]):
            assert block["status"] == expected and not block["verified"]
            assert block["first_cached_tokens"] == block["repeat_cached_tokens"] == 0
        assert calls.count("snapshot") == (4 if failure == "control" else 3) * 25
        return
    assert calls.count("snapshot") == 3 * 25
    i = calls.index("snapshot")
    assert calls[i:i+13] == ["snapshot", "clock", "submit", "wait", "sync", "clock",
                             "snapshot", "clock", "submit", "wait", "sync", "clock", "snapshot"]
    cache = point["prefix_cache"]
    assert raw["engine_config"]["disable_log_stats"] is False
    assert point["config"]["runtime"] == "native-ascend"
    assert point["config"]["runner_classes"] == ["FakeV2Runner"]
    assert point["config"]["constraint_table_backend"] == "platform"
    assert len(raw["prefix_cache"]["samples"]) == 25 and "samples" not in cache
    assert cache["scope"] == "canonical" and cache["unit"] == "batch"
    assert cache["pairs"] == 25
    if failure in ("no_metrics", "stale"):
        assert cache["status"] == "unavailable" and not cache["verified"]
        assert cache["observed_pairs"] == 0 and "first_cached_tokens" not in cache
    elif failure in ("cold_reuse", "no_reuse"):
        assert cache["status"] == "mismatch" and cache["mismatched_pairs"] == 25
        assert cache["detail"] == ("no_repeat_reuse" if failure == "no_reuse" else "unexpected_first_reuse")
    else:
        assert cache["verified"] and cache["verified_pairs"] == 25
        assert cache["tokens_per_side"] == 51200 and cache["first_cached_tokens"] == 0
        assert cache["repeat_cached_tokens"] == (28800 if failure == "mixed_rows" else 38400)
    if failure in ("stage", "disabled"):
        assert "diagnostic_prefix_cache" not in point
    else:
        diag = point["diagnostic_prefix_cache"]
        assert diag["scope"] == "diagnostic" and diag["unit"] == "request"
        assert diag["pairs"] == 1 and "samples" not in diag
        if failure == "no_frame":
            assert diag["status"] == "unavailable"
        elif failure in ("no_reuse", "mixed_rows", "cold_reuse"):
            assert not diag["verified"] and diag["status"] == "mismatch"
            if failure == "mixed_rows":
                assert diag["detail"] == "mixed_repeat_rows"
                pair, = raw["diagnostic"]["prefix_cache"]["samples"]
                assert pair["repeat"]["cached_tokens_by_request"] == [0, 384, 384, 384]
        else:
            assert diag["verified"] and diag["repeat_cached_tokens"] == 1536
    graph = point["graph"]
    snapshots = [item for item in calls if isinstance(item, tuple)]
    if failure == "eager":
        assert snapshots == []
        assert graph == {"scope": "disabled"}
    else:
        assert snapshots == [("rpc", 4), ("rpc", 104)]
        if failure == "graph":
            assert "counters offline" in graph["unavailable"]
            assert "fallbacks" not in graph
        else:
            assert graph["verified"] == (failure != "fallback")
            assert graph["full_dispatches"] == (99 if failure == "fallback" else 100)
            assert graph["fallbacks"] == int(failure == "fallback")
            assert graph["workers"][0]["expected"] == 100
            assert graph["workers"][0]["prefill_replays"] == {"TND": 25, "BSND": 25, "calls": 50}
            assert graph["captured_shapes"] == [[4, 128]]
    if failure in ("stage", "disabled"):
        assert not point["diagnostic_distributions"]
        assert raw["measurement_mode"] == "canonical-only"
        if failure == "stage":
            assert "Decode boundary" in point["diagnostic_unavailable"]
        else:
            assert point["diagnostic_requested"] == 0
        return
    assert point["diagnostic_batches"] == 1
    assert calls[-11:] == ["sync", "clock", "clock", "submit", "clock", "clock", "clock",
                            "wait", "clock", "sync", "clock"]
    for state in ["miss", "hit"]:
        data = raw["diagnostic"][state]
        assert data["prefill_ms"] == [3.0]
        assert data["decode_ms"] == [7.0]
        assert data["decode_gpu_compute_ms"] == [4.0]
        assert data["e2e_ms"][0] == 10 + data["host_overhead_ms"][0]
        assert point["diagnostic_distributions"]["decode_ms_" + state]["mean"] == 7.0


@pytest.mark.cpu_test
@pytest.mark.parametrize("mode, batch, length, extra_bucket", [
    ("graph", 1, 5120, None),
    ("graph", 4, 2048, None),
    ("graph", 2, 5120, 10240),
    ("graph", 4, 5120, 20480),
    ("graph", 4, 10240, 40960),
    ("eager", 1, 10240, None),
])
def test_native_config_uses_platform_and_upstream_builder(
    benchmark, tmp_path, monkeypatch, mode, batch, length, extra_bucket,
):
    import sys
    from types import SimpleNamespace as NS

    model, catalog, table = (tmp_path / name for name in ("model", "catalog", "table"))

    def compile_table(*args):
        assert args == (model.resolve(), catalog.resolve(), table)
        return "artifact", "tokenizer"

    buckets = (128, 256, 512, 1024, 5120, 8192)
    monkeypatch.setitem(sys.modules, "vllm_gr.config.models",
                        NS(DEFAULT_PREFILL_TOKEN_BUCKETS=buckets))
    monkeypatch.setitem(sys.modules, "vllm_gr.constraints.artifact_builder",
                        NS(build_single_trie_artifact=compile_table))
    config, resource = benchmark.build_v1_constraint_config(
        model=model, catalog=catalog, artifact=table, beam_width=256, candidate_width=256,
        max_decode_steps=3, batch_size=batch, input_length=length, execution=mode,
    )
    assert resource["tokenizer_digest"] == "tokenizer"
    assert config["constraint_table"]["backend"] == "platform"
    assert config["beam_batch_sizes"] == sorted({1, batch})
    assert config["decode_graph_batch_size"] == batch
    assert config["prefill_graph_enabled"] == config["beam_graph_enabled"] == (mode == "graph")
    kwargs = benchmark.build_engine_kwargs(
        model=str(model), beam_width=256, batch_size=batch, input_length=length,
        max_model_len=16384, candidate_width=256, execution=mode, v1_config=config,
    )
    assert kwargs["gr"] is config and "additional_config" not in kwargs
    assert kwargs["max_num_batched_tokens"] >= batch * length
    if extra_bucket is None:
        assert "prefill_token_buckets" not in kwargs["gr"]
    else:
        assert kwargs["gr"]["prefill_token_buckets"] == [*buckets, extra_bucket]


@pytest.mark.cpu_test
@pytest.mark.parametrize("split", [False, True])
def test_native_worker_guard(benchmark, monkeypatch, split):
    from types import SimpleNamespace as NS

    monkeypatch.setattr(benchmark, "split_ascend_backend", lambda: split)
    old = "vllm_gr.platforms.npu.model_runner"
    new = "vllm_ascend_native.worker.model_runner"
    module = new if split else old
    runner = type("AscendModelRunner", (), {"__module__": module})
    worker = NS(device="npu:0", model_runner=runner())
    engine = NS(collective_rpc=lambda f: [f(worker)])
    assert benchmark.verify_npu_runner(engine) == [module + ".AscendModelRunner"]
    worker.model_runner = type("Wrapped", (runner,), {"__module__": "adapter"})()
    assert benchmark.verify_npu_runner(engine) == ["adapter.Wrapped"]
    worker.device = "cuda:0"
    with pytest.raises(RuntimeError, match="native AscendModelRunner"):
        benchmark.verify_npu_runner(engine)
    worker.device = "npu:0"
    worker.model_runner = type("AscendModelRunner", (), {"__module__": old if split else new})()
    with pytest.raises(RuntimeError, match="native AscendModelRunner"):
        benchmark.verify_npu_runner(engine)


@pytest.mark.cpu_test
def test_prefill_counter_reset_does_not_invalidate_decode(benchmark):
    start = dict(captured_shapes=[[4, 256]], full_dispatches=4, fallbacks=0,
                 prefill_replays={"TND": 2, "BSND": 0})
    end = dict(start, full_dispatches=12, prefill_replays={"TND": 1, "BSND": 0})
    graph = benchmark.measured_decode_graph([start], [end], 4, [256] * 3, 4)
    assert graph["verified"] and "prefill_replays" not in graph["workers"][0]


@pytest.mark.cpu_test
def test_prefix_counter_identity_and_bounds(benchmark):
    from types import SimpleNamespace as NS
    query = NS(name="vllm:prefix_cache_queries", value=256, labels={"engine": "0"})
    hit = NS(name="vllm:prefix_cache_hits", value=128, labels={"engine": "0"})
    for metrics in ([], [query], [hit, hit, query], [query, query, hit],
                    [query, NS(name=hit.name, labels={}, value=1)],
                    [query, NS(name=hit.name, labels=query.labels, value=True)],
                    [query, NS(name=hit.name, labels=query.labels, value=-1)]):
        assert "error" in benchmark.prefix_counters(NS(get_metrics=lambda: metrics))
    before = benchmark.prefix_counters(NS(get_metrics=lambda: [query, hit]))
    good = dict(before, queries=512, hits=256)
    assert benchmark.prefix_delta(before, good, 256, 2)["cached_tokens"] == 128
    for after in (before, dict(good, labels={}), dict(good, queries=0),
                  dict(good, queries=513), dict(good, hits=127), dict(good, hits=383)):
        assert "error" in benchmark.prefix_delta(before, after, 256, 2)


@pytest.mark.cpu_test
def test_prefill_evidence_handles_missing_or_inconsistent_native_frames(benchmark):
    from types import SimpleNamespace as NS

    prompts = [{"prompt_token_ids": [1] * 127}]
    params = NS(begin_token="sid")
    stage = NS(kind=NS(value="prefill"), stage_index=0, request_ids=("a",),
               num_prompt_tokens_by_request=(128,))
    frame = NS(gr_stage_metadata={"batch": stage}, num_scheduled_tokens={"a": 16},
               scheduled_new_reqs=[NS(req_id="a", num_computed_tokens=112)])
    assert benchmark.prefill_cache([frame], prompts, params)["cached_tokens_by_request"] == [112]
    for frames in ([], [frame, frame]):
        assert "error" in benchmark.prefill_cache(frames, prompts, params)
    frame.scheduled_new_reqs[0].num_computed_tokens = 0
    assert "disagree" in benchmark.prefill_cache([frame], prompts, params)["error"]
    for count in [0, True, 129, -1]:
        frame.num_scheduled_tokens["a"] = count
        assert "error" in benchmark.prefill_cache([frame], prompts, params)


@pytest.mark.cpu_test
def test_cache_incomplete_pairs_stay_unverified(benchmark):
    first = {"cache": {"cached_tokens": 0, "queried_tokens": 1024}}
    repeat = {"cache": {"cached_tokens": 896, "queried_tokens": 1024}}
    missing = {"cache": {"error": "unavailable"}}
    report = benchmark.cache_report([first, first], [repeat, missing])
    assert report["status"] == "unavailable" and report["verified"] is False
    assert report["observed_pairs"] == report["verified_pairs"] == 1
    assert report["tokens_per_side"] == 1024
    assert not load_npu_builder().prefix_cache_summary({}, "canonical")
    raw = {"prefix_cache": report, "miss": {"e2e_ms": [1, 2]}, "hit": {"e2e_ms": [1]}}
    assert load_npu_builder().prefix_cache_summary(raw, "canonical")["status"] == "unavailable"


@pytest.mark.cpu_test
def test_verify_all_workers_and_dynamic_decode_inputs(benchmark):
    start = {"full_dispatches": 10, "fallbacks": 1}
    good = {"full_dispatches": 14, "fallbacks": 1, "captured_shapes": [[2, 128], [2, 64]]}
    bad = {**good, "captured_shapes": [[2, 128]]}
    result = benchmark.measured_decode_graph([start, start], [good, bad], 2, [128, 64, 32], 2)
    assert not result["verified"]
    assert result["workers"][0]["verified"]
    assert result["workers"][1]["missing_shapes"] == [[2, 64]]
    for after in ([], [{**good, "full_dispatches": 9}]):
        result = benchmark.measured_decode_graph([start], after, 2, [128, 64, 32], 2)
        assert "unavailable" in result and "fallbacks" not in result

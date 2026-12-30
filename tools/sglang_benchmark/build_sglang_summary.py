#!/usr/bin/env python3
"""Build ``sglang.daily.v1`` summaries from the sglang OneRec unconstrained-beam E2E result.

The sglang benchmark runs on the L20 host (container ``sglang-l20``) and writes
a self-contained ``sglang.onerec.e2e.unconstrained.v1`` artifact per matrix
batch:

* ``unconstrained-main.json`` - the main matrix (33 dashboard-aligned scenarios), and
* ``unconstrained-b8.json``   - optional legacy batch-8 scenarios.

This tool turns those runner artifacts into the compact ``sglang.daily.v1``
summaries committed as one merged ``sglang-unconstrained-e2e.json`` per date
under ``runs/sglang/L20/<date>/``.
Every measurement is copied verbatim from the E2E result; only the aggregate
``duration_seconds`` / ``throughput`` fields the summary schema requires are
derived (from the measured group wall times).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "sglang.daily.v1"
INPUT_SCHEMA_VERSION = "sglang.onerec.e2e.unconstrained.v1"
UNCONSTRAINED_NAME = "sglang-unconstrained-e2e.json"
UNCONSTRAINED_SCHEMA_VERSION = "sglang-unconstrained-e2e.v1"
SGLANG_PIPELINE = "sglang-unconstrained-beam-v1"
SGLANG_GRAPH_PIPELINE = "sglang-unconstrained-beam-graph-v1"
SGLANG_STAGE_METRICS = ("prefill_miss", "prefill_hit", "prefill", "decode")
PHASE_VERSION = "sglang-unconstrained-e2e-v1"
GRAPH_PHASE_VERSION = "sglang-unconstrained-e2e-graph-v1"
SHANGHAI = timezone(timedelta(hours=8))
# The L20 runner always launches the benchmark with this env var so beam decode
# replays captured CUDA graphs (see sglang-bench/scripts/run_unconstrained.sh).
BEAM_DECODE_GRAPH = True
SERVER_ENV = {"SGLANG_ENABLE_BEAM_DECODE_GRAPH": "1"}

# Measured on the L20 host with ``docker inspect sglang-l20`` / ``nvidia-smi`` on
# 2026-12-16. Override with --environment-json when the runner moves.
DEFAULT_ENVIRONMENT: dict[str, Any] = {
    "host": "L20",
    "hardware": "L20",
    "gpu": {
        "count": 1,
        "name": "NVIDIA L20",
        "memory_mib": 46068,
        "driver_version": "595.112.07",
    },
    "container": {
        "name": "sglang-l20",
        "image": "lmsysorg/sglang:latest-runtime",
        "image_digest": (
            "sha256:3770a68e212566200004d4f526fc1d518762a59f281e83817b8e1220a61ebec0"
        ),
    },
}

RUN_NOTES = [
    "Offline unconstrained beam E2E through sglang Engine.generate on the base "
    "OneRec-1.7B weights (no trie output head / constraint mask).",
    "Each sample is flush_cache -> timed beam(miss) -> untimed plain seed -> timed "
    "beam(hit) with one outer perf_counter_ns clock and a final torch.cuda.synchronize().",
    "Batch scenarios use consecutive groups of batch_size samples in vllm-gr's "
    "random.Random(0) shuffle order; group wall time is replicated to every sample in the batch.",
    "sglang beam search reads the radix cache but does not write it, so the hit is "
    "seeded by an untimed plain request (cached_tokens 0 -> 1023 in the evidence).",
    "sglang completion is a single sequence of 3 SID tokens (num_codebooks), not "
    "vllm-gr's beam-aggregate output_tokens=640.",
    "Stage latencies (prefill_miss/prefill_hit/prefill/decode) are post-canonical "
    "CUDA-event intervals on the scheduler compute stream; they are diagnostic-only "
    "and do not contaminate the canonical E2E samples.",
]

GRAPH_ENV_NOTE = (
    "Runner env: SGLANG_ENABLE_BEAM_DECODE_GRAPH=1, so beam decode replays captured "
    "CUDA graphs. With it unset, sglang runs beam decode eagerly and a batch-1 hit "
    "carries a large fixed per-step host-launch floor."
)
EAGER_ENV_NOTE = (
    "Runner used the default sglang server environment (SGLANG_ENABLE_BEAM_DECODE_GRAPH "
    "unset), so beam decode runs eagerly."
)


def run_notes(beam_decode_graph: bool) -> list[str]:
    return RUN_NOTES + [GRAPH_ENV_NOTE if beam_decode_graph else EAGER_ENV_NOTE]


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return data


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path, name: str) -> dict[str, Any]:
    return {
        "name": name,
        "path": str(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "retention": "runner",
    }


def local_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(SHANGHAI)


def sglang_git_sha(version: str) -> str:
    """``1.0.1.dev20261215+g654c320071`` -> ``654c320071``."""
    _, _, suffix = version.partition("+g")
    if not suffix or any(character not in "0123456789abcdef" for character in suffix):
        raise ValueError(f"cannot derive a git sha from sglang version {version!r}")
    return suffix


def sweep_block(beam_width: int, input_tokens: int, batch_size: int) -> dict[str, Any]:
    # Mirrors the vllm-gr daily matrix sweep labelling: batches sweep batch size,
    # every non-1024 input length sweeps input length, the 1024 base sweeps beam width.
    if batch_size > 1:
        axis = "batch_size"
    elif input_tokens != 1024:
        axis = "input_length"
    else:
        axis = "beam_width"
    block: dict[str, Any] = {
        "axis": axis,
        "beam_width": beam_width,
        "input_tokens": input_tokens,
    }
    if batch_size > 1:
        block["batch_size"] = batch_size
    return block


def scenario_name(beam_width: int, input_tokens: int, batch_size: int) -> str:
    parts = ["RecIF video", f"sglang beam-{beam_width}", f"input-{input_tokens}"]
    if batch_size > 1:
        parts.append(f"batch-{batch_size}")
    parts.append("offline-c1")
    return " · ".join(parts)


def percentile_block(distribution: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean": distribution["mean"],
        "std": distribution.get("std"),
        "p50": distribution["p50"],
        "p90": distribution["p90"],
        "p95": distribution["p95"],
        "p99": distribution["p99"],
        "unit": "ms",
    }


def build_summary(
    data: dict[str, Any],
    environment: dict[str, Any],
    artifact_path: Path,
) -> list[tuple[str, dict[str, Any]]]:
    if data.get("schema_version") != INPUT_SCHEMA_VERSION:
        raise ValueError(
            f"{artifact_path}: schema_version must be {INPUT_SCHEMA_VERSION!r}"
        )
    model = data["model"]
    protocol = data["protocol"]
    dataset = data["dataset"]
    prompts = data.get("prompts") or {}
    sglang_version = model["sglang_version"]
    git_sha = sglang_git_sha(sglang_version)
    beam_decode_graph = BEAM_DECODE_GRAPH
    pipeline_version = SGLANG_GRAPH_PIPELINE if beam_decode_graph else SGLANG_PIPELINE
    phase_version = GRAPH_PHASE_VERSION if beam_decode_graph else PHASE_VERSION

    started = local_time(data["recorded_at"])
    date = started.date().isoformat()
    source = {
        "repository": "sglang",
        "git_sha": git_sha,
        "git_subject": f"sglang {sglang_version} ({environment['container']['image']})",
        "branch": None,
        "tracked_clean": True,
        "change_since_previous": None,
    }
    model_block = {
        "id": model["name"],
        "revision": model["revision"],
        "generation_config_source": "model",
        "weights_sha256": model.get("weights_sha256"),
        "tokenizer_sha256": model.get("tokenizer_sha256"),
        "local_path": model.get("path"),
        "trie": model["trie"],
    }
    environment_block = dict(environment)
    environment_block["runtime"] = {
        "sglang_version": sglang_version,
        "torch_version": model["torch_version"],
        "cuda_forward_compat": False,
    }
    artifact_entry = artifact(artifact_path, artifact_path.stem)
    result: list[tuple[str, dict[str, Any]]] = []
    for scenario in data["scenarios"]:
        key = scenario["key"]
        beam_width = scenario["beam_width"]
        input_tokens = scenario["input_length"]
        batch_size = scenario["batch_size"]
        samples = scenario["samples"]
        count = len(samples["e2el_ms"])
        max_new_tokens = int(scenario["max_new_tokens"])
        output_tokens = [max_new_tokens] * count
        input_tokens_list = list(samples["input_tokens"])
        completed = count
        failed = int(scenario["evidence"]["failed_groups"])
        group_times = scenario["group_times_ms"]
        duration_seconds = (sum(group_times["miss"]) + sum(group_times["hit"])) / 1000.0
        input_total = sum(input_tokens_list)
        output_total = sum(output_tokens)
        scenario_finished = local_time(scenario["recorded_at"])
        scenario_started = scenario_finished - timedelta(
            seconds=float(scenario["wall_seconds"])
        )
        metrics = scenario["metrics"]
        latency_ms = {
            "e2el": percentile_block(metrics["e2e_ms"]["beam_miss"]),
            "e2el_hit": percentile_block(metrics["e2e_ms"]["beam_hit"]),
        }
        stage_ms = metrics.get("stage_ms") or {}
        for stage_metric in SGLANG_STAGE_METRICS:
            distribution = stage_ms.get(stage_metric)
            if isinstance(distribution, dict):
                latency_ms[stage_metric] = percentile_block(distribution)
        scenario_dataset = copy.deepcopy(dataset)
        scenario_dataset.setdefault("selection", {})["sample_count"] = count
        summary = {
            "schema_version": SCHEMA_VERSION,
            "run": {
                "id": f"daily-sglang{'-graph' if beam_decode_graph else ''}-{date}-{git_sha[:8]}-{key}-c1",
                "date": date,
                "started_at": scenario_started.isoformat(),
                "finished_at": scenario_finished.isoformat(),
                "status": "success",
                "trend_eligible": True,
                "baseline_eligible": True,
                "qualification_reasons": [],
                "notes": run_notes(beam_decode_graph),
            },
            "source": source,
            "environment": environment_block,
            "model": model_block,
            "dataset": scenario_dataset,
            "scenario": {
                "key": key,
                "name": scenario_name(beam_width, input_tokens, batch_size),
                "execution_mode": "offline",
                "endpoint": "sglang.Engine.generate",
                "beam_api": "engine_generate",
                "pipeline_version": pipeline_version,
                "output_mode": "compact",
                "backend": "sglang-offline",
                "num_prompts": count,
                "max_concurrency": 1,
                "request_rate": "sequential",
                "beam_search": True,
                "n": beam_width,
                "batch_size": batch_size,
                "input_tokens_target": input_tokens,
                "input_tokens_observed": {
                    "min": min(input_tokens_list),
                    "mean": input_total / count,
                    "max": max(input_tokens_list),
                },
                "sweep": sweep_block(beam_width, input_tokens, batch_size),
                "warmup_requests": int(protocol["warmup_groups"]),
                "server_args": {
                    "engine": "sglang",
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                    "temperature": 0,
                    "trie_constraint": False,
                    "beam_decode_graph": beam_decode_graph,
                    "server_env": dict(SERVER_ENV),
                },
                "benchmark_args": {
                    "phase_definition": {"version": phase_version},
                    "measurement_mode": "canonical",
                    "max_tokens": max_new_tokens,
                    "generated_steps": max_new_tokens,
                    "cache_protocol": protocol["sequence"],
                    "warmup_groups": int(protocol["warmup_groups"]),
                    "timing": protocol["timing"],
                },
                "evidence": scenario["evidence"],
            },
            "results": {
                "requests": {"completed": completed, "failed": failed},
                "duration_seconds": duration_seconds,
                "tokens": {
                    "input_total": input_total,
                    "output_total": output_total,
                    "output_semantics": "single-sequence",
                },
                "throughput": {
                    "requests_per_second": completed / duration_seconds,
                    "output_tokens_per_second": output_total / duration_seconds,
                    "total_tokens_per_second": (input_total + output_total)
                    / duration_seconds,
                },
                "latency_ms": latency_ms,
                "samples": {
                    "e2el_ms": list(samples["e2el_ms"]),
                    "e2el_hit_ms": list(samples["e2el_hit_ms"]),
                    "input_tokens": input_tokens_list,
                    "output_tokens": output_tokens,
                    "sample_id": list(samples["sample_id"]),
                },
            },
            "artifacts": [artifact_entry],
            "protocol": {
                "name": protocol["name"],
                "constraint": protocol["constraint"],
                "beam": protocol["beam"],
                "sequence": protocol["sequence"],
                "timing": protocol["timing"],
                "batch_grouping": protocol["batch_grouping"],
                "warmup_groups": protocol["warmup_groups"],
                "server_env": dict(SERVER_ENV),
                "prompts": {
                    "manifest_schema": prompts.get("manifest_schema"),
                    "sample_parquet": prompts.get("sample_parquet"),
                    "sample_parquet_sha256": prompts.get("sample_parquet_sha256"),
                    "template": prompts.get("template"),
                    "enable_thinking": prompts.get("enable_thinking"),
                    "input_tokens_observed": prompts.get("input_tokens_observed"),
                    "engine_prompt_tokens": prompts.get("engine_prompt_tokens"),
                    "engine_prompt_suffix_token": prompts.get(
                        "engine_prompt_suffix_token"
                    ),
                },
            },
        }
        result.append((key, summary))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="sglang.onerec.e2e.unconstrained.v1 result (repeatable; e.g. main)",
    )
    parser.add_argument(
        "--input-b8",
        type=Path,
        action="append",
        default=[],
        help="optional sglang.onerec.e2e.unconstrained.v1 b8 result (repeatable)",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/sglang"))
    parser.add_argument("--environment-json", type=Path, default=None)
    args = parser.parse_args()

    environment = dict(DEFAULT_ENVIRONMENT)
    if args.environment_json is not None:
        environment.update(load_json(args.environment_json))

    inputs = list(args.input) + list(args.input_b8)
    by_date: dict[str, list[dict[str, Any]]] = {}
    for input_path in inputs:
        data = load_json(input_path)
        for key, summary in build_summary(data, environment, input_path):
            by_date.setdefault(summary["run"]["date"], []).append(summary)

    written = 0
    for date, summaries in sorted(by_date.items()):
        folder = args.output / "L20" / date
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / UNCONSTRAINED_NAME
        document = {
            "schema_version": UNCONSTRAINED_SCHEMA_VERSION,
            "run_date": date,
            "scenarios": summaries,
        }
        path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written += len(summaries)
        print(f"{date}: {path} ({len(summaries)} scenarios)")
    print(f"wrote {written} sglang summaries under {args.output}")


if __name__ == "__main__":
    main()

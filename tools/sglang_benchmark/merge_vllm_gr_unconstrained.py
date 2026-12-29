#!/usr/bin/env python3
"""Merge the vllm-gr unconstrained E2E main and b8 artifacts into one dashboard file.

The vllm-gr benchmark writes one ``vllm-gr.onerec.unconstrained.e2e.v1``
artifact per matrix batch:

* ``unconstrained-main.json`` - the 57-scenario main matrix, and
* ``unconstrained-b8.json``   - the two batch-8 scenarios.

The comparison page expects a single ``vllm-gr-unconstrained-e2e.json`` holding
the main plus batch-8 scenarios and a ``run_date``. This tool concatenates the
scenarios in main-then-b8 order, pins ``run_date`` to the Asia/Shanghai date of
the main artifact's ``recorded_at``, and writes it to
``runs/vllm-gr-unconstrained/L20/<date>/vllm-gr-unconstrained-e2e.json``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "vllm-gr.onerec.unconstrained.e2e.v1"
OUTPUT_NAME = "vllm-gr-unconstrained-e2e.json"
SHANGHAI = timezone(timedelta(hours=8))


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version must be {SCHEMA_VERSION!r}")
    return data


def local_date(value: str) -> str:
    """Return the Asia/Shanghai date of an ISO timestamp."""
    return (
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        .astimezone(SHANGHAI)
        .date()
        .isoformat()
    )


def merge_documents(inputs: list[dict[str, Any]]) -> dict[str, Any]:
    if not inputs:
        raise ValueError("no input artifacts were provided")
    main = inputs[0]
    scenarios: list[dict[str, Any]] = []
    seen: set[str] = set()
    for data in inputs:
        if data.get("model") != main.get("model"):
            raise ValueError("unconstrained artifacts disagree about the model")
        for scenario in data.get("scenarios", []):
            key = scenario["key"]
            if key in seen:
                raise ValueError(f"duplicate scenario key {key!r}")
            seen.add(key)
            scenarios.append(scenario)
    recorded_at = main.get("recorded_at")
    if not recorded_at:
        raise ValueError("recorded_at is missing")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_date": local_date(recorded_at),
        "recorded_at": recorded_at,
        "model": main.get("model"),
        "prompts_dir": main.get("prompts_dir"),
        "scenarios": scenarios,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="vllm-gr unconstrained main artifact (repeatable; the first is main)",
    )
    parser.add_argument(
        "--input-b8",
        type=Path,
        action="append",
        default=[],
        help="optional vllm-gr unconstrained b8 artifact (repeatable)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/vllm-gr-unconstrained")
    )
    args = parser.parse_args()

    paths = list(args.input) + list(args.input_b8)
    documents = [load_json(path) for path in paths]
    payload = merge_documents(documents)
    date = payload["run_date"]
    folder = args.output / "L20" / date
    folder.mkdir(parents=True, exist_ok=True)
    output_path = folder / OUTPUT_NAME
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(payload['scenarios'])} scenarios to {output_path}")


if __name__ == "__main__":
    main()

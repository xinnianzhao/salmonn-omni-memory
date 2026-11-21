#!/usr/bin/env python3
"""Compute exact-ID paired deltas between adaptive and eta-zero rollouts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any, Mapping

from analyze_memory_qa_diagnostic import paired_delta


def parse_args() -> argparse.Namespace:
    """Parse one scored JSONL file and the two model labels to compare."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--adaptive-model", required=True)
    parser.add_argument("--eta0-model", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--strict-field",
        help="Optional boolean per-sample field defining a strict subset.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260817)
    return parser.parse_args()


def read_grouped(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Index scored rows by model and sample ID with duplicate validation."""

    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with path.resolve().open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            model = str(row.get("model_name") or "").strip()
            sample_id = str(row.get("id") or "").strip()
            if not model or not sample_id or sample_id in grouped[model]:
                raise ValueError(f"Invalid row at {path}:{line_number}")
            grouped[model][sample_id] = row
    return dict(grouped)


def summarize_pair(
    adaptive: Mapping[str, Mapping[str, Any]],
    eta0: Mapping[str, Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    generator: random.Random,
) -> dict[str, Any]:
    """Report adaptive-minus-static effects for every shared numeric metric."""

    if set(adaptive) != set(eta0) or not adaptive:
        raise ValueError("Paired systems must cover the same non-empty ID set")
    preferred_metrics = (
        "judge_score",
        "token_f1",
        "rouge_l_f1",
        "all_answer_spans_recalled",
        "any_answer_span_recalled",
    )
    metrics = [
        metric
        for metric in preferred_metrics
        if all(
            isinstance(rows[sample_id].get(metric), (int, float))
            for rows in (adaptive, eta0)
            for sample_id in rows
        )
    ]
    return {
        "samples": len(adaptive),
        "adaptive_means": {
            metric: sum(float(row[metric]) for row in adaptive.values()) / len(adaptive)
            for metric in metrics
        },
        "eta0_means": {
            metric: sum(float(row[metric]) for row in eta0.values()) / len(eta0)
            for metric in metrics
        },
        "adaptive_minus_eta0": {
            metric: paired_delta(
                adaptive,
                eta0,
                metric,
                bootstrap_samples,
                generator,
            )
            for metric in metrics
        },
    }


def main() -> None:
    """Write all-sample and optional strict-subset paired diagnostics."""

    args = parse_args()
    grouped = read_grouped(args.input_jsonl)
    if args.adaptive_model not in grouped or args.eta0_model not in grouped:
        raise KeyError("The requested adaptive or eta-zero model is missing")
    adaptive = grouped[args.adaptive_model]
    eta0 = grouped[args.eta0_model]
    generator = random.Random(args.seed)
    subsets: dict[str, Any] = {
        "all": summarize_pair(
            adaptive,
            eta0,
            bootstrap_samples=args.bootstrap_samples,
            generator=generator,
        )
    }
    if args.strict_field:
        strict_ids = {
            sample_id
            for sample_id, row in adaptive.items()
            if bool(row.get(args.strict_field))
        }
        subsets[args.strict_field] = summarize_pair(
            {sample_id: adaptive[sample_id] for sample_id in strict_ids},
            {sample_id: eta0[sample_id] for sample_id in strict_ids},
            bootstrap_samples=args.bootstrap_samples,
            generator=generator,
        )
    payload = {
        "schema_version": "salmonn_omni_eta0_paired_v1",
        "adaptive_model": args.adaptive_model,
        "eta0_model": args.eta0_model,
        "bootstrap_samples": args.bootstrap_samples,
        "subsets": subsets,
    }
    output = args.output_json.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

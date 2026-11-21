#!/usr/bin/env python3
"""Aggregate paired LongMemEval eta versus eta=0 five-point judgments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_judge.score_longmemeval_five_point import percentile, read_jsonl, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eta-rollout", type=Path, required=True)
    parser.add_argument("--eta-judgment", type=Path, required=True)
    parser.add_argument("--eta0-rollout", type=Path, required=True)
    parser.add_argument("--eta0-judgment", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eta_rollout = read_jsonl(args.eta_rollout)
    eta_judgment = read_jsonl(args.eta_judgment)
    eta0_rollout = read_jsonl(args.eta0_rollout)
    eta0_judgment = read_jsonl(args.eta0_judgment)
    ids = set(eta_rollout)
    if not (
        ids == set(eta_judgment) == set(eta0_rollout) == set(eta0_judgment)
        and len(ids) == args.expected_count
    ):
        raise ValueError("Eta artifacts do not cover identical expected IDs")
    ordered = sorted(ids)
    deltas = [
        int(eta_judgment[item]["score"])
        - int(eta0_judgment[item]["score"])
        for item in ordered
    ]
    generator = random.Random(20260908)
    bootstrap = [
        sum(deltas[generator.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(args.bootstrap_samples)
    ]
    payload = {
        "schema_version": "longmemeval_eta_ablation_v1",
        "judge_protocol": "ContextDialog 1--5 rubric with Qwen3-32B",
        "eta": summarize(eta_rollout, eta_judgment),
        "eta0": summarize(eta0_rollout, eta0_judgment),
        "paired_eta_minus_eta0": {
            "mean_score_delta": sum(deltas) / len(deltas),
            "bootstrap_95ci": [
                percentile(bootstrap, 0.025),
                percentile(bootstrap, 0.975),
            ],
            "wins": sum(value > 0 for value in deltas),
            "ties": sum(value == 0 for value in deltas),
            "losses": sum(value < 0 for value in deltas),
        },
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

#!/usr/bin/env python3
"""Aggregate paired LongMemEval 1--5 rubric judgments."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-rollout", type=Path, required=True)
    parser.add_argument("--source-judgment", type=Path, required=True)
    parser.add_argument("--ttt-rollout", type=Path, required=True)
    parser.add_argument("--ttt-judgment", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=64)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    return parser.parse_args()


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.resolve().open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = str(row["question_id"])
            if question_id in rows:
                raise ValueError(f"Duplicate question ID in {path}: {question_id}")
            rows[question_id] = row
    return rows


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(
    rollouts: dict[str, dict[str, Any]],
    judgments: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    scores = [int(judgments[item]["score"]) for item in sorted(rollouts)]
    by_type: dict[str, list[int]] = defaultdict(list)
    for question_id, rollout in rollouts.items():
        by_type[str(rollout["question_type"])].append(
            int(judgments[question_id]["score"])
        )
    return {
        "samples": len(scores),
        "mean_score_1_to_5": sum(scores) / len(scores),
        "score_distribution": dict(sorted(Counter(map(str, scores)).items())),
        "score_at_least_4_rate": sum(value >= 4 for value in scores) / len(scores),
        "score_5_rate": sum(value == 5 for value in scores) / len(scores),
        "by_question_type": {
            task: {
                "samples": len(values),
                "mean_score_1_to_5": sum(values) / len(values),
                "score_at_least_4_rate": sum(value >= 4 for value in values)
                / len(values),
            }
            for task, values in sorted(by_type.items())
        },
    }


def main() -> None:
    args = parse_args()
    source_rollout = read_jsonl(args.source_rollout)
    source_judgment = read_jsonl(args.source_judgment)
    ttt_rollout = read_jsonl(args.ttt_rollout)
    ttt_judgment = read_jsonl(args.ttt_judgment)
    ids = set(source_rollout)
    if not (
        ids == set(source_judgment) == set(ttt_rollout) == set(ttt_judgment)
        and len(ids) == args.expected_count
    ):
        raise ValueError("Five-point artifacts do not cover identical expected IDs")
    ordered = sorted(ids)
    deltas = [
        int(ttt_judgment[item]["score"])
        - int(source_judgment[item]["score"])
        for item in ordered
    ]
    generator = random.Random(20260825)
    bootstrap = [
        sum(deltas[generator.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(args.bootstrap_samples)
    ]
    payload = {
        "schema_version": "longmemeval_contextdialog_five_point_score_v1",
        "judge_protocol": (
            "The same ContextDialog 1--5 rubric and Qwen3-32B judge used by "
            "Eval500/ContextDialog reporting."
        ),
        "source": summarize(source_rollout, source_judgment),
        "ttt": summarize(ttt_rollout, ttt_judgment),
        "paired_ttt_minus_source": {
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

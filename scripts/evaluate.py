#!/usr/bin/env python3
"""One checked rollout/judge entry point for three models and two benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from salmonn_omni_ttt.paths import training_output_path

PREFIXES = {
    "full": "handoff_full",
    "fixed": "handoff_fixed",
    "replay": "handoff_full_replay",
}


def commands(args, work_dir: str = "<temporary-audio-directory>") -> list[list[str]]:
    """Pure command planning is tested without GPUs, data, or a Qwen server."""
    python = sys.executable
    checkpoint = str(
        args.checkpoint or training_output_path(args.variant) / "memory_state.pt"
    )
    config = f"configs/eval/{args.variant}.yaml"
    root = args.output_root or Path(f"artifacts/eval/{args.dataset}/{args.variant}")
    expected = 497 if args.dataset == "gigaspeech" else 100
    prefix = PREFIXES[args.variant]

    def prediction(mode):
        return str(root / f"{prefix}_{mode}/predictions.jsonl")

    def validate(mode):
        return [
            python,
            "scripts/validate_handoff_evaluation.py",
            "predictions",
            "--input",
            prediction(mode),
            "--expected-count",
            str(expected),
            "--checkpoint",
            checkpoint,
            "--model-name",
            f"{prefix}_{mode}",
            "--prefix-mode",
            "ttt" if mode == "eta" else "ttt_no_inner_update",
        ]

    if args.action == "rollout":
        mode = args.condition
        script = (
            "rollout_gigaspeech.py"
            if args.dataset == "gigaspeech"
            else "rollout_longmemeval_causal.py"
        )
        rollout = [
            python,
            f"scripts/{script}",
            "--config",
            config,
            "--memory-checkpoint",
            checkpoint,
            "--model-name",
            f"{prefix}_{mode}",
            "--memory-prefix-mode",
            "ttt" if mode == "eta" else "ttt_no_inner_update",
            "--output-jsonl",
            prediction(mode),
            "--max-answer-tokens",
            "128",
        ]
        if args.dataset == "longmemeval":
            rollout += [
                "--speech-plan",
                "data/longmemeval/pilot100/prepared/speech_plan.json",
                "--audio-root",
                "data/longmemeval/pilot100/speech",
                "--work-dir",
                work_dir,
                "--limit",
                "100",
            ]
        return [
            [
                python,
                "scripts/validate_handoff_evaluation.py",
                "setup",
                "--config",
                config,
                "--checkpoint",
                checkpoint,
            ],
            rollout,
            validate(mode),
        ]

    evaluation = root / (
        "evaluation" if args.dataset == "gigaspeech" else "evaluation/five_point"
    )
    result = [validate(mode) for mode in ("eta", "eta0")]
    judge = (
        "judge_gigaspeech.py"
        if args.dataset == "gigaspeech"
        else "judge_longmemeval_five_point.py"
    )
    judgments = {
        m: str(evaluation / f"judgments/{prefix}_{m}.jsonl") for m in ("eta", "eta0")
    }
    for mode in ("eta", "eta0"):
        result.append(
            [
                python,
                f"llm_judge/{judge}",
                "--input-jsonl",
                prediction(mode),
                "--output-jsonl",
                judgments[mode],
                "--expected-count",
                str(expected),
                "--base-url",
                args.base_url,
                "--model",
                args.judge_model,
                "--concurrency",
                "4",
            ]
        )
    if args.dataset == "gigaspeech":
        score = [python, "llm_judge/score_duplex_rollout_qa.py"]
        for mode in ("eta", "eta0"):
            score += [
                "--input",
                f"{prefix}_{mode}={prediction(mode)}",
                "--judgment",
                f"{prefix}_{mode}={judgments[mode]}",
            ]
        result += [
            score
            + [
                "--output-json",
                str(evaluation / "metrics.json"),
                "--per-sample-jsonl",
                str(evaluation / "per_sample.jsonl"),
            ],
            [
                python,
                "llm_judge/analyze_eta0_paired.py",
                "--input-jsonl",
                str(evaluation / "per_sample.jsonl"),
                "--adaptive-model",
                f"{prefix}_eta",
                "--eta0-model",
                f"{prefix}_eta0",
                "--output-json",
                str(evaluation / "paired_eta_vs_eta0.json"),
            ],
        ]
    else:
        result.append(
            [
                python,
                "llm_judge/score_longmemeval_eta_ablation.py",
                "--eta-rollout",
                prediction("eta"),
                "--eta-judgment",
                judgments["eta"],
                "--eta0-rollout",
                prediction("eta0"),
                "--eta0-judgment",
                judgments["eta0"],
                "--expected-count",
                str(expected),
                "--output-json",
                str(evaluation / "metrics.json"),
            ]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rollout", "judge"))
    parser.add_argument("--variant", choices=tuple(PREFIXES), required=True)
    parser.add_argument(
        "--dataset", choices=("gigaspeech", "longmemeval"), required=True
    )
    parser.add_argument("--condition", choices=("eta", "eta0"), default="eta")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--judge-model", default="qwen3-32b-judge")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        import shlex

        for command in commands(args):
            print(shlex.join(command))
        return
    # tempfile owns cleanup of only this job's uniquely named audio directory.
    with tempfile.TemporaryDirectory(prefix="salmonn-lme-") as work:
        for command in commands(args, work):
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

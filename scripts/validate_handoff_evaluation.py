#!/usr/bin/env python3
"""Guard paired handoff evaluations against setup drift and failed rollouts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salmonn_omni_ttt.config import (  # noqa: E402
    DataConfig,
    MemoryConfig,
    ModelConfig,
    load_experiment_config,
)


def training_config(checkpoint: Path) -> dict:
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"Missing or empty checkpoint: {checkpoint}")
    manifest = checkpoint.parent / "run_manifest.json"
    return json.loads(manifest.read_text())["config"]


def validate_setup(config_path: Path, checkpoint: Path) -> dict:
    config = load_experiment_config(str(config_path))
    saved = training_config(checkpoint)
    mismatches = []
    for section, constructor in (
        ("memory", MemoryConfig),
        ("model", ModelConfig),
        ("data", DataConfig),
    ):
        # Populate new optional fields with legacy-compatible defaults when
        # validating a checkpoint trained before those fields were introduced.
        expected = asdict(constructor(**saved[section]))
        actual = asdict(getattr(config, section))
        for key, value in expected.items():
            if section == "data" and key in {"dataset_dir", "timeline_manifest", "stream_manifest"}:
                continue
            if json.dumps(actual[key]) != json.dumps(value):
                mismatches.append(
                    f"{section}.{key}: eval={actual[key]!r}, train={value!r}"
                )
    if config.setup.id != saved["setup"]["id"]:
        mismatches.append("setup.id differs from training")
    if config.training.train_speech_adapter != saved['training'].get('train_speech_adapter', False):
        mismatches.append('training.train_speech_adapter differs from training')
    if mismatches:
        raise ValueError("Evaluation/training mismatch: " + "; ".join(mismatches))
    return {
        "stage": "setup_validated",
        "checkpoint": str(checkpoint.resolve()),
        "commit_policy": config.memory.commit_policy,
        "eta_base": config.memory.eta_base,
        "history_replay_weight": config.memory.history_replay_weight,
        "fast_weight_fp32": config.memory.fast_weight_fp32,
    }


def validate_predictions(
    input_path: Path,
    expected_count: int,
    checkpoint: Path,
    model_name: str,
    prefix_mode: str,
) -> dict:
    if prefix_mode not in {"ttt", "ttt_no_inner_update"}:
        raise ValueError(f"Unsupported paired evaluation mode: {prefix_mode}")
    saved = training_config(checkpoint)
    expected_eta = (
        0.0 if prefix_mode == "ttt_no_inner_update" else saved["memory"]["eta_base"]
    )
    seen = set()
    count = 0
    with input_path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("id", row.get("question_id"))
            if not sample_id or sample_id in seen:
                raise ValueError(
                    f"Line {line_number}: missing or duplicate sample ID {sample_id!r}"
                )
            seen.add(sample_id)
            if row.get("status") != "ok":
                raise ValueError(f"Sample {sample_id}: status={row.get('status')!r}")
            for key, expected in (
                ("model_name", model_name),
                ("memory_prefix_mode", prefix_mode),
            ):
                if row.get(key) != expected:
                    raise ValueError(
                        f"Sample {sample_id}: unexpected {key}={row.get(key)!r}"
                    )
            if Path(row.get("checkpoint", "")).resolve() != checkpoint.resolve():
                raise ValueError(f"Sample {sample_id}: checkpoint differs")
            eta = row.get("memory", {}).get("effective_eta_base")
            if not isinstance(eta, (int, float)) or not math.isclose(
                eta, expected_eta, abs_tol=1e-12
            ):
                raise ValueError(
                    f"Sample {sample_id}: effective_eta_base={eta!r}, expected={expected_eta}"
                )
            # An empty answer is a legitimate model failure to score, unlike a
            # runtime error or a missing prediction field.
            if not isinstance(row.get("prediction", row.get("hypothesis")), str):
                raise ValueError(f"Sample {sample_id}: missing text prediction")
            count += 1
    if count != expected_count:
        raise ValueError(
            f"Expected {expected_count} successful predictions, found {count}"
        )
    return {
        "stage": "predictions_validated",
        "model": model_name,
        "count": count,
        "eta_base": expected_eta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup")
    setup.add_argument("--config", type=Path, required=True)
    setup.add_argument("--checkpoint", type=Path, required=True)
    predictions = commands.add_parser("predictions")
    predictions.add_argument("--input", type=Path, required=True)
    predictions.add_argument("--expected-count", type=int, required=True)
    predictions.add_argument("--checkpoint", type=Path, required=True)
    predictions.add_argument("--model-name", required=True)
    predictions.add_argument(
        "--prefix-mode", choices=("ttt", "ttt_no_inner_update"), required=True
    )
    args = parser.parse_args()
    if args.command == "setup":
        result = validate_setup(args.config, args.checkpoint)
    else:
        result = validate_predictions(
            args.input,
            args.expected_count,
            args.checkpoint,
            args.model_name,
            args.prefix_mode,
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()

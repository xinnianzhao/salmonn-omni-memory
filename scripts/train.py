#!/usr/bin/env python3
"""Launch causal answer-only training from a YAML configuration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salmonn_omni_ttt.config import load_experiment_config
from salmonn_omni_ttt.training import run_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    run_training(load_experiment_config(arguments.config))


if __name__ == "__main__":
    main()

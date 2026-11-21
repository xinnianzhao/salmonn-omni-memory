#!/usr/bin/env python3
"""Validate an experiment config without importing the model stack."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salmonn_omni_ttt.config import config_to_dict, load_experiment_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    arguments = parser.parse_args()
    config = load_experiment_config(arguments.config)
    print(json.dumps(config_to_dict(config), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Shared checkpoint storage policy for training, evaluation, and result export."""

from __future__ import annotations

import os
from pathlib import Path

# Relative default keeps the repository self-contained; point
# SALMONN_CHECKPOINT_ROOT at persistent storage for real runs.
DEFAULT_CHECKPOINT_ROOT = Path("checkpoints/runs")


def checkpoint_root() -> Path:
    """Readers on another machine may choose their own persistent storage root."""
    value = os.environ.get("SALMONN_CHECKPOINT_ROOT")
    if value is not None and not value.strip():
        raise ValueError("SALMONN_CHECKPOINT_ROOT must not be empty")
    return Path(value or DEFAULT_CHECKPOINT_ROOT).expanduser().resolve()


def training_output_path(value: str = "train") -> Path:
    """Resolve relative run names under checkpoint_root, not the working tree."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    root = checkpoint_root()
    resolved = (root / path).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(
            "Relative training.output_dir must name a run inside the checkpoint root"
        )
    return resolved

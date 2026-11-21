"""Shared Weights & Biases configuration for training and diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from .config import ExperimentConfig, config_to_dict


def configure_wandb_environment(config: ExperimentConfig) -> None:
    """Apply the checked-in W&B settings before Trainer imports integrations."""

    settings = config.wandb
    mode = settings.mode if settings.enabled else "disabled"
    directory = Path(settings.directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_PROJECT"] = settings.project
    os.environ["WANDB_MODE"] = mode
    os.environ["WANDB_DIR"] = str(directory)
    os.environ["WANDB_LOG_MODEL"] = "true" if settings.log_model else "false"
    if settings.entity:
        os.environ["WANDB_ENTITY"] = settings.entity
    if settings.group:
        os.environ["WANDB_RUN_GROUP"] = settings.group


def initialize_wandb_run(
    config: ExperimentConfig,
    *,
    job_type: str,
    run_name: Optional[str] = None,
    extra_config: Optional[dict[str, Any]] = None,
) -> Any:
    """Create one explicitly configured W&B run and return its handle."""

    configure_wandb_environment(config)
    if not config.wandb.enabled or config.wandb.mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B is enabled but the wandb package is unavailable"
        ) from exc

    run_config = config_to_dict(config)
    if extra_config:
        run_config["diagnostic"] = extra_config
    return wandb.init(
        project=config.wandb.project,
        entity=config.wandb.entity,
        name=run_name or config.name,
        group=config.wandb.group,
        job_type=job_type,
        tags=list(config.wandb.tags),
        config=run_config,
        dir=str(Path(config.wandb.directory).expanduser().resolve()),
        mode=config.wandb.mode,
        settings=wandb.Settings(init_timeout=120),
    )

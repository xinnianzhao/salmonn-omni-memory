"""Compact TTT/reader exports, including speech adapter in its opt-in ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from torch import nn
from ..integration.speech_adapter import is_speech_adapter_parameter, speech_adapter_enabled


def _is_memory_key(name: str) -> bool:
    return (
        "memory_manager." in name
        or name.startswith("prefix_packer.")
        or (name.startswith("base_model.") and "lora_" in name and ".memory." in name)
    )


def save_memory_checkpoint(model: nn.Module, output_path: str) -> None:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if _is_memory_key(name) or (speech_adapter_enabled(model) and is_speech_adapter_parameter(name))
    }
    if not state:
        raise RuntimeError("No TTT or memory-LoRA weights were found for export")
    torch.save({"format_version": 1, "train_speech_adapter": speech_adapter_enabled(model),
                "state_dict": state}, path)


def load_memory_checkpoint(model: nn.Module, checkpoint_path: str) -> None:
    path = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise TypeError("The memory checkpoint has an unsupported format")
    state: Dict[str, torch.Tensor] = payload["state_dict"]
    invalid = sorted(name for name in state if not (_is_memory_key(name) or is_speech_adapter_parameter(name)))
    if invalid:
        raise ValueError("The checkpoint contains non-memory weights")
    current = model.state_dict()
    adapter_keys = {name for name in current if is_speech_adapter_parameter(name)}
    supplied_adapter = {name for name in state if is_speech_adapter_parameter(name)}
    if speech_adapter_enabled(model) or payload.get('train_speech_adapter') or supplied_adapter:
        if not adapter_keys or supplied_adapter != adapter_keys:
            raise KeyError("Trainable speech-adapter checkpoint is missing LayerNorm/MLP weights")
    if len(getattr(getattr(model, "memory_manager", None), "writer_managers", ())) > 1:
        # ABLATION SAFETY: never silently leave one dual writer randomly
        # initialized when loading an incomplete/shared checkpoint.
        missing = sorted(name for name in current if _is_memory_key(name) and name not in state)
        if missing:
            raise KeyError("Dual-TTT checkpoint is incomplete: " + ", ".join(missing[:8]))
    missing_from_model = sorted(set(state).difference(current))
    if missing_from_model:
        raise KeyError(
            "Checkpoint keys are not present in the model: %s"
            % ", ".join(missing_from_model[:8])
        )
    shape_mismatches = sorted(
        name for name, tensor in state.items() if current[name].shape != tensor.shape
    )
    if shape_mismatches:
        raise ValueError(
            "Checkpoint tensor shapes do not match: %s"
            % ", ".join(shape_mismatches[:8])
        )
    model.load_state_dict(state, strict=False)

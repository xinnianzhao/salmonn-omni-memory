"""Original-adapter merge and isolated memory-LoRA installation."""

from __future__ import annotations

from typing import List

from torch import nn

from ..config import ExperimentConfig
from .speech_adapter import speech_adapter_enabled


def install_memory_lora(base_model: nn.Module, config: ExperimentConfig) -> nn.Module:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise RuntimeError("PEFT is required to install the memory LoRA") from exc

    decoder = base_model.model
    if config.model.merge_original_lora:
        if not hasattr(decoder, "merge_and_unload"):
            raise TypeError(
                "The upstream decoder does not expose merge_and_unload for the original LoRA"
            )
        decoder = decoder.merge_and_unload()

    for parameter in base_model.parameters():
        parameter.requires_grad_(False)

    memory_lora = LoraConfig(
        r=config.model.memory_lora_rank,
        lora_alpha=config.model.memory_lora_alpha,
        lora_dropout=config.model.memory_lora_dropout,
        target_modules=list(config.model.memory_lora_targets),
        task_type=TaskType.CAUSAL_LM,
    )
    decoder = get_peft_model(decoder, memory_lora, adapter_name="memory")
    decoder.set_adapter("memory")
    base_model.model = decoder
    base_model.backbone_setting = [
        "lora",
        str(config.model.memory_lora_rank),
        str(config.model.memory_lora_alpha),
        str(config.model.memory_lora_dropout),
    ]
    trainable = [
        name
        for name, parameter in base_model.named_parameters()
        if parameter.requires_grad and "lora_" in name
    ]
    if not trainable:
        raise RuntimeError("No trainable memory-LoRA parameters were installed")
    return base_model


def configure_training_parameters(
    model: nn.Module,
) -> List[str]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # STAGE-2 INTERFACE (Video-SALMONN-S-style reader adaptation): only the
    # EXISTING decoder memory LoRA receives outer QA gradients. W0, Q/K/V/O,
    # long-span projections, normalization, gates and delimiters stay frozen.
    # DETACHED still performs the usual nonzero-eta inner fast-state updates;
    # it removes the multi-hour meta-gradient graph, not the memory mechanism.
    if model.experiment_config.training.parameter_policy == "reader_only":
        from ..memory.types import UpdateMode
        if model.memory_manager is None:
            raise ValueError("reader_only requires a TTT manager")
        for name, parameter in model.base_model.named_parameters():
            if "lora_" in name and ".memory." in name:
                parameter.requires_grad_(True)
        actual = [name for name, p in model.named_parameters() if p.requires_grad]
        if not actual or any(not (name.startswith("base_model.")
                                  and "lora_" in name and ".memory." in name)
                             for name in actual):
            raise RuntimeError("reader_only must optimize decoder memory LoRA exclusively")
        model.set_update_mode(UpdateMode.DETACHED)
        return actual

    # DOMAIN-ADAPTATION ABLATION: these are outer-learned initial conditions,
    # inner normalization and input-dependent step-size gates. Per-conversation
    # fast states remain ephemeral and are reset by DuplexMemorySession.
    if model.experiment_config.training.parameter_policy == "ttt_dynamics":
        names = ("initial_w1", "initial_b1", "initial_w2", "initial_b2",
                 "inner_norm_weight", "inner_norm_bias", "eta_weight", "eta_bias")
        if model.memory_manager is None:
            raise ValueError("TTT dynamics training requires a TTT manager")
        selected = set()
        for manager in model.memory_manager.writer_managers:
            for name in names:
                parameter = getattr(manager.ttt, name)
                parameter.requires_grad_(True)
                selected.add(id(parameter))
        actual = [n for n,p in model.named_parameters() if p.requires_grad]
        expected = {n for n,p in model.named_parameters() if id(p) in selected}
        if set(actual) != expected:
            raise RuntimeError("Unexpected parameters in TTT dynamics optimizer")
        return actual

    for name, parameter in model.base_model.named_parameters():
        if "lora_" in name and ".memory." in name:
            parameter.requires_grad_(True)
    if model.setup_spec.uses_delimiters:
        model.prefix_packer.requires_grad_(True)
    for manager_name in (
        "memory_manager",
        "audio_memory_manager",
        "text_memory_manager",
    ):
        manager = getattr(model, manager_name, None)
        if manager is not None:
            manager.requires_grad_(True)

    # ABLATION: reuse the pretrained LayerNorm + frame-stacking MLP. No new
    # compressor, encoder LoRA, or acoustic-clock change is introduced.
    if speech_adapter_enabled(model):
        for name in ("ln_speech", "speech_enc_llm_proj"):
            module = getattr(model.base_model, name, None)
            if module is None:
                raise ValueError(f"Upstream model has no speech adapter module {name}")
            module.requires_grad_(True)
        if any(p.requires_grad for p in model.base_model.speech_encoder.parameters()):
            raise RuntimeError("The speech encoder must remain frozen")

    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not any("lora_" in name for name in trainable):
        raise RuntimeError("The memory LoRA is not trainable after configuration")
    if model.setup_spec.uses_ttt and not any(
        "memory_manager." in name for name in trainable
    ):
        raise RuntimeError("One-stage training requires trainable TTT parameters")
    return trainable

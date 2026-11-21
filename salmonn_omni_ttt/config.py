"""Typed experiment configuration and cross-component validation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

from .paths import training_output_path


@dataclass(frozen=True)
class UpstreamConfig:
    source_dir: str
    checkpoint: str
    architecture_config: str
    base_model: Optional[str] = None
    cosyvoice_model: Optional[str] = None
    # Local pengzhendong/wetext snapshot used by CosyVoice text normalization.
    # Providing this path keeps multi-rank startup independent of ModelScope.
    wetext_model: Optional[str] = None
    # Native Llama-3.1 multimodal checkpoints need their own RoPE/vocabulary,
    # not the old Llama-3 config. Default preserves all existing experiments.
    checkpoint_loader: str = "upstream"


@dataclass(frozen=True)
class SetupSpec:
    """Immutable behavior assigned to one experiment setup number."""

    setup_id: int
    key: str
    description: str
    prefix_source: str
    memory_architecture: str
    retain_state_tokens: bool

    @property
    def uses_prefix(self) -> bool:
        return self.prefix_source != "none"

    @property
    def uses_delimiters(self) -> bool:
        """Whether the inserted sequence needs learned memory boundaries."""

        return self.prefix_source not in {"none", "raw_tail"}

    @property
    def uses_ttt(self) -> bool:
        return self.memory_architecture != "none"


SETUP_SPECS: Dict[int, SetupSpec] = {
    1: SetupSpec(
        1,
        "latest_180s_only",
        "Latest raw-history window without a long-term prefix",
        "none",
        "none",
        False,
    ),
    4: SetupSpec(
        4,
        "shared_ttt_state_removed",
        "Shared audio/text TTT with dense state tokens removed",
        "ttt",
        "shared",
        False,
    ),
}


@dataclass(frozen=True)
class SetupConfig:
    id: int = 4
    # ABLATION INTERFACE: keep setup 4's causal/state-filtering contract while
    # replacing the shared writer/pool with two modality-isolated writers.
    ttt_architecture: str = "shared"

    @property
    def spec(self) -> SetupSpec:
        try:
            spec = SETUP_SPECS[self.id]
        except KeyError as exc:
            raise ValueError(
                "Supported setup.id values are 1 (source) and 4 (shared TTT)"
            ) from exc
        if self.ttt_architecture not in {"shared", "dual"}:
            raise ValueError("setup.ttt_architecture must be 'shared' or 'dual'")
        if self.ttt_architecture == "dual":
            if self.id != 4:
                raise ValueError("Dual TTT requires setup 4's filtered write stream")
            return replace(spec, key="dual_ttt_state_removed",
                           description="Independent audio/text TTT, chronologically merged prefix",
                           memory_architecture="dual")
        return spec


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int = 4096
    max_position_embeddings: int = 8192
    # Upstream SALMONN outer-loss coefficient.  ``None`` preserves the value
    # stored in the upstream architecture config.
    tts_loss_weight: Optional[float] = None
    memory_lora_rank: int = 32
    memory_lora_alpha: int = 32
    memory_lora_dropout: float = 0.1
    memory_lora_targets: Tuple[str, ...] = ("q_proj", "v_proj")
    merge_original_lora: bool = True


@dataclass(frozen=True)
class DataConfig:
    dataset_dir: str = ""
    timeline_manifest: str = ""
    # INPUT INTERFACE: sidecar keeps the existing embedding cache; streaming
    # encodes frozen audio chunks on the training GPU and never writes them.
    timeline_input: str = "sidecar"
    stream_manifest: str = ""
    stream_chunk_tokens: int = 512
    # DOMAIN-ADAPTATION INTERFACE: final answer text only, no gold audio frontend.
    answer_source: str = "upstream_duplex"
    # Gain applied to assistant-only playback before it is encoded into the
    # single simple-mode environment stream.  Real-overlap user WAVs are
    # already mixed recordings and are always encoded as-is.
    simple_mode_echo_ratio: float = 0.0
    audio_chunk_seconds: float = 30.0
    audio_feature_frames_per_second: float = 100.0
    encoder_cache_truncation: bool = False
    # Explicit online visibility budgets. Older positions first enter HANDOFF;
    # the newest positions remain in RAW. Their sum is the complete direct-
    # history budget presented beside the compressed memory prefix.
    raw_history_tokens: int = 1024
    handoff_history_tokens: int = 3072
    raw_audio_safety_seconds: float = 180.0
    prefix_insert_position: int = 1

    @property
    def uncompressed_history_tokens(self) -> int:
        return self.raw_history_tokens + self.handoff_history_tokens


@dataclass(frozen=True)
class MemoryConfig:
    memory_tokens: int = 2048
    ttt_minibatch_tokens: int = 256
    compression_step_tokens: int = 512
    # ``fixed_write`` commits at compression_step_tokens and uses HANDOFF-full
    # only as a partial flush. ``handoff_full`` commits one variable-size group
    # only when the fixed-position HANDOFF fills.
    commit_policy: str = "fixed_write"
    long_span_tokens: int = 1024
    num_heads: int = 8
    hidden_ratio: int = 1
    eta_base: float = 0.1
    long_span_weight: float = 1.0
    # ABLATION INTERFACE: historical-denoising auxiliary objective; weight=0
    # disables it. Keep the independent long-span control for Full/Fixed runs.
    history_replay_weight: float = 0.0
    history_replay_tokens: int = 1024
    history_replay_sample_tokens: int = 64
    history_replay_mask_ratio: float = 0.25
    history_replay_seed: int = 20260911
    fast_weight_fp32: bool = False
    gate_init: float = 0.1
    modality_balanced_loss: bool = False
    # ABLATION INTERFACE: legacy checkpoints/running jobs keep their original
    # mean-MSE update. The opt-in rule uses upstream token-wise SGD gates.
    inner_update_rule: str = "legacy_mean"
    audio_update_weight: float = 1.0
    text_update_weight: float = 1.0
    detached_update_backend: str = "autograd"
    turn_buckets: int = 512
    operational_slack_tokens: int = 1024
    audio_memory_tokens: int = 384
    text_memory_tokens: int = 128
    candidate_residual_base: str = "structured"
    protected_boundary_tokens: int = 0
    # ABLATION INTERFACE: false bypasses only final residual RMS matching and
    # its alpha; inner/output LayerNorm and the learned tanh gate stay intact.
    # True preserves the behavior of existing configs and checkpoint manifests.
    rms_residual_enabled: bool = True
    rms_residual_alpha: Optional[float] = None
    rms_residual_audio_alpha: Optional[float] = None
    rms_residual_text_alpha: Optional[float] = None
    rms_residual_learnable: bool = False
    use_structural_metadata: bool = True
    reconstruction_target: str = "token"
    shuffle_reconstruction_targets: bool = False
    retain_state_tokens_override: Optional[bool] = None
    require_no_compression: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    mode: str = "train"
    output_dir: str = field(default_factory=lambda: str(training_output_path()))
    outer_learning_rate: float = 1.0e-4
    rms_residual_alpha_learning_rate: Optional[float] = None
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "linear"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1.0e-8
    epochs: float = 1.0
    max_steps: int = 500
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gradient_clip_norm: float = 1.0
    bf16: bool = True
    dataloader_workers: int = 4
    deepspeed: Optional[str] = None
    initial_memory_checkpoint: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None
    logging_steps: int = 10
    save_strategy: str = "steps"
    save_steps: int = 500
    save_only_model: bool = False
    seed: int = 42
    adaptive_gain_weight: float = 0.0
    adaptive_gain_margin: float = 0.0
    # DOMAIN-ADAPTATION INTERFACES: ttt_dynamics learns only writer dynamics;
    # reader_only freezes the complete writer and continues the existing LoRA.
    parameter_policy: str = "joint"
    # ABLATION INTERFACE: adapt the existing speech LayerNorm/MLP jointly with
    # memory, while the pretrained speech encoder remains completely frozen.
    train_speech_adapter: bool = False
    speech_adapter_learning_rate: Optional[float] = None


@dataclass(frozen=True)
class EvaluationConfig:
    """Memory-recall evaluation performed by the training runner."""

    enabled: bool = False
    strategy: str = "no"
    steps: int = 100
    run_at_start: bool = False
    run_at_end: bool = True
    max_samples: Optional[int] = None
    conditions: Tuple[str, ...] = ("true", "null", "swap")
    metadata_path: Optional[str] = None
    dataset_path: Optional[str] = None
    timeline_manifest: Optional[str] = None


@dataclass(frozen=True)
class RuntimeConfig:
    reset_per_conversation: bool = True
    rebuild_kv_on_memory_refresh: bool = True
    prefill_chunk_tokens: int = 256


@dataclass(frozen=True)
class WandbConfig:
    enabled: bool = True
    project: str = "salmonn-omni-ttt"
    entity: Optional[str] = None
    mode: str = "online"
    directory: str = "outputs/wandb"
    group: Optional[str] = None
    tags: Tuple[str, ...] = ()
    log_model: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    upstream: UpstreamConfig
    setup: SetupConfig = field(default_factory=SetupConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    def validate(self) -> None:
        if self.upstream.checkpoint_loader not in {"upstream", "native_context"}:
            raise ValueError("Unknown upstream.checkpoint_loader")
        if self.upstream.checkpoint_loader == 'native_context' and self.data.answer_source != 'text':
            raise ValueError('Native-context TTT currently requires text answer supervision')
        if self.data.timeline_input not in {"sidecar", "streaming"}:
            raise ValueError("Unknown data.timeline_input")
        if self.data.stream_chunk_tokens <= 0:
            raise ValueError("stream_chunk_tokens must be positive")
        if self.data.timeline_input == 'streaming' and (self.setup.id != 4 or self.training.per_device_batch_size != 1):
            raise ValueError('Streaming currently requires setup 4 and microbatch 1')
        if self.training.parameter_policy not in {"joint", "ttt_dynamics", "reader_only"}:
            raise ValueError("Unknown training.parameter_policy")
        if self.training.train_speech_adapter:
            if self.data.timeline_input != "streaming" or self.training.parameter_policy != "joint":
                raise ValueError("Trainable speech adapter requires streaming joint training")
            rate = self.training.speech_adapter_learning_rate
            if rate is None or not math.isfinite(rate) or rate <= 0:
                raise ValueError("Trainable speech adapter requires a positive speech_adapter_learning_rate")
        elif self.training.speech_adapter_learning_rate is not None:
            raise ValueError("speech_adapter_learning_rate requires train_speech_adapter")
        if (self.training.parameter_policy == "reader_only"
                and not self.training.initial_memory_checkpoint
                and not self.training.resume_from_checkpoint):
            raise ValueError("reader_only requires a trained memory checkpoint")
        if self.data.answer_source not in {"upstream_duplex", "text"}:
            raise ValueError("Unknown data.answer_source")
        if self.data.answer_source == "text":
            if self.model.tts_loss_weight != 0 or self.data.prefix_insert_position != 0:
                raise ValueError("Text QA requires tts_loss_weight=0 and prefix_insert_position=0")
        setup = self.setup.spec
        valid_modes = {"train"}
        if self.training.mode not in valid_modes:
            raise ValueError(
                "training.mode must be one of: " + ", ".join(sorted(valid_modes))
            )
        if self.model.hidden_size % self.memory.num_heads != 0:
            raise ValueError("model.hidden_size must be divisible by memory.num_heads")
        if self.model.tts_loss_weight is not None and self.model.tts_loss_weight < 0.0:
            raise ValueError("model.tts_loss_weight must be non-negative")
        if self.data.audio_chunk_seconds != 30.0:
            raise ValueError(
                "The initial implementation requires 30-second audio batches"
            )
        if self.data.audio_feature_frames_per_second <= 0:
            raise ValueError("data.audio_feature_frames_per_second must be positive")
        if not 0.0 <= self.data.simple_mode_echo_ratio <= 1.0:
            raise ValueError("data.simple_mode_echo_ratio must be in [0, 1]")
        if self.data.raw_history_tokens <= 0:
            raise ValueError("data.raw_history_tokens must be positive")
        if self.data.handoff_history_tokens <= 0:
            raise ValueError("data.handoff_history_tokens must be positive")
        if self.data.raw_audio_safety_seconds <= 0:
            raise ValueError("data.raw_audio_safety_seconds must be positive")
        if self.data.prefix_insert_position < 0:
            raise ValueError("data.prefix_insert_position must be non-negative")
        if self.data.encoder_cache_truncation:
            raise ValueError(
                "Encoder cache truncation is outside the initial implementation"
            )
        if (
            self.data.dataset_dir
            and setup.setup_id in {1, 4}
            and not (self.data.stream_manifest if self.data.timeline_input == 'streaming' else self.data.timeline_manifest)
        ):
            if self.data.timeline_input == 'streaming':
                raise ValueError('Streaming datasets require data.stream_manifest')
            raise ValueError(
                "Causal source/TTT datasets require data.timeline_manifest"
            )
        if self.memory.memory_tokens <= 0:
            raise ValueError("memory.memory_tokens must be positive")
        if self.memory.operational_slack_tokens <= 0:
            raise ValueError("memory.operational_slack_tokens must be positive")
        if self.memory.ttt_minibatch_tokens <= 0:
            raise ValueError("memory.ttt_minibatch_tokens must be positive")
        if self.memory.compression_step_tokens <= 0:
            raise ValueError("memory.compression_step_tokens must be positive")
        if self.memory.commit_policy not in {"fixed_write", "handoff_full"}:
            raise ValueError(
                "memory.commit_policy must be 'fixed_write' or 'handoff_full'"
            )
        if self.memory.compression_step_tokens % self.memory.ttt_minibatch_tokens != 0:
            raise ValueError(
                "memory.compression_step_tokens must be divisible by "
                "memory.ttt_minibatch_tokens"
            )
        if self.memory.audio_memory_tokens <= 0:
            raise ValueError("memory.audio_memory_tokens must be positive")
        if self.memory.text_memory_tokens <= 0:
            raise ValueError("memory.text_memory_tokens must be positive")
        if setup.memory_architecture in {"audio", "dual"} and (
            self.memory.audio_memory_tokens + self.memory.text_memory_tokens
            != self.memory.memory_tokens
        ):
            raise ValueError(
                "Audio/raw-text and dual-TTT setups require audio_memory_tokens + "
                "text_memory_tokens == memory_tokens"
            )
        if setup.memory_architecture == "dual" and (
            self.memory.retain_state_tokens_override
            or self.memory.protected_boundary_tokens != 0
        ):
            raise ValueError("Dual TTT removes state writes and does not use a protected boundary budget")
        if self.memory.long_span_tokens < 0:
            raise ValueError("memory.long_span_tokens must be non-negative")
        if (
            self.memory.long_span_tokens
            and self.memory.long_span_tokens % self.memory.ttt_minibatch_tokens != 0
        ):
            raise ValueError(
                "memory.long_span_tokens must be divisible by "
                "memory.ttt_minibatch_tokens"
            )
        if self.memory.detached_update_backend not in {"autograd", "explicit"}:
            raise ValueError(
                "memory.detached_update_backend must be 'autograd' or 'explicit'"
            )
        if self.memory.inner_update_rule not in {"legacy_mean", "upstream_balanced"}:
            raise ValueError("Unknown memory.inner_update_rule")
        for name in ("audio_update_weight", "text_update_weight"):
            value = getattr(self.memory, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"memory.{name} must be finite and positive")
        if self.memory.reconstruction_target not in {"token", "segment_denoising"}:
            raise ValueError(
                "memory.reconstruction_target must be 'token' or 'segment_denoising'"
            )
        if (
            not math.isfinite(self.memory.history_replay_weight)
            or self.memory.history_replay_weight < 0
        ):
            raise ValueError(
                "memory.history_replay_weight must be finite and non-negative"
            )
        if self.memory.history_replay_weight > 0:
            for name in ("history_replay_tokens", "history_replay_sample_tokens"):
                value = getattr(self.memory, name)
                if value <= 0 or value % 4:
                    raise ValueError(
                        f"memory.{name} must be positive and divisible by four"
                    )
            if (
                self.memory.history_replay_sample_tokens
                > self.memory.history_replay_tokens
            ):
                raise ValueError("Replay sample size cannot exceed replay capacity")
            ratio = self.memory.history_replay_mask_ratio
            if not 0.0 <= ratio < 1.0:
                raise ValueError("memory.history_replay_mask_ratio must be in [0, 1)")
            if (
                ratio > 0
                and int((self.model.hidden_size // self.memory.num_heads) * ratio) < 1
            ):
                raise ValueError(
                    "Replay masking must remove at least one feature per head"
                )
            if self.memory.reconstruction_target != "token":
                raise ValueError(
                    "Historical replay currently requires token reconstruction"
                )
        if (
            self.memory.shuffle_reconstruction_targets
            and self.memory.reconstruction_target != "segment_denoising"
        ):
            raise ValueError(
                "Shuffled reconstruction targets require "
                "memory.reconstruction_target='segment_denoising'"
            )
        if self.memory.candidate_residual_base not in {"structured", "raw"}:
            raise ValueError(
                "memory.candidate_residual_base must be 'structured' or 'raw'"
            )
        if not isinstance(self.memory.rms_residual_enabled, bool):
            raise ValueError("memory.rms_residual_enabled must be a boolean")
        if not self.memory.rms_residual_enabled and self.memory.rms_residual_learnable:
            raise ValueError("Learnable RMS residual requires rms_residual_enabled=true")
        residual_alphas = {
            "rms_residual_alpha": self.memory.rms_residual_alpha,
            "rms_residual_audio_alpha": self.memory.rms_residual_audio_alpha,
            "rms_residual_text_alpha": self.memory.rms_residual_text_alpha,
        }
        if self.memory.rms_residual_alpha is None and any(
            value is not None
            for name, value in residual_alphas.items()
            if name != "rms_residual_alpha"
        ):
            raise ValueError(
                "Modality-specific RMS residual alpha requires "
                "memory.rms_residual_alpha"
            )
        if (
            self.memory.rms_residual_learnable
            and self.memory.rms_residual_alpha is None
        ):
            raise ValueError(
                "Learnable RMS residual requires memory.rms_residual_alpha"
            )
        for name, value in residual_alphas.items():
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"memory.{name} must be in [0, 1]")
        if (
            self.memory.rms_residual_alpha is not None
            and self.memory.candidate_residual_base != "raw"
        ):
            raise ValueError(
                "RMS residual requires memory.candidate_residual_base='raw'"
            )
        if self.memory.rms_residual_learnable:
            initial_audio = (
                self.memory.rms_residual_audio_alpha
                if self.memory.rms_residual_audio_alpha is not None
                else self.memory.rms_residual_alpha
            )
            initial_text = (
                self.memory.rms_residual_text_alpha
                if self.memory.rms_residual_text_alpha is not None
                else self.memory.rms_residual_alpha
            )
            if not 0.0 < initial_audio < 1.0 or not 0.0 < initial_text < 1.0:
                raise ValueError(
                    "Learnable audio/text RMS residual alpha must start in (0, 1)"
                )
        if not 0 <= self.memory.protected_boundary_tokens <= self.memory.memory_tokens:
            raise ValueError(
                "memory.protected_boundary_tokens must be between zero and "
                "memory_tokens"
            )
        if not 0.0 <= self.model.memory_lora_dropout < 1.0:
            raise ValueError("model.memory_lora_dropout must be in [0, 1)")
        if self.training.lr_scheduler_type not in {"linear", "cosine"}:
            raise ValueError("training.lr_scheduler_type must be 'linear' or 'cosine'")
        if self.memory.rms_residual_learnable:
            alpha_learning_rate = self.training.rms_residual_alpha_learning_rate
            if alpha_learning_rate is None or alpha_learning_rate <= 0.0:
                raise ValueError(
                    "Learnable RMS residual alpha requires a positive "
                    "training.rms_residual_alpha_learning_rate"
                )
        elif self.training.rms_residual_alpha_learning_rate is not None:
            raise ValueError(
                "training.rms_residual_alpha_learning_rate is only valid for "
                "learnable RMS residual alpha"
            )
        if self.training.logging_steps <= 0:
            raise ValueError("training.logging_steps must be positive")
        if self.training.adaptive_gain_weight < 0.0:
            raise ValueError("training.adaptive_gain_weight must be non-negative")
        if self.training.adaptive_gain_margin < 0.0:
            raise ValueError("training.adaptive_gain_margin must be non-negative")
        if self.training.adaptive_gain_weight > 0.0:
            if not setup.uses_ttt:
                raise ValueError("Adaptive gain training requires a TTT setup")
            if self.memory.eta_base <= 0.0:
                raise ValueError("Adaptive gain training requires memory.eta_base > 0")
        if self.training.save_strategy not in {"no", "steps", "epoch"}:
            raise ValueError("training.save_strategy must be 'no', 'steps', or 'epoch'")
        if self.training.save_strategy == "steps" and self.training.save_steps <= 0:
            raise ValueError("training.save_steps must be positive")
        if self.runtime.prefill_chunk_tokens <= 0:
            raise ValueError("runtime.prefill_chunk_tokens must be positive")
        if (
            self.training.initial_memory_checkpoint
            and self.training.resume_from_checkpoint
        ):
            raise ValueError(
                "training.initial_memory_checkpoint and resume_from_checkpoint "
                "are mutually exclusive"
            )
        if self.evaluation.strategy not in {"no", "steps", "epoch"}:
            raise ValueError("evaluation.strategy must be 'no', 'steps', or 'epoch'")
        if self.evaluation.strategy == "steps" and self.evaluation.steps <= 0:
            raise ValueError("evaluation.steps must be positive")
        valid_conditions = {"true", "null", "swap"}
        conditions = self.evaluation.conditions
        if not conditions or len(set(conditions)) != len(conditions):
            raise ValueError("evaluation.conditions must be non-empty and unique")
        if set(conditions).difference(valid_conditions):
            raise ValueError(
                "evaluation.conditions may only contain true, null, and swap"
            )
        if self.evaluation.enabled and "true" not in conditions:
            raise ValueError("Enabled recall evaluation requires the true condition")
        if self.evaluation.max_samples is not None and self.evaluation.max_samples <= 0:
            raise ValueError("evaluation.max_samples must be positive")
        if self.evaluation.enabled:
            if setup.setup_id not in {1, 4}:
                raise ValueError(
                    "Causal recall evaluation supports source setup 1 and "
                    "shared-TTT setup 4"
                )
            if not (self.evaluation.timeline_manifest or self.data.timeline_manifest):
                raise ValueError("Recall evaluation requires data.timeline_manifest")
            if not (
                self.evaluation.metadata_path
                or self.evaluation.dataset_path
                or self.data.dataset_dir
            ):
                raise ValueError("Recall evaluation requires aligned metadata")
        prefix_tokens = (
            self.memory.memory_tokens + 2
            if setup.memory_architecture in {"shared", "dual"}
            else 0
        )
        minimum_length = (
            prefix_tokens
            + self.data.uncompressed_history_tokens
            + self.memory.operational_slack_tokens
        )
        if minimum_length > self.model.max_position_embeddings:
            raise ValueError(
                "Inserted memory, bounded uncompressed history, optional delimiters, "
                "and operational slack exceed the LLM context"
            )
        if not self.runtime.reset_per_conversation:
            raise ValueError(
                "The initial runtime supports conversation-scoped memory only"
            )
        if self.wandb.mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb.mode must be 'online', 'offline', or 'disabled'")
        if self.wandb.enabled and not self.wandb.project.strip():
            raise ValueError("wandb.project must be non-empty when W&B is enabled")


def _require_mapping(value: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("Configuration section '%s' must be a mapping" % key)
    return value


def _tuple_targets(values: Any) -> Tuple[str, ...]:
    if isinstance(values, str):
        return (values,)
    if not isinstance(values, (list, tuple)):
        raise TypeError("model.memory_lora_targets must be a list or tuple")
    return tuple(str(value) for value in values)


def _tuple_strings(values: Any, key: str) -> Tuple[str, ...]:
    if isinstance(values, str):
        return (values,)
    if not isinstance(values, (list, tuple)):
        raise TypeError("%s must be a list or tuple" % key)
    return tuple(str(value) for value in values)


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_raw_config(
    config_path: Path, stack: Tuple[Path, ...] = ()
) -> Mapping[str, Any]:
    if config_path in stack:
        raise ValueError("Configuration inheritance contains a cycle")
    with config_path.open("r", encoding="utf-8") as stream:
        raw = _require_mapping(yaml.safe_load(stream), "root")
    parent_value = raw.get("extends")
    if parent_value is None:
        return raw
    parent_path = Path(str(parent_value)).expanduser()
    if not parent_path.is_absolute():
        parent_path = (config_path.parent / parent_path).resolve()
    parent = _load_raw_config(parent_path, stack + (config_path,))
    return _deep_merge(
        parent, {key: value for key, value in raw.items() if key != "extends"}
    )


def load_experiment_config(path: str) -> ExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    raw = _load_raw_config(config_path)
    # Machine paths are opt-in and cannot silently change model hyperparameters.
    paths_file = os.environ.get("SALMONN_PATHS_FILE")
    if paths_file:
        with Path(paths_file).expanduser().open(encoding="utf-8") as stream:
            paths = _require_mapping(yaml.safe_load(stream), "local paths")
        if set(paths) != {"upstream"}:
            raise ValueError("SALMONN_PATHS_FILE may override only upstream paths")
        raw = _deep_merge(raw, paths)

    upstream = UpstreamConfig(**dict(_require_mapping(raw.get("upstream"), "upstream")))
    model_values: Dict[str, Any] = dict(_require_mapping(raw.get("model", {}), "model"))
    if "memory_lora_targets" in model_values:
        model_values["memory_lora_targets"] = _tuple_targets(
            model_values["memory_lora_targets"]
        )
    wandb_values: Dict[str, Any] = dict(_require_mapping(raw.get("wandb", {}), "wandb"))
    if "tags" in wandb_values:
        wandb_values["tags"] = _tuple_strings(wandb_values["tags"], "wandb.tags")
    evaluation_values: Dict[str, Any] = dict(
        _require_mapping(raw.get("evaluation", {}), "evaluation")
    )
    if "conditions" in evaluation_values:
        evaluation_values["conditions"] = _tuple_strings(
            evaluation_values["conditions"],
            "evaluation.conditions",
        )

    training_values = dict(_require_mapping(raw.get("training", {}), "training"))
    if "output_dir" in training_values:
        training_values["output_dir"] = str(
            training_output_path(training_values["output_dir"])
        )

    config = ExperimentConfig(
        name=str(raw.get("name", config_path.stem)),
        upstream=upstream,
        setup=SetupConfig(**dict(_require_mapping(raw.get("setup", {}), "setup"))),
        model=ModelConfig(**model_values),
        data=DataConfig(**dict(_require_mapping(raw.get("data", {}), "data"))),
        memory=MemoryConfig(**dict(_require_mapping(raw.get("memory", {}), "memory"))),
        training=TrainingConfig(**training_values),
        evaluation=EvaluationConfig(**evaluation_values),
        runtime=RuntimeConfig(
            **dict(_require_mapping(raw.get("runtime", {}), "runtime"))
        ),
        wandb=WandbConfig(**wandb_values),
    )
    config.validate()
    return config


def config_to_dict(config: ExperimentConfig) -> Dict[str, Any]:
    from dataclasses import asdict

    return asdict(config)

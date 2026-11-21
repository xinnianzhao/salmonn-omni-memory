"""Experiment adapters around an unchanged SALMONN-Omni model instance."""

from __future__ import annotations

import types
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import torch
from torch import nn

from ..config import ExperimentConfig
from ..data.serialization import TimelineEmbeddingBatch
from ..memory.manager import SharedTTTMemoryManager
from ..memory.dual import DualTTTMemoryManager
from ..memory.types import UpdateMode
from ..runtime.session import DuplexMemorySession
from .prefix import MemoryPrefixPacker, PrefixPackPlan


class SalmonnOmniTTTAdapter(nn.Module):
    """Attach causal shared/dual TTT memory to an unchanged SALMONN-Omni model."""

    # The upstream model computes its own weighted loss and does not accept the
    # optional loss-normalization keyword injected by recent Trainer versions.
    accepts_loss_kwargs = False

    _PACKED_FIELDS = {
        "labels": (-100, -100),
        "input_type_ids": (0, 0),
        "loss_weights": (0.0, 0.0),
        "latent_reason_ids": (0, 0),
        "latent_mask": (0.0, 0.0),
        "duplex_labels": (-100, -100),
    }

    def __init__(self, base_model: nn.Module, config: ExperimentConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.experiment_config = config
        self.setup_spec = config.setup.spec
        self.memory_manager: Optional[SharedTTTMemoryManager] = None
        self.audio_memory_manager: Optional[SharedTTTMemoryManager] = None
        self.text_memory_manager: Optional[SharedTTTMemoryManager] = None

        if self.setup_spec.memory_architecture == "shared":
            self.memory_manager = SharedTTTMemoryManager(
                config.model.hidden_size,
                config.memory,
            )
        elif self.setup_spec.memory_architecture == "dual":
            # ABLATION: a single allocator/refresh clock owns two independent
            # writers. Register only once to avoid duplicate checkpoint keys.
            self.memory_manager = DualTTTMemoryManager(config.model.hidden_size, config.memory)

        self.prefix_packer = MemoryPrefixPacker(
            config.model.hidden_size,
            config.model.max_position_embeddings,
        )
        self.max_audio_chunk_frames = int(
            config.data.audio_chunk_seconds
            * config.data.audio_feature_frames_per_second
        )
        # STAGE-2 INTERFACE: the frozen writer still updates its ephemeral fast
        # state, but QA gradients train only the reader, not the history scan.
        # Existing joint / ttt_dynamics runs keep differentiable inner updates.
        self.update_mode = (UpdateMode.DETACHED
                            if config.training.parameter_policy == "reader_only"
                            else UpdateMode.DIFFERENTIABLE)
        self.last_memory_metrics: Dict[str, torch.Tensor] = {}
        self.last_prefix_plan: Optional[PrefixPackPlan] = None
        self._prefix_forward_active = False
        self._chunked_speech_forward_active = False
        self.tts_loss_enabled = float(
            getattr(base_model, "tts_loss_weight", 1.0)
        ) != 0.0

    def set_update_mode(self, mode: UpdateMode) -> None:
        self.update_mode = mode

    def train(self, mode: bool = True):
        super().train(mode)
        if self.experiment_config.training.train_speech_adapter:
            # ABLATION: keep the frozen acoustic frontend deterministic even
            # when the original duplex answer suffix invokes encode_speech.
            self.base_model.speech_encoder.eval()
        if self.experiment_config.training.parameter_policy == "reader_only":
            # Keep frozen speech/frontend modules deterministic. The decoder's
            # train mode enables its LoRA dropout and activation checkpointing.
            self.base_model.eval()
            self.base_model.model.train(mode)
            for manager in (self.memory_manager, self.audio_memory_manager,
                            self.text_memory_manager):
                if manager is not None:
                    manager.eval()
            self.prefix_packer.eval()
            self.update_mode = UpdateMode.DETACHED
        if self.experiment_config.training.parameter_policy == "ttt_dynamics":
            # DOMAIN-ADAPTATION: frozen reader LoRA must not inject dropout noise.
            # This does NOT disable autograd through the reader to memory inputs.
            self.base_model.eval()
            # Keep decoder activation checkpointing active in train mode while
            # disabling only frozen dropout. Gradients still reach the prefix.
            self.base_model.model.train(mode)
            for module in self.base_model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.eval()
        return self

    @property
    def retain_state_tokens(self) -> bool:
        """Resolve the setup default and an explicit input-sequence ablation."""

        override = self.experiment_config.memory.retain_state_tokens_override
        if override is None:
            return self.setup_spec.retain_state_tokens
        return bool(override)

    def pack_field_from_last_forward(
        self,
        field: torch.Tensor,
        *,
        prefix_value: Any,
        padding_value: Any,
    ) -> torch.Tensor:
        """Align a diagnostic sequence field with the most recent model output."""

        if self.last_prefix_plan is None:
            return field
        return self.prefix_packer.pack_field(
            field,
            self.last_prefix_plan,
            prefix_value=prefix_value,
            padding_value=padding_value,
        )

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Delegate activation checkpointing to the unchanged upstream model."""

        kwargs: Dict[str, Any] = {}
        if gradient_checkpointing_kwargs is not None:
            kwargs["gradient_checkpointing_kwargs"] = gradient_checkpointing_kwargs
        if hasattr(self.base_model, "config"):
            self.base_model.config.use_cache = False
        # The frozen input embedding must still produce a differentiable tensor.
        # Otherwise a no-memory batch enters a reentrant checkpoint with no
        # grad-requiring input, drops the Memory-LoRA graph, and returns a loss
        # without grad_fn. This mirrors the contract used by the upstream
        # SALMONN-Omni trainer while keeping the upstream source unchanged.
        enable_input_grads = getattr(
            self.base_model,
            "enable_input_require_grads",
            None,
        )
        if enable_input_grads is None:
            raise TypeError(
                "Gradient checkpointing requires enable_input_require_grads on "
                "the upstream model"
            )
        enable_input_grads()
        self.base_model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        """Delegate checkpoint disabling to the unchanged upstream model."""

        self.base_model.gradient_checkpointing_disable()
        disable_input_grads = getattr(
            self.base_model,
            "disable_input_require_grads",
            None,
        )
        if disable_input_grads is not None:
            disable_input_grads()


    def _expand_model_fields(
        self,
        kwargs: Dict[str, Any],
        plan: PrefixPackPlan,
    ) -> Dict[str, Any]:
        expanded = dict(kwargs)
        attention_mask = kwargs["attention_mask"]
        expanded["attention_mask"] = self.prefix_packer.pack_field(
            attention_mask,
            plan,
            prefix_value=1,
            padding_value=0,
        )
        for name, values in self._PACKED_FIELDS.items():
            field = kwargs.get(name)
            if field is not None:
                expanded[name] = self.prefix_packer.pack_field(
                    field,
                    plan,
                    prefix_value=values[0],
                    padding_value=values[1],
                )
        reason_positions = kwargs.get("reason_level_positions")
        if reason_positions is not None:
            expanded["reason_level_positions"] = self.prefix_packer.shift_positions(
                reason_positions,
                plan,
            )
        if kwargs.get("position_ids") is not None:
            raise NotImplementedError(
                "Explicit position_ids are not supported by the prefix adapter"
            )
        if (
            kwargs.get("past_key_values") is not None
            or kwargs.get("cache_position") is not None
        ):
            raise ValueError(
                "A memory-prefix prefill must rebuild from an empty LLM KV cache"
            )
        return expanded

    def _call_with_prefix(
        self,
        kwargs: Dict[str, Any],
        memory_embeddings: torch.Tensor,
        memory_mask: torch.Tensor,
        plan: Optional[PrefixPackPlan],
        *,
        source_input_ids: Optional[torch.Tensor] = None,
        source_n_speech_tokens: Optional[Sequence[int]] = None,
        suffix_start_positions: Optional[torch.Tensor] = None,
        source_full_lengths: Optional[torch.Tensor] = None,
    ) -> Any:
        if self._prefix_forward_active:
            raise RuntimeError(
                "Concurrent or recursive prefix injection is not supported"
            )
        original_prepare = self.base_model.prepare_inputs_embeds

        def prepare_with_memory(
            _model: nn.Module,
            *args: Any,
            **inner_kwargs: Any,
        ) -> torch.Tensor:
            if source_input_ids is None:
                raw_embeddings = original_prepare(*args, **inner_kwargs)
            else:
                if (
                    source_n_speech_tokens is None
                    or suffix_start_positions is None
                    or source_full_lengths is None
                ):
                    raise RuntimeError("Incomplete causal source-embedding metadata")
                raw_source_embeddings = original_prepare(
                    source_input_ids,
                    kwargs.get("env_fbank_feature"),
                    kwargs.get("env_fbank_feature_len"),
                    kwargs.get("assist_fbank_feature"),
                    kwargs.get("assist_fbank_feature_len"),
                    source_n_speech_tokens,
                )
                rows = []
                for batch_index in range(raw_source_embeddings.shape[0]):
                    start = int(suffix_start_positions[batch_index].item())
                    end = int(source_full_lengths[batch_index].item())
                    if not 0 <= start < end <= raw_source_embeddings.shape[1]:
                        raise ValueError(
                            "A causal answer suffix is outside its source embeddings"
                        )
                    rows.append(raw_source_embeddings[batch_index, start:end])
                raw_embeddings, raw_mask = self._pad_embedding_rows(
                    rows, self.experiment_config.model.hidden_size
                )
                forwarded_input_ids = args[0] if args else None
                if (
                    torch.is_tensor(forwarded_input_ids)
                    and raw_embeddings.shape[:2] != forwarded_input_ids.shape
                ):
                    raise ValueError(
                        "Causal answer embeddings and sequence fields are misaligned"
                    )
                raw_embeddings = raw_embeddings * raw_mask.unsqueeze(-1).to(
                    raw_embeddings.dtype
                )
            if plan is None:
                return raw_embeddings
            return self.prefix_packer.pack_embeddings(
                raw_embeddings, memory_embeddings, memory_mask, plan
            )

        self._prefix_forward_active = True
        self.base_model.prepare_inputs_embeds = types.MethodType(
            prepare_with_memory,
            self.base_model,
        )
        try:
            return self._call_base_with_chunked_speech(kwargs)
        finally:
            self.base_model.prepare_inputs_embeds = original_prepare
            self._prefix_forward_active = False

    @staticmethod
    def _allocate_chunk_tokens(
        total_tokens: int,
        total_frames: int,
        chunk_frames: int,
    ) -> list[int]:
        """Allocate an exact token total across contiguous acoustic chunks."""

        if total_tokens < 0 or total_frames <= 0 or chunk_frames <= 0:
            raise ValueError("Invalid speech token or frame counts")
        boundaries = list(range(0, total_frames, chunk_frames)) + [total_frames]
        allocations = []
        previous_tokens = 0
        for boundary in boundaries[1:]:
            cumulative_tokens = round(total_tokens * boundary / total_frames)
            allocations.append(cumulative_tokens - previous_tokens)
            previous_tokens = cumulative_tokens
        if sum(allocations) != total_tokens or any(value < 0 for value in allocations):
            raise RuntimeError("Chunk token allocation did not preserve the total")
        return allocations

    def _encode_speech_in_chunks(
        self,
        original_encode: Any,
        env_features: torch.Tensor,
        env_lengths: torch.Tensor,
        assist_features: torch.Tensor,
        assist_lengths: torch.Tensor,
        speech_token_counts: Sequence[int],
    ) -> torch.Tensor:
        """Encode each raw-history row as chronological <=30-second batches."""

        if env_features.ndim < 3 or assist_features.ndim < 3:
            raise ValueError("Speech features must have shape [B, frames, ...]")
        batch_size = env_features.shape[0]
        if (
            tuple(env_lengths.shape) != (batch_size,)
            or tuple(assist_lengths.shape) != (batch_size,)
            or len(speech_token_counts) != batch_size
        ):
            raise ValueError("Speech feature rows, lengths, and token counts disagree")
        outputs = []
        chunks_processed = 0
        largest_chunk = 0
        for batch_index in range(batch_size):
            env_length = int(env_lengths[batch_index].item())
            assist_length = int(assist_lengths[batch_index].item())
            if env_length != assist_length:
                raise ValueError("Environment and assistant streams must be aligned")
            total_tokens = int(speech_token_counts[batch_index])
            token_allocations = self._allocate_chunk_tokens(
                total_tokens,
                env_length,
                self.max_audio_chunk_frames,
            )
            env_chunks = []
            assist_chunks = []
            chunk_lengths = []
            for start in range(0, env_length, self.max_audio_chunk_frames):
                end = min(start + self.max_audio_chunk_frames, env_length)
                env_chunks.append(env_features[batch_index, start:end])
                assist_chunks.append(assist_features[batch_index, start:end])
                chunk_lengths.append(end - start)
            max_length = max(chunk_lengths)
            chunk_shape = (len(env_chunks), max_length, *env_features.shape[2:])
            padded_env = env_features.new_zeros(chunk_shape)
            padded_assist = assist_features.new_zeros(chunk_shape)
            for chunk_index, (env_chunk, assist_chunk) in enumerate(
                zip(env_chunks, assist_chunks)
            ):
                length = env_chunk.shape[0]
                padded_env[chunk_index, :length] = env_chunk
                padded_assist[chunk_index, :length] = assist_chunk
            lengths = torch.tensor(
                chunk_lengths,
                dtype=env_lengths.dtype,
                device=env_lengths.device,
            )
            encoded = original_encode(
                padded_env,
                lengths,
                padded_assist,
                lengths.clone(),
                token_allocations,
            )
            outputs.append(encoded)
            chunks_processed += len(chunk_lengths)
            largest_chunk = max(largest_chunk, max_length)
        device = env_features.device
        self.last_memory_metrics["encoder_chunks"] = torch.tensor(
            float(chunks_processed),
            device=device,
        )
        self.last_memory_metrics["max_encoder_chunk_frames"] = torch.tensor(
            float(largest_chunk),
            device=device,
        )
        return torch.cat(outputs, dim=0)

    def _call_base_with_chunked_speech(self, kwargs: Dict[str, Any]) -> Any:
        """Temporarily intercept speech encoding without modifying upstream."""

        if not self.tts_loss_enabled:
            # Upstream computes CosyVoice connector activations even when they
            # are multiplied by zero. Do not initialize that graph or consume
            # the dataset's placeholder speech tokens for a disabled objective.
            kwargs.pop("tts_features", None)
            kwargs.pop("sent_lens", None)
        if self._chunked_speech_forward_active:
            raise RuntimeError("Concurrent or recursive speech chunking is unsupported")
        env_lengths = kwargs.get("env_fbank_feature_len")
        if (
            env_lengths is None
            or not torch.is_tensor(env_lengths)
            or env_lengths.numel() == 0
            or int(env_lengths.max().item()) <= self.max_audio_chunk_frames
        ):
            return self.base_model(**kwargs)
        original_encode = self.base_model.encode_speech

        def encode_chunked(
            _model: nn.Module,
            env_features: torch.Tensor,
            current_env_lengths: torch.Tensor,
            assist_features: torch.Tensor,
            current_assist_lengths: torch.Tensor,
            speech_token_counts: Sequence[int],
        ) -> torch.Tensor:
            return self._encode_speech_in_chunks(
                original_encode,
                env_features,
                current_env_lengths,
                assist_features,
                current_assist_lengths,
                speech_token_counts,
            )

        self._chunked_speech_forward_active = True
        self.base_model.encode_speech = types.MethodType(
            encode_chunked,
            self.base_model,
        )
        try:
            return self.base_model(**kwargs)
        finally:
            self.base_model.encode_speech = original_encode
            self._chunked_speech_forward_active = False

    @staticmethod
    def _pad_embedding_rows(
        rows: Sequence[torch.Tensor],
        hidden_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not rows:
            raise ValueError("At least one embedding row is required")
        max_length = max(row.shape[0] for row in rows)
        output = rows[0].new_zeros(len(rows), max_length, hidden_size)
        mask = torch.zeros(
            len(rows), max_length, dtype=torch.bool, device=rows[0].device
        )
        for index, row in enumerate(rows):
            output[index, : row.shape[0]] = row
            mask[index, : row.shape[0]] = True
        return output, mask

    def compose_visible_prefix(
        self,
        memory_embeddings: torch.Tensor,
        memory_mask: torch.Tensor,
        handoff_embeddings: torch.Tensor,
        handoff_mask: torch.Tensor,
        raw_embeddings: torch.Tensor,
        raw_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compose the complete causal state after consuming the query.

        Only committed memory is wrapped in memory delimiters. Handoff closes
        the raw-eviction-to-compression-commit gap, and the bounded raw suffix
        follows it in chronological order. The paired upstream tensorization
        is used only to construct the causal gold-answer suffix; its query
        positions are not appended a second time.
        """

        rows = []
        for batch_index in range(memory_embeddings.shape[0]):
            memory = memory_embeddings[batch_index][memory_mask[batch_index]]
            handoff = handoff_embeddings[batch_index][handoff_mask[batch_index]]
            raw = raw_embeddings[batch_index][raw_mask[batch_index]]
            pieces = []
            if memory.shape[0]:
                pieces.extend(
                    (
                        self.prefix_packer.memory_start[None].to(memory.dtype),
                        memory,
                        self.prefix_packer.memory_end[None].to(memory.dtype),
                    )
                )
            if handoff.shape[0]:
                pieces.append(handoff)
            if raw.shape[0]:
                pieces.append(raw)
            rows.append(
                torch.cat(pieces, dim=0)
                if pieces
                else memory_embeddings.new_zeros(
                    0, self.experiment_config.model.hidden_size
                )
            )
        return self._pad_embedding_rows(
            rows, self.experiment_config.model.hidden_size
        )

    def _replay_shared_timeline(
        self,
        timeline_embeddings: torch.Tensor,
        timeline_valid_mask: torch.Tensor,
        timeline_token_kinds: torch.Tensor,
        timeline_turn_ids: torch.Tensor,
        timeline_segment_ids: torch.Tensor,
        timeline_order_ids: torch.Tensor,
        timeline_oracle_mask: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        streams = []
        for b in range(timeline_embeddings.shape[0]):
            n = int(timeline_valid_mask[b].sum())
            streams.append([TimelineEmbeddingBatch(
                embeddings=timeline_embeddings[b:b+1,:n],
                token_kinds=timeline_token_kinds[b:b+1,:n],
                turn_ids=timeline_turn_ids[b:b+1,:n],
                segment_ids=timeline_segment_ids[b:b+1,:n],
                order_ids=timeline_order_ids[b:b+1,:n],
                valid_mask=timeline_valid_mask[b:b+1,:n],
                oracle_mask=None if timeline_oracle_mask is None else timeline_oracle_mask[b:b+1,:n])])
        return self._replay_shared_streams(streams)

    def _replay_shared_streams(self, streams: Iterable[Iterable[TimelineEmbeddingBatch]]):
        """One allocator/write/read implementation for sidecar and live blocks.

        No forced flush occurs at encoder chunk boundaries. Differentiable
        writer states stay connected until the outer answer loss; reader-only
        states are detached by DuplexMemorySession after each inner update.
        The historical method name is shared by both writer architectures:
        DualTTTMemoryManager reuses this same allocator and prefix path.
        """
        if self.memory_manager is None:
            raise RuntimeError("The TTT manager was not initialized")
        memory_rows = []
        handoff_rows = []
        raw_rows = []
        updates = []
        commits = []
        pending = []
        staged = []
        peak_handoff = []
        handoff_boundary_commits = []
        padded_minibatches = []
        padded_slots = []
        visibility_compactions = []
        ttt_loss_metrics = []
        for stream in streams:
            session = DuplexMemorySession(
                self.memory_manager,
                self.experiment_config.data.raw_history_tokens,
                self.experiment_config.data.handoff_history_tokens,
                mode=self.update_mode,
                retain_state_tokens=self.retain_state_tokens,
            )
            for timeline in stream:
                session.append_stream(timeline, snapshot_at_end=False)
            snapshot = session.snapshot()
            memory_rows.append(
                snapshot.memory_embeddings[0][snapshot.memory_mask[0]]
            )
            handoff_rows.append(
                snapshot.handoff.embeddings[0][snapshot.handoff.valid_mask[0]]
            )
            raw_rows.append(snapshot.raw.embeddings[0][snapshot.raw.valid_mask[0]])
            updates.append(float(snapshot.ttt_updates))
            commits.append(float(snapshot.compression_commits))
            pending.append(float(session.pending_write_tokens))
            staged.append(float(session.staged_candidate_tokens))
            peak_handoff.append(float(snapshot.peak_handoff_positions))
            handoff_boundary_commits.append(
                float(snapshot.handoff_boundary_commits)
            )
            padded_minibatches.append(float(snapshot.padded_ttt_minibatches))
            padded_slots.append(float(snapshot.padded_ttt_slots))
            visibility_compactions.append(float(snapshot.visibility_compactions))
            ttt_loss_metrics.append(snapshot.ttt_loss_metrics)
        memory_embeddings, memory_mask = self._pad_embedding_rows(
            memory_rows, self.experiment_config.model.hidden_size
        )
        handoff_embeddings, handoff_mask = self._pad_embedding_rows(
            handoff_rows, self.experiment_config.model.hidden_size
        )
        raw_embeddings, raw_mask = self._pad_embedding_rows(
            raw_rows, self.experiment_config.model.hidden_size
        )
        device = memory_embeddings.device
        metric_zero = memory_embeddings.new_zeros((), dtype=torch.float32)
        ttt_loss_valid_tokens = sum(
            (item["loss_valid_tokens"] for item in ttt_loss_metrics),
            metric_zero,
        )
        ttt_long_span_valid_tokens = sum(
            (item["long_span_valid_tokens"] for item in ttt_loss_metrics),
            metric_zero,
        )
        ttt_history_replay_valid_tokens = sum(
            (item["history_replay_valid_tokens"] for item in ttt_loss_metrics),
            metric_zero,
        )

        def weighted_ttt_loss(name: str, denominator: torch.Tensor) -> torch.Tensor:
            total = sum(
                (item[f"{name}_weighted_sum"] for item in ttt_loss_metrics),
                metric_zero,
            )
            return total / denominator.clamp_min(1.0)

        ttt_loss = weighted_ttt_loss("inner_loss", ttt_loss_valid_tokens)
        ttt_loss_post_update = weighted_ttt_loss(
            "inner_loss_post_update", ttt_loss_valid_tokens
        )
        reconstruction_loss = weighted_ttt_loss(
            "reconstruction_loss", ttt_loss_valid_tokens
        )
        reconstruction_loss_post_update = weighted_ttt_loss(
            "reconstruction_loss_post_update", ttt_loss_valid_tokens
        )
        long_span_loss = weighted_ttt_loss("long_span_loss", ttt_long_span_valid_tokens)
        long_span_loss_post_update = weighted_ttt_loss(
            "long_span_loss_post_update", ttt_long_span_valid_tokens
        )
        history_replay_loss = weighted_ttt_loss(
            "history_replay_loss", ttt_history_replay_valid_tokens
        )
        history_replay_post = weighted_ttt_loss(
            "history_replay_loss_post_update", ttt_history_replay_valid_tokens
        )
        metrics = {
            **{f"{stage}_{name}_tokens": torch.stack([
                item[f"{stage}_{name}_tokens"] for item in ttt_loss_metrics
            ]).mean() for stage in ("write", "memory")
               for name in ("audio", "text", "boundary", "state")},
            "dual_ttt": metric_zero.new_tensor(float(self.setup_spec.memory_architecture == "dual")),
            "ttt_writer_count": metric_zero.new_tensor(float(len(self.memory_manager.writer_managers))),
            "history_replay_loss": history_replay_loss,
            "history_replay_contribution": weighted_ttt_loss(
                "history_replay_contribution", ttt_loss_valid_tokens
            ),
            "history_replay_loss_post_update": history_replay_post,
            "history_replay_loss_relative_reduction": (
                history_replay_loss - history_replay_post
            )
            / history_replay_loss.abs().clamp_min(1.0e-12),
            "ttt_history_replay_valid_tokens": ttt_history_replay_valid_tokens,
            "ttt_history_replay_loss_updates": torch.stack(
                [item["history_replay_loss_updates"] for item in ttt_loss_metrics]
            ).mean(),
            **{
                name: weighted_ttt_loss(name, ttt_loss_valid_tokens)
                for name in (
                    "update_norm",
                    "relative_update_norm",
                    "gradient_norm",
                    "fast_weight_fp32",
                    "inner_update_upstream",
                    "token_gate_mean",
                    "eta_mean",
                    "reconstruction_mse",
                    # ABLATION DIAGNOSTIC: same valid-token weighting as the
                    # inner losses, with no contribution from padded steps.
                    "rms_residual_enabled",
                )
            },
            "setup_id": memory_embeddings.new_tensor(float(self.setup_spec.setup_id)),
            "ttt_updates": torch.tensor(updates, device=device).mean(),
            "compression_commits": torch.tensor(commits, device=device).mean(),
            "pending_write_tokens": torch.tensor(pending, device=device).mean(),
            "staged_candidate_tokens": torch.tensor(staged, device=device).mean(),
            "peak_handoff_positions": torch.tensor(peak_handoff, device=device).mean(),
            "handoff_boundary_commits": torch.tensor(
                handoff_boundary_commits, device=device
            ).mean(),
            "padded_ttt_minibatches": torch.tensor(
                padded_minibatches, device=device
            ).mean(),
            "padded_ttt_slots": torch.tensor(padded_slots, device=device).mean(),
            "visibility_compactions": torch.tensor(
                visibility_compactions, device=device
            ).mean(),
            "committed_memory_tokens": memory_mask.sum(dim=1).float().mean(),
            "handoff_tokens": handoff_mask.sum(dim=1).float().mean(),
            "raw_history_tokens": raw_mask.sum(dim=1).float().mean(),
            "uncompressed_history_positions": (
                handoff_mask.sum(dim=1) + raw_mask.sum(dim=1)
            )
            .float()
            .mean(),
            "uncompressed_history_budget": memory_embeddings.new_tensor(
                float(self.experiment_config.data.uncompressed_history_tokens)
            ),
            "raw_history_budget": memory_embeddings.new_tensor(
                float(self.experiment_config.data.raw_history_tokens)
            ),
            "handoff_history_budget": memory_embeddings.new_tensor(
                float(self.experiment_config.data.handoff_history_tokens)
            ),
            "ttt_loss": ttt_loss,
            "ttt_loss_post_update": ttt_loss_post_update,
            "ttt_loss_relative_reduction": (ttt_loss - ttt_loss_post_update)
            / ttt_loss.abs().clamp_min(1.0e-12),
            "reconstruction_loss": reconstruction_loss,
            "reconstruction_loss_post_update": reconstruction_loss_post_update,
            "reconstruction_loss_relative_reduction": (
                reconstruction_loss - reconstruction_loss_post_update
            )
            / reconstruction_loss.abs().clamp_min(1.0e-12),
            "long_span_loss": long_span_loss,
            "long_span_loss_post_update": long_span_loss_post_update,
            "long_span_loss_relative_reduction": (
                long_span_loss - long_span_loss_post_update
            )
            / long_span_loss.abs().clamp_min(1.0e-12),
            "ttt_loss_valid_tokens": ttt_loss_valid_tokens,
            "ttt_long_span_valid_tokens": ttt_long_span_valid_tokens,
            "ttt_loss_updates": torch.stack(
                [item["loss_updates"] for item in ttt_loss_metrics]
            ).mean(),
            "ttt_long_span_loss_updates": torch.stack(
                [item["long_span_loss_updates"] for item in ttt_loss_metrics]
            ).mean(),
        }
        return (
            memory_embeddings,
            memory_mask,
            handoff_embeddings,
            handoff_mask,
            raw_embeddings,
            raw_mask,
            metrics,
        )

    def _causal_raw_suffix(
        self,
        timeline_embeddings: torch.Tensor,
        timeline_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select the source baseline's bounded recent suffix.

        The source baseline deliberately reads the frozen SALMONN embeddings
        from the canonical timeline too. This keeps the comparison scoped to
        whether older history is discarded or written to TTT memory.  It uses
        the full configured uncompressed budget as RAW; shared TTT divides the
        same budget between HANDOFF and RAW while a commit is in flight.
        """

        rows = []
        capacity = self.experiment_config.data.uncompressed_history_tokens
        for batch_index in range(timeline_embeddings.shape[0]):
            valid = timeline_embeddings[batch_index][timeline_valid_mask[batch_index]]
            rows.append(valid[-capacity:])
        return self._pad_embedding_rows(
            rows, self.experiment_config.model.hidden_size
        )

    def _pack_visible_prefix_and_call(
        self,
        kwargs: Dict[str, Any],
        visible_embeddings: torch.Tensor,
        visible_mask: torch.Tensor,
        metrics: Dict[str, torch.Tensor],
    ) -> Any:
        source_input_ids = kwargs.pop("causal_source_input_ids", None)
        source_n_speech_tokens = kwargs.pop(
            "causal_source_n_speech_tokens", None
        )
        suffix_start_positions = kwargs.pop(
            "causal_suffix_start_positions", None
        )
        source_full_lengths = kwargs.pop("causal_full_lengths", None)
        causal_fields = (
            source_input_ids,
            source_n_speech_tokens,
            suffix_start_positions,
            source_full_lengths,
        )
        if any(value is not None for value in causal_fields) and any(
            value is None for value in causal_fields
        ):
            raise ValueError("Incomplete causal answer-suffix inputs")
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is None:
            input_ids = kwargs.get("input_ids")
            if input_ids is None:
                raise ValueError("Timeline prefix packing requires input_ids")
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
            kwargs["attention_mask"] = attention_mask
        if not bool(visible_mask.any().item()):
            self.last_memory_metrics = dict(metrics)
            self.last_memory_metrics["memory_prefix_tokens"] = visible_embeddings.new_zeros(())
            if source_input_ids is None:
                return self._call_base_with_chunked_speech(kwargs)
            return self._call_with_prefix(
                kwargs,
                visible_embeddings,
                visible_mask,
                None,
                source_input_ids=source_input_ids,
                source_n_speech_tokens=source_n_speech_tokens,
                suffix_start_positions=suffix_start_positions,
                source_full_lengths=source_full_lengths,
            )
        # A causal-answer source has already had its duplicated query/BOS
        # removed, while the replayed timeline owns the entire preceding
        # sequence. It must therefore be prepended before the assistant header.
        # Runtime query prefills retain their own BOS and use the configured
        # insertion position instead.
        insertion_position = (
            0
            if source_input_ids is not None
            else int(self.experiment_config.data.prefix_insert_position)
        )
        insertion_positions = torch.full(
            (attention_mask.shape[0],),
            insertion_position,
            dtype=torch.long,
            device=attention_mask.device,
        )
        # Delimiters are already composed around committed memory only; asking
        # the generic packer to add another pair would incorrectly wrap handoff.
        plan = self.prefix_packer.make_plan(
            attention_mask,
            visible_mask,
            insertion_positions,
            include_delimiters=False,
        )
        self.last_prefix_plan = plan
        expanded_kwargs = self._expand_model_fields(kwargs, plan)
        self.last_memory_metrics = dict(metrics)
        self.last_memory_metrics.update(
            {
                "causal_answer_tokens": plan.raw_lengths.float().mean().detach(),
                "memory_prefix_tokens": plan.prefix_lengths.float().mean().detach(),
                "packed_tokens": plan.packed_lengths.float().mean().detach(),
                "prefix_insert_position": insertion_positions.float().mean(),
            }
        )
        return self._call_with_prefix(
            expanded_kwargs,
            visible_embeddings,
            visible_mask,
            plan,
            source_input_ids=source_input_ids,
            source_n_speech_tokens=source_n_speech_tokens,
            suffix_start_positions=suffix_start_positions,
            source_full_lengths=source_full_lengths,
        )

    def runtime_prefill(
        self,
        visible_embeddings: torch.Tensor,
        visible_mask: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        """Build a fresh evaluation/demo KV cache for one memory version."""

        if kwargs.get("past_key_values") is not None:
            raise ValueError("A memory refresh prefill must start from an empty KV cache")
        kwargs["use_cache"] = True
        metrics = {"runtime_kv_rebuild": visible_embeddings.new_tensor(1.0)}
        return self._pack_visible_prefix_and_call(
            kwargs, visible_embeddings, visible_mask, metrics
        )

    def runtime_decode(self, **kwargs: Any) -> Any:
        """Decode after prefill without reinserting an already-cached prefix."""

        if kwargs.get("past_key_values") is None:
            raise ValueError("Runtime decode requires the cache produced by prefill")
        kwargs["use_cache"] = True
        return self._call_base_with_chunked_speech(kwargs)

    def replay_stream_episode(self, episode):
        """STREAM INPUT: encode frozen audio on this rank and consume immediately.

        Descriptors contain no gold answers. Do not put a no_grad context around
        this method in joint training: only the encoder iterator is frozen.
        """
        import json
        from pathlib import Path
        from lhotse import Fbank, FbankConfig
        from ..data.streaming import open_episode
        from ..data.timeline_stream import ConvTimelineStream
        device = next(self.parameters()).device
        decoder = self.base_model.model
        embed = decoder.get_input_embeddings()
        delta = json.loads(Path(self.experiment_config.upstream.architecture_config).read_text())['data_args']['delta']
        with open_episode(episode) as (history, query):
            stream = ConvTimelineStream(history,query,self.stream_tokenizer,self.base_model,
                embed,Fbank(FbankConfig(num_mel_bins=128)),float(delta),device,
                echo_ratio=self.experiment_config.data.simple_mode_echo_ratio,
                chunk_tokens=self.experiment_config.data.stream_chunk_tokens,
                train_speech_adapter=self.experiment_config.training.train_speech_adapter)
            pieces = self._replay_shared_streams([stream])
        visible, mask = self.compose_visible_prefix(*pieces[:6])
        metrics = pieces[6]
        for name,value in stream.stats.items():
            if value is not None and isinstance(value,(int,float)):
                metrics[name] = visible.new_tensor(float(value),dtype=torch.float32)
        return visible,mask,metrics

    def forward(
        self,
        stream_episodes: Optional[Sequence[Dict[str, Any]]] = None,
        timeline_embeddings: Optional[torch.Tensor] = None,
        timeline_valid_mask: Optional[torch.Tensor] = None,
        timeline_token_kinds: Optional[torch.Tensor] = None,
        timeline_turn_ids: Optional[torch.Tensor] = None,
        timeline_segment_ids: Optional[torch.Tensor] = None,
        timeline_order_ids: Optional[torch.Tensor] = None,
        timeline_oracle_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        """Replay one full timeline, then run one final training prefix forward."""

        kwargs.pop("num_items_in_batch", None)
        # Training performs one final prefix forward after timeline replay.
        # KV rebuilds belong exclusively to CausalEvaluationRuntime/demo.
        kwargs["use_cache"] = False
        self.last_prefix_plan = None
        if stream_episodes is not None:
            if any(x is not None for x in (timeline_embeddings,timeline_valid_mask)):
                raise ValueError('Choose streaming or sidecar input, not both')
            if self.setup_spec.setup_id != 4 or len(stream_episodes) != 1:
                raise ValueError('Streaming currently supports setup 4, microbatch 1')
            visible,mask,metrics = self.replay_stream_episode(stream_episodes[0])
            return self._pack_visible_prefix_and_call(kwargs,visible,mask,metrics)
        required = {
            "timeline_embeddings": timeline_embeddings,
            "timeline_valid_mask": timeline_valid_mask,
            "timeline_token_kinds": timeline_token_kinds,
            "timeline_turn_ids": timeline_turn_ids,
            "timeline_segment_ids": timeline_segment_ids,
            "timeline_order_ids": timeline_order_ids,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError("Missing full timeline inputs: %s" % ", ".join(missing))
        assert timeline_embeddings is not None
        assert timeline_valid_mask is not None
        if self.setup_spec.setup_id == 1:
            raw_embeddings, raw_mask = self._causal_raw_suffix(
                timeline_embeddings, timeline_valid_mask
            )
            metrics = {
                "setup_id": timeline_embeddings.new_tensor(1.0),
                "raw_history_tokens": raw_mask.sum(dim=1).float().mean(),
                "ttt_updates": timeline_embeddings.new_zeros(()),
                "compression_commits": timeline_embeddings.new_zeros(()),
            }
            return self._pack_visible_prefix_and_call(
                kwargs, raw_embeddings, raw_mask, metrics
            )
        if self.setup_spec.setup_id != 4:
            raise NotImplementedError(
                "The clean causal timeline path currently supports the source "
                "baseline and shared-TTT setup 4"
            )
        assert timeline_token_kinds is not None
        assert timeline_turn_ids is not None
        assert timeline_segment_ids is not None
        assert timeline_order_ids is not None
        (
            memory_embeddings,
            memory_mask,
            handoff_embeddings,
            handoff_mask,
            raw_embeddings,
            raw_mask,
            metrics,
        ) = self._replay_shared_timeline(
            timeline_embeddings,
            timeline_valid_mask,
            timeline_token_kinds,
            timeline_turn_ids,
            timeline_segment_ids,
            timeline_order_ids,
            timeline_oracle_mask,
        )
        visible_embeddings, visible_mask = self.compose_visible_prefix(
            memory_embeddings,
            memory_mask,
            handoff_embeddings,
            handoff_mask,
            raw_embeddings,
            raw_mask,
        )
        return self._pack_visible_prefix_and_call(
            kwargs,
            visible_embeddings,
            visible_mask,
            metrics,
        )

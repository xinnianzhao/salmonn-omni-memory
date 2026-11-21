"""Pure PyTorch reference implementation of the shared TTT-MEM update."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..config import MemoryConfig
from .replay import HistoryReplayBatch
from .types import FastWeightState, MemoryModality, TTTStepOutput, UpdateMode


class SharedTTTLayer(nn.Module):
    """Two-layer per-head fast MLP with reconstruction and lag objectives."""

    def __init__(self, hidden_size: int, config: MemoryConfig) -> None:
        super().__init__()
        if hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = config.num_heads
        self.head_dim = hidden_size // config.num_heads
        self.fast_hidden_dim = self.head_dim * config.hidden_ratio
        self.eta_base = config.eta_base
        self.long_span_weight = config.long_span_weight
        self.history_replay_weight = config.history_replay_weight
        self.fast_weight_fp32 = config.fast_weight_fp32
        self.modality_balanced_loss = config.modality_balanced_loss
        self.reconstruction_target = config.reconstruction_target
        self.shuffle_reconstruction_targets = config.shuffle_reconstruction_targets
        self.detached_update_backend = config.detached_update_backend
        self.gate_init = config.gate_init
        self.rms_residual_enabled = config.rms_residual_enabled
        self.rms_residual_alpha = config.rms_residual_alpha
        self.rms_residual_audio_alpha = config.rms_residual_audio_alpha
        self.rms_residual_text_alpha = config.rms_residual_text_alpha
        self.rms_residual_learnable = config.rms_residual_learnable
        self._validate_residual_configuration()
        self.rms_residual_audio_init = (
            self.rms_residual_audio_alpha
            if self.rms_residual_audio_alpha is not None
            else self.rms_residual_alpha
        )
        self.rms_residual_text_init = (
            self.rms_residual_text_alpha
            if self.rms_residual_text_alpha is not None
            else self.rms_residual_alpha
        )

        self.query_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.key_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.value_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.long_key_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.long_value_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.output_projection = nn.Linear(hidden_size, hidden_size, bias=True)
        self.output_norm = nn.LayerNorm(hidden_size, eps=1.0e-6)

        self.initial_w1 = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim, self.fast_hidden_dim)
        )
        self.initial_b1 = nn.Parameter(
            torch.empty(self.num_heads, 1, self.fast_hidden_dim)
        )
        self.initial_w2 = nn.Parameter(
            torch.empty(self.num_heads, self.fast_hidden_dim, self.head_dim)
        )
        self.initial_b2 = nn.Parameter(torch.empty(self.num_heads, 1, self.head_dim))
        self.inner_norm_weight = nn.Parameter(torch.ones(self.num_heads, self.head_dim))
        self.inner_norm_bias = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))
        self.eta_weight = nn.Parameter(torch.empty(self.num_heads, hidden_size))
        self.eta_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.residual_gate = nn.Parameter(
            torch.full((hidden_size,), float(config.gate_init))
        )
        if self.rms_residual_learnable:
            # Learn a zero-centered offset instead of the absolute logit.  Under
            # DeepSpeed BF16 an absolute audio logit near -1.1 cannot accumulate
            # the small updates used by the outer optimizer, while a zero-centered
            # BF16 offset retains those updates.  The fixed base logit is added in
            # FP32 immediately before sigmoid.
            self.rms_residual_audio_logit_offset = nn.Parameter(torch.zeros(()))
            self.rms_residual_text_logit_offset = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("rms_residual_audio_logit_offset", None)
            self.register_parameter("rms_residual_text_logit_offset", None)
        self.reset_parameters()

    def _validate_residual_configuration(self) -> None:
        """Reject incomplete or out-of-range RMS residual settings."""

        if not isinstance(self.rms_residual_enabled, bool):
            raise ValueError("rms_residual_enabled must be a boolean")
        if not self.rms_residual_enabled and self.rms_residual_learnable:
            raise ValueError("Learnable RMS residual requires rms_residual_enabled=true")
        overrides = (
            self.rms_residual_audio_alpha,
            self.rms_residual_text_alpha,
        )
        if self.rms_residual_alpha is None and any(
            value is not None for value in overrides
        ):
            raise ValueError(
                "Modality-specific RMS residual alpha requires a shared alpha"
            )
        for value in (self.rms_residual_alpha, *overrides):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError("RMS residual alpha must be in [0, 1]")
        if self.rms_residual_learnable:
            if self.rms_residual_alpha is None:
                raise ValueError("Learnable RMS residual requires a shared alpha")
            resolved = tuple(
                self.rms_residual_alpha if value is None else value
                for value in overrides
            )
            if any(not 0.0 < float(value) < 1.0 for value in resolved):
                raise ValueError(
                    "Learnable audio/text RMS residual alpha must start in (0, 1)"
                )

    @staticmethod
    def _alpha_logit(alpha: float) -> float:
        """Convert a strict unit-interval initialization to an unconstrained logit."""

        return math.log(alpha / (1.0 - alpha))

    def _residual_alpha_tensor(
        self,
        modality_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Expand shared and optional audio/text coefficients per token."""

        # ABLATION INTERFACE: no-RMS uses x + tanh(gate) * transformed, without
        # the fixed alpha or token-wise amplitude matching. All upstream-style
        # inner/output normalization and the residual gate are unchanged.
        if not self.rms_residual_enabled or self.rms_residual_alpha is None:
            return None
        alpha = torch.full_like(
            modality_ids,
            float(self.rms_residual_alpha),
            dtype=dtype,
        )
        for modality, value, logit in (
            (
                MemoryModality.AUDIO,
                self.rms_residual_audio_init,
                self.rms_residual_audio_logit_offset,
            ),
            (
                MemoryModality.TEXT,
                self.rms_residual_text_init,
                self.rms_residual_text_logit_offset,
            ),
        ):
            if value is not None:
                resolved = (
                    torch.sigmoid(
                        logit.float()
                        + logit.new_tensor(
                            self._alpha_logit(float(value)),
                            dtype=torch.float32,
                        )
                    ).to(dtype=dtype)
                    if logit is not None
                    else alpha.new_tensor(float(value))
                )
                alpha = torch.where(
                    modality_ids == int(modality),
                    resolved,
                    alpha,
                )
        return alpha.unsqueeze(-1)

    @staticmethod
    def _masked_token_mean(
        values: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Average a scalar per token over valid sequence positions."""

        return (
            values.float() * valid_mask.to(dtype=torch.float32)
        ).sum() / valid_mask.sum().clamp_min(1)

    @staticmethod
    def _safe_token_rms(values: torch.Tensor) -> torch.Tensor:
        """Exact RMS at nonzero inputs; define zero's gradient as zero.

        NUMERICAL FIX: guard the INPUT of sqrt, not just its output/divisor.
        A masked sqrt(0) still receives 0 * inf in backward and poisons the
        writer. The constant is used only on exactly-zero mean squares; normal
        residual amplitudes and the existing alpha/epsilon policy are unchanged.
        """
        mean_square = values.square().mean(dim=-1)
        zero = mean_square == 0
        # NaN/Inf are NOT converted to zeros: the numerical guards must fail.
        safe_input = torch.where(zero, torch.ones_like(mean_square), mean_square)
        return torch.where(zero, torch.zeros_like(mean_square), safe_input.sqrt())

    def _compose_candidates(
        self,
        residual_base_embeddings: torch.Tensor,
        transformed: torch.Tensor,
        modality_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compose legacy or RMS-controlled residual candidates and diagnostics."""

        gated_delta = torch.tanh(self.residual_gate) * transformed
        compute_dtype = (
            torch.float32
            if residual_base_embeddings.dtype in (torch.float16, torch.bfloat16)
            else residual_base_embeddings.dtype
        )
        raw_float = residual_base_embeddings.to(dtype=compute_dtype)
        delta_float = gated_delta.to(dtype=compute_dtype)
        raw_rms = self._safe_token_rms(raw_float)
        delta_rms_before = self._safe_token_rms(delta_float)
        alpha = self._residual_alpha_tensor(modality_ids, compute_dtype)
        if alpha is None:
            candidates_float = raw_float + delta_float
            rms_enabled = 0.0
        else:
            scale = raw_rms.unsqueeze(-1) / delta_rms_before.unsqueeze(-1).clamp_min(
                1.0e-8
            )
            scale = torch.where(
                delta_rms_before.unsqueeze(-1) > 1.0e-8,
                scale,
                torch.zeros_like(scale),
            )
            candidates_float = raw_float + alpha * scale * delta_float
            rms_enabled = 1.0

        applied_delta = candidates_float - raw_float
        applied_delta_rms = self._safe_token_rms(applied_delta)
        residual_ratio = applied_delta_rms / raw_rms.clamp_min(1.0e-8)
        diagnostics: Dict[str, torch.Tensor] = {
            "rms_residual_enabled": raw_rms.new_tensor(rms_enabled),
            "rms_residual_learnable": raw_rms.new_tensor(
                float(self.rms_residual_learnable)
            ),
            "raw_token_rms": self._masked_token_mean(raw_rms, valid_mask),
            "delta_rms_before_normalization": self._masked_token_mean(
                delta_rms_before,
                valid_mask,
            ),
            "delta_rms_after_scaling": self._masked_token_mean(
                applied_delta_rms,
                valid_mask,
            ),
            "relative_residual_rms": self._masked_token_mean(
                residual_ratio,
                valid_mask,
            ),
        }
        for name, modality in (
            ("audio", MemoryModality.AUDIO),
            ("text", MemoryModality.TEXT),
            ("boundary", MemoryModality.BOUNDARY),
            ("state", MemoryModality.STATE),
        ):
            modality_mask = valid_mask & (modality_ids == int(modality))
            diagnostics[f"relative_residual_rms_{name}"] = self._masked_token_mean(
                residual_ratio,
                modality_mask,
            )
            alpha_values = (
                torch.zeros_like(residual_ratio)
                if alpha is None
                else alpha.squeeze(-1)
            )
            diagnostics[f"rms_residual_alpha_{name}"] = self._masked_token_mean(
                alpha_values,
                modality_mask,
            )
        return candidates_float.to(dtype=residual_base_embeddings.dtype), diagnostics

    def reset_parameters(self) -> None:
        for projection in (
            self.query_projection,
            self.key_projection,
            self.value_projection,
            self.long_key_projection,
            self.long_value_projection,
            self.output_projection,
        ):
            nn.init.normal_(projection.weight, mean=0.0, std=0.02)
            nn.init.zeros_(projection.bias)
        nn.init.normal_(self.initial_w1, mean=0.0, std=0.02)
        nn.init.zeros_(self.initial_b1)
        nn.init.normal_(self.initial_w2, mean=0.0, std=0.02)
        nn.init.zeros_(self.initial_b2)
        nn.init.ones_(self.inner_norm_weight)
        nn.init.zeros_(self.inner_norm_bias)
        nn.init.normal_(self.eta_weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.eta_bias)
        nn.init.constant_(self.residual_gate, self.gate_init)
        if self.rms_residual_audio_logit_offset is not None:
            nn.init.zeros_(self.rms_residual_audio_logit_offset)
        if self.rms_residual_text_logit_offset is not None:
            nn.init.zeros_(self.rms_residual_text_logit_offset)
        self.output_norm.reset_parameters()

    def initial_state(
        self,
        batch_size: int,
        detached: bool = False,
    ) -> FastWeightState:
        parameters = (
            self.initial_w1,
            self.initial_b1,
            self.initial_w2,
            self.initial_b2,
        )
        if detached:
            parameters = tuple(parameter.detach() for parameter in parameters)
        expanded = tuple(
            parameter.unsqueeze(0).expand(batch_size, *parameter.shape).clone()
            for parameter in parameters
        )
        return FastWeightState(*expanded)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, sequence_length, _ = tensor.shape
        return tensor.transpose(1, 2).reshape(
            batch_size, sequence_length, self.hidden_size
        )

    def _key_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        heads = self._split_heads(tensor)
        return heads.float() if self.fast_weight_fp32 else heads

    def _head_layer_norm(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = tensor.mean(dim=-1, keepdim=True)
        variance = tensor.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (tensor - mean) * torch.rsqrt(variance + 1.0e-8)
        return (
            normalized * self.inner_norm_weight[None, :, None, :]
            + self.inner_norm_bias[None, :, None, :]
        )

    def _fast_mlp_raw(
        self,
        inputs: torch.Tensor,
        state: FastWeightState,
    ) -> torch.Tensor:
        # Fast-state accumulation and its matmuls must not be silently recast
        # by Trainer's BF16 autocast. Projections/LLM can remain BF16.
        context = (
            torch.autocast(inputs.device.type, enabled=False)
            if self.fast_weight_fp32
            else nullcontext()
        )
        with context:
            inputs = inputs.to(state.w1.dtype)
            hidden = torch.matmul(inputs, state.w1) + state.b1
            hidden = F.gelu(hidden, approximate="tanh")
            return torch.matmul(hidden, state.w2) + state.b2

    def _fast_read(
        self,
        inputs: torch.Tensor,
        state: FastWeightState,
    ) -> torch.Tensor:
        return self._head_layer_norm(self._fast_mlp_raw(inputs, state)) + inputs.to(state.w1.dtype)

    def _target(self, value: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return self._head_layer_norm(value - key) + key

    def _project_current(
        self,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        role_ids: Optional[torch.Tensor],
        segment_ids: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        if self.reconstruction_target == "segment_denoising":
            if role_ids is None or segment_ids is None:
                raise ValueError(
                    "Segment-denoising reconstruction requires role_ids and "
                    "segment_ids"
                )
            contexts, target_values, shuffle_fraction = (
                self._segment_denoising_inputs(
                    embeddings,
                    valid_mask,
                    modality_ids,
                    role_ids,
                    segment_ids,
                )
            )
            query = F.normalize(
                self._key_heads(self.query_projection(contexts)), p=2, dim=-1
            )
            key = F.normalize(
                self._key_heads(self.key_projection(contexts)), p=2, dim=-1
            )
            # The target is a fixed prototype in the original embedding space.
            # Detaching it prevents a learned value projection from collapsing the
            # denoising task while the outer task still trains the read/write path.
            value = self._split_heads(target_values.detach())
            diagnostics = {
                "segment_denoising_target_enabled": embeddings.new_tensor(1.0),
                "reconstruction_target_shuffle_enabled": embeddings.new_tensor(
                    float(self.shuffle_reconstruction_targets)
                ),
                "reconstruction_target_shuffle_fraction": shuffle_fraction,
            }
            return query, key, self._target(value, key), diagnostics

        query = F.normalize(
            self._key_heads(self.query_projection(embeddings)), p=2, dim=-1
        )
        key = F.normalize(
            self._key_heads(self.key_projection(embeddings)), p=2, dim=-1
        )
        value = self._split_heads(self.value_projection(embeddings))
        diagnostics = {
            "segment_denoising_target_enabled": embeddings.new_tensor(0.0),
            "reconstruction_target_shuffle_enabled": embeddings.new_tensor(0.0),
            "reconstruction_target_shuffle_fraction": embeddings.new_tensor(0.0),
        }
        return query, key, self._target(value, key), diagnostics

    def _segment_denoising_inputs(
        self,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        role_ids: torch.Tensor,
        segment_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build leave-one-token-out contexts and fixed segment prototypes.

        The negative control rotates prototypes only among segments with the same
        modality and role.  This preserves superficial type information while
        breaking the semantic association between an input segment and its target.
        Segments without a matched partner remain unchanged and are excluded from
        the reported shuffle fraction.
        """

        contexts = torch.zeros_like(embeddings)
        targets = torch.zeros_like(embeddings)
        shuffled_tokens = torch.zeros(
            (), dtype=torch.long, device=valid_mask.device
        )
        valid_tokens = valid_mask.sum().clamp_min(1)

        for batch_index in range(embeddings.shape[0]):
            records = []
            valid_segments = torch.unique_consecutive(
                segment_ids[batch_index][valid_mask[batch_index]]
            )
            for segment_id in valid_segments:
                if segment_id.item() < 0:
                    continue
                mask = valid_mask[batch_index] & (
                    segment_ids[batch_index] == segment_id
                )
                token_count = mask.sum()
                if not token_count.item():
                    continue
                segment_tokens = embeddings[batch_index, mask]
                # Accumulate prototypes in FP32, then cast before indexed writes.
                # Under inference autocast, BF16 division can otherwise promote the
                # source to FP32 and make index_put reject the BF16 destination.
                token_sum = segment_tokens.float().sum(dim=0)
                prototype = (token_sum / token_count.float()).to(
                    dtype=embeddings.dtype
                )
                if token_count.item() > 1:
                    contexts[batch_index, mask] = (
                        (
                            token_sum.unsqueeze(0) - segment_tokens.float()
                        )
                        / (token_count - 1).float()
                    ).to(dtype=embeddings.dtype)
                else:
                    contexts[batch_index, mask] = prototype
                targets[batch_index, mask] = prototype
                first_index = torch.nonzero(mask, as_tuple=False)[0, 0]
                group = (
                    int(modality_ids[batch_index, first_index].item()),
                    int(role_ids[batch_index, first_index].item()),
                )
                records.append((mask, prototype, group))

            if not self.shuffle_reconstruction_targets:
                continue
            grouped: Dict[Tuple[int, int], list] = {}
            for record in records:
                grouped.setdefault(record[2], []).append(record)
            for group_records in grouped.values():
                if len(group_records) < 2:
                    continue
                rotated = group_records[1:] + group_records[:1]
                for (source_mask, _, _), (_, target_prototype, _) in zip(
                    group_records,
                    rotated,
                ):
                    targets[batch_index, source_mask] = target_prototype
                    shuffled_tokens = shuffled_tokens + source_mask.sum()

        shuffle_fraction = shuffled_tokens.to(torch.float32) / valid_tokens.to(
            torch.float32
        )
        return contexts, targets, shuffle_fraction

    def _project_long(
        self,
        current: torch.Tensor,
        lagged: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = F.normalize(
            self._key_heads(self.long_key_projection(current)), p=2, dim=-1
        )
        value = self._split_heads(self.long_value_projection(lagged))
        return key, self._target(value, key)

    def _reduce_token_loss(
        self,
        values: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> torch.Tensor:
        mask = valid_mask[:, None, :].to(values.dtype)
        if not self.modality_balanced_loss:
            denominator = (mask.sum(dim=(1, 2)) * values.shape[1]).clamp_min(1.0)
            per_conversation = (values * mask).sum(dim=(1, 2)) / denominator
            return per_conversation.sum()

        losses = []
        for modality in (MemoryModality.AUDIO, MemoryModality.TEXT):
            modality_mask = (valid_mask & (modality_ids == int(modality)))[
                :, None, :
            ].to(values.dtype)
            token_count = modality_mask.sum(dim=(1, 2))
            denominator = (token_count * values.shape[1]).clamp_min(1.0)
            active = (token_count > 0).to(values.dtype)
            per_conversation = (values * modality_mask).sum(dim=(1, 2)) / denominator
            losses.append(active * per_conversation)
        return sum(losses).sum()

    def _per_modality_metrics(
        self,
        prefix: str,
        values: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        metrics: Dict[str, torch.Tensor] = {}
        for name, modality in (
            ("audio", MemoryModality.AUDIO),
            ("text", MemoryModality.TEXT),
        ):
            modality_mask = (valid_mask & (modality_ids == int(modality)))[
                :, None, :
            ].to(values.dtype)
            token_count = modality_mask.sum()
            denominator = (token_count * values.shape[1]).clamp_min(1.0)
            metrics[f"{prefix}_{name}"] = (
                (values * modality_mask).sum() / denominator
            ).detach()
            metrics[f"{prefix}_{name}_tokens"] = token_count.detach()
        return metrics

    def _inner_objective(
        self,
        state: FastWeightState,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        role_ids: Optional[torch.Tensor],
        segment_ids: Optional[torch.Tensor],
        lagged_embeddings: Optional[torch.Tensor],
        lagged_mask: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        query, key, target, target_diagnostics = self._project_current(
            embeddings,
            valid_mask,
            modality_ids,
            role_ids,
            segment_ids,
        )
        prediction = self._fast_read(key, state)
        reconstruction_per_token = (prediction.float() - target.float()).pow(2).mean(-1)
        reconstruction_loss = self._reduce_token_loss(
            reconstruction_per_token, valid_mask, modality_ids
        )
        diagnostics = self._per_modality_metrics(
            "reconstruction",
            reconstruction_per_token,
            valid_mask,
            modality_ids,
        )
        diagnostics.update(target_diagnostics)

        long_loss = reconstruction_loss.new_zeros(())
        if lagged_embeddings is not None and lagged_mask is not None:
            long_key, long_target = self._project_long(embeddings, lagged_embeddings)
            long_prediction = self._fast_read(long_key, state)
            long_valid = valid_mask & lagged_mask
            long_per_token = (
                (long_prediction.float() - long_target.float()).pow(2).mean(-1)
            )
            long_loss = self._reduce_token_loss(
                long_per_token, long_valid, modality_ids
            )
            diagnostics.update(
                self._per_modality_metrics(
                    "long_span",
                    long_per_token,
                    long_valid,
                    modality_ids,
                )
            )
        total = reconstruction_loss + self.long_span_weight * long_loss
        return total, reconstruction_loss, long_loss, query, diagnostics

    def _learning_rate(
        self,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        context = (
            torch.autocast(embeddings.device.type, enabled=False)
            if self.fast_weight_fp32
            else nullcontext()
        )
        with context:
            values = embeddings.float() if self.fast_weight_fp32 else embeddings
            mask = valid_mask.unsqueeze(-1).to(values.dtype)
            mean_input = (values * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            logits = torch.einsum(
                "bd,hd->bh", mean_input, self.eta_weight.to(values.dtype)
            )
            logits = logits + self.eta_bias[None, :].to(values.dtype)
            return self.eta_base * torch.sigmoid(logits) / float(self.head_dim)

    @staticmethod
    def _active_conversations(mask: torch.Tensor) -> torch.Tensor:
        """Count batch rows with at least one valid token for loss logging."""

        return mask.any(dim=-1).sum().to(torch.float32).clamp_min(1.0)

    @staticmethod
    def _global_norm(tensors: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        total = sum(tensor.float().pow(2).sum() for tensor in tensors)
        return total.sqrt()

    def _updated_state(
        self,
        state: FastWeightState,
        gradients: Tuple[torch.Tensor, ...],
        eta: torch.Tensor,
    ) -> FastWeightState:
        scale = eta[:, :, None, None]
        return FastWeightState(
            *(
                parameter - scale * gradient
                for parameter, gradient in zip(state.tensors(), gradients)
            )
        )

    def _state_gradients(
        self, loss: torch.Tensor, state: FastWeightState, create_graph: bool
    ) -> Tuple[torch.Tensor, ...]:
        # create_graph backward matmuls can themselves be autocast. Disabling
        # autocast only for the forward fast MLP is insufficient for parity
        # with the FP32 explicit inference update.
        context = (
            torch.autocast(state.w1.device.type, enabled=False)
            if self.fast_weight_fp32
            else nullcontext()
        )
        with context:
            return torch.autograd.grad(
                loss, state.tensors(), create_graph=create_graph, allow_unused=False
            )

    def _token_weights(
        self,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not self.modality_balanced_loss:
            mask = valid_mask[:, None, :].to(dtype)
            denominator = (
                mask.sum(dim=(1, 2), keepdim=True) * self.num_heads
            ).clamp_min(1.0)
            return mask / denominator

        weights = torch.zeros(
            valid_mask.shape[0],
            1,
            valid_mask.shape[1],
            dtype=dtype,
            device=valid_mask.device,
        )
        for modality in (MemoryModality.AUDIO, MemoryModality.TEXT):
            mask = (valid_mask & (modality_ids == int(modality)))[:, None, :].to(dtype)
            denominator = (
                mask.sum(dim=(1, 2), keepdim=True) * self.num_heads
            ).clamp_min(1.0)
            weights = weights + mask / denominator
        return weights

    def _explicit_objective_term(
        self,
        state: FastWeightState,
        inputs: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        gate_embeddings: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        context = (
            torch.autocast(inputs.device.type, enabled=False)
            if self.fast_weight_fp32
            else nullcontext()
        )
        with context:
            return self._explicit_objective_term_impl(
                state, inputs, target, valid_mask, modality_ids
            )

    def _explicit_objective_term_impl(
        self,
        state: FastWeightState,
        inputs: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        loss, gradients, _ = self._explicit_mlp_terms(
            state, inputs, target, valid_mask, modality_ids
        )
        return loss, gradients

    def _explicit_mlp_terms(
        self,
        state: FastWeightState,
        inputs: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        update_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor]:
        """Shared MLP/LN derivative; opt-in weights use upstream half-L2 sum.

        The None branch retains the exact legacy reduction and operation order.
        ``update_weights`` already contains token-wise gates and token weights;
        it must NOT be averaged over heads/features or multiplied by gates again.
        """
        x = inputs.float()
        w1 = state.w1.float()
        b1 = state.b1.float()
        w2 = state.w2.float()
        b2 = state.b2.float()
        z1 = torch.matmul(x, w1) + b1
        hidden = F.gelu(z1, approximate="tanh")
        z2 = torch.matmul(hidden, w2) + b2

        mean = z2.mean(dim=-1, keepdim=True)
        variance = z2.var(dim=-1, keepdim=True, unbiased=False)
        inverse_std = torch.rsqrt(variance + 1.0e-8)
        normalized = (z2 - mean) * inverse_std
        gamma = self.inner_norm_weight.float()[None, :, None, :]
        beta = self.inner_norm_bias.float()[None, :, None, :]
        prediction = normalized * gamma + beta + x
        difference = prediction - target.float()
        per_token_mse = difference.pow(2).mean(dim=-1)
        if update_weights is None:
            token_weights = self._token_weights(valid_mask, modality_ids, torch.float32)
            loss = (per_token_mse * token_weights).sum()
            grad_prediction = (
                2.0 * difference / float(self.head_dim) * token_weights.unsqueeze(-1)
            )
        else:
            loss = (0.5 * difference.square().sum(dim=-1) * update_weights).sum()
            grad_prediction = difference * update_weights.unsqueeze(-1)
        grad_normalized = grad_prediction * gamma
        grad_z2 = (
            inverse_std
            / float(self.head_dim)
            * (
                float(self.head_dim) * grad_normalized
                - grad_normalized.sum(dim=-1, keepdim=True)
                - normalized * (grad_normalized * normalized).sum(dim=-1, keepdim=True)
            )
        )
        grad_w2 = torch.matmul(hidden.transpose(-1, -2), grad_z2)
        grad_b2 = grad_z2.sum(dim=-2, keepdim=True)
        grad_hidden = torch.matmul(grad_z2, w2.transpose(-1, -2))
        coefficient = 0.7978845608028654
        tanh_argument = coefficient * (z1 + 0.044715 * z1.pow(3))
        tanh_value = torch.tanh(tanh_argument)
        gelu_derivative = 0.5 * (1.0 + tanh_value) + 0.5 * z1 * (
            1.0 - tanh_value.pow(2)
        ) * coefficient * (1.0 + 3.0 * 0.044715 * z1.pow(2))
        grad_z1 = grad_hidden * gelu_derivative
        grad_w1 = torch.matmul(x.transpose(-1, -2), grad_z1)
        grad_b1 = grad_z1.sum(dim=-2, keepdim=True)
        gradients = (
            grad_w1.to(state.w1.dtype),
            grad_b1.to(state.b1.dtype),
            grad_w2.to(state.w2.dtype),
            grad_b2.to(state.b2.dtype),
        )
        return loss, gradients, per_token_mse

    def _explicit_inner_gradients(
        self,
        state: FastWeightState,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        role_ids: Optional[torch.Tensor],
        segment_ids: Optional[torch.Tensor],
        lagged_embeddings: Optional[torch.Tensor],
        lagged_mask: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Tuple[torch.Tensor, ...],
        Dict[str, torch.Tensor],
    ]:
        with torch.no_grad():
            query, key, target, diagnostics = self._project_current(
                embeddings,
                valid_mask,
                modality_ids,
                role_ids,
                segment_ids,
            )
            reconstruction, reconstruction_gradients = self._explicit_objective_term(
                state,
                key,
                target,
                valid_mask,
                modality_ids,
            )
            long_loss = reconstruction.new_zeros(())
            long_gradients = tuple(
                torch.zeros_like(gradient) for gradient in reconstruction_gradients
            )
            if lagged_embeddings is not None and lagged_mask is not None:
                long_key, long_target = self._project_long(
                    embeddings, lagged_embeddings
                )
                long_valid = valid_mask & lagged_mask
                long_loss, long_gradients = self._explicit_objective_term(
                    state,
                    long_key,
                    long_target,
                    long_valid,
                    modality_ids,
                )
            gradients = tuple(
                reconstruction_gradient + self.long_span_weight * long_gradient
                for reconstruction_gradient, long_gradient in zip(
                    reconstruction_gradients, long_gradients
                )
            )
            total = reconstruction + self.long_span_weight * long_loss
        return total, reconstruction, long_loss, query, gradients, diagnostics

    def _project_history(
        self,
        history: Optional[HistoryReplayBatch],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if (
            history is None
            or self.history_replay_weight == 0
            or not bool(history.valid_mask.any().item())
        ):
            return None
        key = self._split_heads(self.key_projection(history.embeddings)).float()
        # Padding must never create the singular normalization derivatives of
        # an all-zero key during the higher-order outer backward.
        key = torch.where(
            history.valid_mask[:, None, :, None], key, torch.ones_like(key)
        )
        key = F.normalize(key, p=2, dim=-1)
        value = self._split_heads(self.value_projection(history.embeddings)).float()
        # Same clean target space as reconstruction, not a prediction from W.
        target = self._target(value, key).detach()
        noisy_key = F.normalize(key * history.keep_features.to(key.dtype), p=2, dim=-1)
        return noisy_key, target

    def _history_loss(
        self,
        state: FastWeightState,
        history: Optional[HistoryReplayBatch],
        projected: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if history is None or projected is None:
            return state.w1.new_zeros((), dtype=torch.float32), {}
        key, target = projected
        per_token = (self._fast_read(key, state).float() - target).square().mean(-1)
        loss = self._reduce_token_loss(
            per_token, history.valid_mask, history.modality_ids
        )
        metrics = self._per_modality_metrics(
            "history_replay", per_token, history.valid_mask, history.modality_ids
        )
        return loss, metrics

    def step(
        self,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        state: FastWeightState,
        mode: UpdateMode,
        lagged_embeddings: Optional[torch.Tensor] = None,
        lagged_mask: Optional[torch.Tensor] = None,
        residual_base_embeddings: Optional[torch.Tensor] = None,
        role_ids: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
        history: Optional[HistoryReplayBatch] = None,
    ) -> TTTStepOutput:
        if residual_base_embeddings is None:
            residual_base_embeddings = embeddings
        if residual_base_embeddings.shape != embeddings.shape:
            raise ValueError(
                "residual_base_embeddings must match the structured input shape"
            )
        if not bool(valid_mask.any().item()):
            # A visibility-boundary flush may need an entirely padded minibatch
            # to preserve the fixed physical update schedule. It is a semantic
            # TTT step, but must not build a zero-loss higher-order graph: the
            # derivatives of normalized zero projections can otherwise leak NaN
            # through masked candidates during the outer backward pass.
            return TTTStepOutput(
                state=state,
                candidates=torch.zeros_like(residual_base_embeddings).detach(),
                metrics={"all_padding_noop": embeddings.new_ones(())},
            )
        if self.fast_weight_fp32:
            state = FastWeightState(*(tensor.float() for tensor in state.tensors()))
        # One sampled mask/clean target is reused for the gradient and post-loss.
        # Detached inference does not need a projection/outer parameter graph.
        with torch.set_grad_enabled(mode == UpdateMode.DIFFERENTIABLE):
            projected_history = self._project_history(history)
        history_loss = state.w1.new_zeros((), dtype=torch.float32)
        history_diagnostics = {}
        objective_mask = valid_mask
        if self.modality_balanced_loss:
            objective_mask = valid_mask & (
                (modality_ids == int(MemoryModality.AUDIO))
                | (modality_ids == int(MemoryModality.TEXT))
            )
        empty_objective = not bool(objective_mask.any().item()) and projected_history is None
        if empty_objective:
            # Boundary-only dual branch: candidates exist, but reconstruction
            # targets do not. Read the unchanged state, preserving boundary
            # candidates/outer reader gradients and the GLOBAL update clock.
            # Do not construct a zero-objective higher-order inner backward.
            with torch.set_grad_enabled(mode == UpdateMode.DIFFERENTIABLE):
                query, _, _, diagnostics = self._project_current(
                    embeddings, valid_mask, modality_ids, role_ids, segment_ids
                )
                updated = state if mode == UpdateMode.DIFFERENTIABLE else state.detach()
                readout = self._fast_read(query, updated)
            total = reconstruction = long_loss = history_loss
            gradients = tuple(torch.zeros_like(value) for value in state.tensors())
            eta = state.w1.new_zeros((embeddings.shape[0], self.num_heads))
        elif mode == UpdateMode.DIFFERENTIABLE:
            total, reconstruction, long_loss, query, diagnostics = (
                self._inner_objective(
                    state,
                    embeddings,
                    valid_mask,
                    modality_ids,
                    role_ids,
                    segment_ids,
                    lagged_embeddings,
                    lagged_mask,
                )
            )
            history_loss, history_diagnostics = self._history_loss(
                state, history, projected_history
            )
            total = total + self.history_replay_weight * history_loss
            gradients = self._state_gradients(total, state, create_graph=True)
            eta = self._learning_rate(embeddings, valid_mask)
            updated = self._updated_state(state, gradients, eta)
            readout = self._fast_read(query, updated)
        elif mode == UpdateMode.DETACHED:
            if self.detached_update_backend == "explicit":
                diagnostics = {}
                local_state = state.detach()
                total, reconstruction, long_loss, query, gradients, diagnostics = (
                    self._explicit_inner_gradients(
                        local_state,
                        embeddings.detach(),
                        valid_mask,
                        modality_ids,
                        role_ids,
                        segment_ids,
                        None
                        if lagged_embeddings is None
                        else lagged_embeddings.detach(),
                        lagged_mask,
                    )
                )
                with torch.no_grad():
                    if projected_history is not None and history is not None:
                        history_loss, history_gradients = self._explicit_objective_term(
                            local_state,
                            *projected_history,
                            history.valid_mask,
                            history.modality_ids,
                            gate_embeddings=history.embeddings,
                        )
                        gradients = tuple(
                            g + self.history_replay_weight * h
                            for g, h in zip(gradients, history_gradients)
                        )
                        total = total + self.history_replay_weight * history_loss
                        _, history_diagnostics = self._history_loss(
                            local_state, history, projected_history
                        )
                    eta = self._learning_rate(embeddings.detach(), valid_mask)
                    updated = self._updated_state(local_state, gradients, eta).detach()
            else:
                with torch.enable_grad():
                    local_state = FastWeightState(
                        *(
                            tensor.detach().requires_grad_(True)
                            for tensor in state.tensors()
                        )
                    )
                    (
                        total,
                        reconstruction,
                        long_loss,
                        query,
                        diagnostics,
                    ) = self._inner_objective(
                        local_state,
                        embeddings.detach(),
                        valid_mask,
                        modality_ids,
                        role_ids,
                        segment_ids,
                        None
                        if lagged_embeddings is None
                        else lagged_embeddings.detach(),
                        lagged_mask,
                    )
                    history_loss, history_diagnostics = self._history_loss(
                        local_state, history, projected_history
                    )
                    total = total + self.history_replay_weight * history_loss
                    gradients = self._state_gradients(
                        total, local_state, create_graph=False
                    )
                    eta = self._learning_rate(embeddings.detach(), valid_mask)
                    updated = self._updated_state(local_state, gradients, eta).detach()
            with torch.no_grad():
                readout = self._fast_read(query.detach(), updated)
        else:
            raise ValueError("Unsupported update mode: %s" % mode)

        with torch.no_grad():
            (
                post_total,
                post_reconstruction,
                post_long_loss,
                _,
                _,
            ) = self._inner_objective(
                updated.detach(),
                embeddings.detach(),
                valid_mask,
                modality_ids,
                role_ids,
                segment_ids,
                None if lagged_embeddings is None else lagged_embeddings.detach(),
                lagged_mask,
            )
            post_history_loss, _ = self._history_loss(
                updated.detach(), history, projected_history
            )
            post_total = post_total + self.history_replay_weight * post_history_loss

        merged = self._merge_heads(readout)
        if self.fast_weight_fp32:
            merged = merged.to(self.output_norm.weight.dtype)
        transformed = self.output_projection(self.output_norm(merged))
        candidates, residual_diagnostics = self._compose_candidates(
            residual_base_embeddings,
            transformed,
            modality_ids,
            valid_mask,
        )
        candidates = candidates * valid_mask.unsqueeze(-1).to(candidates.dtype)
        if mode == UpdateMode.DETACHED:
            candidates = candidates.detach()
        delta_tensors = tuple(
            next_value - old_value
            for next_value, old_value in zip(updated.tensors(), state.tensors())
        )
        metrics: Dict[str, torch.Tensor] = {
            "inner_loss": total.detach(),
            "reconstruction_loss": reconstruction.detach(),
            "long_span_loss": long_loss.detach(),
            "inner_loss_post_update": post_total.detach(),
            "reconstruction_loss_post_update": post_reconstruction.detach(),
            "long_span_loss_post_update": post_long_loss.detach(),
            "history_replay_loss": history_loss.detach(),
            "history_replay_contribution": self.history_replay_weight
            * history_loss.detach(),
            "history_replay_loss_post_update": post_history_loss.detach(),
            "history_replay_loss_relative_reduction": (
                history_loss.detach() - post_history_loss.detach()
            )
            / history_loss.detach().abs().clamp_min(1.0e-12),
            "history_replay_valid_tokens": (
                history.valid_mask.sum().float()
                if projected_history is not None and history is not None
                else history_loss.new_zeros(())
            ),
            "fast_weight_fp32": history_loss.new_tensor(
                float(state.w1.dtype == torch.float32)
            ),
            "gradient_norm": self._global_norm(
                tuple(gradient.detach() for gradient in gradients)
            ),
            "update_norm": self._global_norm(
                tuple(delta.detach() for delta in delta_tensors)
            ),
            "fast_weight_norm": self._global_norm(
                tuple(tensor.detach() for tensor in updated.tensors())
            ),
            "eta_mean": eta.detach().mean(),
            "eta_min": eta.detach().min(),
            "eta_max": eta.detach().max(),
            "candidate_norm": (
                candidates.detach().float().norm(dim=-1) * valid_mask.to(torch.float32)
            ).sum()
            / valid_mask.sum().clamp_min(1),
        }
        metrics["empty_objective_noop"] = history_loss.new_tensor(float(empty_objective))
        metrics["objective_valid_tokens"] = objective_mask.sum().detach().float()
        metrics["long_span_valid_tokens"] = (
            (
                objective_mask & lagged_mask
                if lagged_mask is not None
                else torch.zeros_like(objective_mask)
            )
            .sum()
            .detach()
            .float()
        )
        metrics["relative_update_norm"] = metrics["update_norm"] / metrics[
            "fast_weight_norm"
        ].clamp_min(1.0e-12)
        active_conversations = self._active_conversations(valid_mask)
        if lagged_mask is None:
            long_active_conversations = active_conversations.new_tensor(1.0)
        else:
            long_active_conversations = self._active_conversations(
                valid_mask & lagged_mask
            )
        for name in ("inner_loss", "reconstruction_loss"):
            metrics[f"{name}_per_conversation"] = metrics[name] / active_conversations
            metrics[f"{name}_post_update_per_conversation"] = (
                metrics[f"{name}_post_update"] / active_conversations
            )
            metrics[f"{name}_relative_reduction"] = (
                metrics[name] - metrics[f"{name}_post_update"]
            ) / metrics[name].abs().clamp_min(1.0e-12)
        metrics["long_span_loss_per_conversation"] = (
            metrics["long_span_loss"] / long_active_conversations
        )
        metrics["long_span_loss_post_update_per_conversation"] = (
            metrics["long_span_loss_post_update"] / long_active_conversations
        )
        metrics["long_span_loss_relative_reduction"] = (
            metrics["long_span_loss"] - metrics["long_span_loss_post_update"]
        ) / metrics["long_span_loss"].abs().clamp_min(1.0e-12)
        metrics.update(
            {name: value.detach() for name, value in residual_diagnostics.items()}
        )
        metrics.update(diagnostics)
        metrics.update(history_diagnostics)
        # Fail at the producing minibatch, never continue into pool/LLM/AdamW
        # with an invalid inner state. These norms are already computed above.
        finite_metrics = ("inner_loss", "gradient_norm", "update_norm",
                          "fast_weight_norm", "candidate_norm", "eta_mean")
        if not bool(torch.stack([torch.isfinite(metrics[name]).all() for name in finite_metrics]).all().item()):
            raise FloatingPointError("Nonfinite TTT objective, gradient, state or candidate")
        return TTTStepOutput(state=updated, candidates=candidates, metrics=metrics)

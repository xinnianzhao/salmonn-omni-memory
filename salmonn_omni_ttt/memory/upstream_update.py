"""Opt-in upstream-scale TTT SGD with token-wise gates and modality balancing.

ABLATION INTERFACE: the legacy writer remains the default. This changes only
the inner update rule, not QKV/fast-state shapes, residuals, long-span structure,
pool selection, or the RAW/HANDOFF/commit clocks.

Reference: bytedance/SALMONN, branch video-salmonn-S:
  qwenvl/model/ttt/ttt_layer.py: get_eta + process_input (eta / head_dim / N)
  qwenvl/model/ttt/ops/ttt_mlp_cg.py: compute_mini_batch (token-weighted SGD)
  qwenvl/model/ttt/ops/cg_utils.py: half-squared-L2 manual derivative
Modality balancing below is our normalized extension, not an upstream feature.
"""

from contextlib import nullcontext

import torch

from .ttt import SharedTTTLayer
from .types import MemoryModality


class UpstreamBalancedTTTLayer(SharedTTTLayer):
    def __init__(self, hidden_size, config):
        super().__init__(hidden_size, config)
        self.audio_update_weight = config.audio_update_weight
        self.text_update_weight = config.text_update_weight

    def _write_mask(self, valid_mask, modality_ids):
        # Boundary/control tokens remain valid prefix candidates, but are not
        # audio/text reconstruction targets when balancing is enabled.
        if not self.modality_balanced_loss:
            return valid_mask
        return valid_mask & ((modality_ids == int(MemoryModality.AUDIO))
                             | (modality_ids == int(MemoryModality.TEXT)))

    def _balanced_weights(self, valid_mask, modality_ids, dtype=torch.float32):
        """q_i=(n_valid/N_physical)*p_modality/n_modality, per conversation.

        Sum(q)=n_valid/N_physical, so padding cannot amplify a short update.
        With one modality (or balancing disabled), q_i=1/N_physical exactly.
        Missing modalities have zero mass; present modality priors sum to one.
        """
        physical = valid_mask.shape[-1]
        mask = self._write_mask(valid_mask, modality_ids)
        if not self.modality_balanced_loss:
            return mask[:, None, :].to(dtype) / physical
        parts = []
        prior_sum = torch.zeros_like(mask.sum(-1, keepdim=True), dtype=dtype)
        for modality, prior in ((MemoryModality.AUDIO, self.audio_update_weight),
                                (MemoryModality.TEXT, self.text_update_weight)):
            selected = mask & (modality_ids == int(modality))
            count = selected.sum(-1, keepdim=True)
            prior_sum = prior_sum + prior * (count > 0).to(dtype)
            parts.append((selected, count, prior))
        valid_fraction = mask.sum(-1, keepdim=True).to(dtype) / physical
        weights = torch.zeros_like(mask, dtype=dtype)
        for selected, count, prior in parts:
            weights = weights + (selected.to(dtype) / count.clamp_min(1).to(dtype)
                                 * prior / prior_sum.clamp_min(1.0e-12)
                                 * valid_fraction)
        return weights[:, None, :]

    def _token_gates(self, embeddings):
        # No temporal mean: each token/head controls its own gradient before
        # the minibatch reduction. Do not detach: outer QA learns these gates.
        context = (torch.autocast(embeddings.device.type, enabled=False)
                   if self.fast_weight_fp32 else nullcontext())
        with context:
            values = embeddings.float() if self.fast_weight_fp32 else embeddings
            logits = torch.einsum("btd,hd->bht", values,
                                  self.eta_weight.to(values.dtype))
            return torch.sigmoid(logits + self.eta_bias[None, :, None].to(values.dtype))

    def _learning_rate(self, embeddings, valid_mask):
        # Gates/q are already inside the objective. Apply eta_base/head_dim
        # once after differentiation; multiplying a second gate here is wrong.
        return torch.full((embeddings.shape[0], self.num_heads),
                          self.eta_base / self.head_dim,
                          device=embeddings.device,
                          dtype=torch.float32 if self.fast_weight_fp32 else embeddings.dtype)

    def _weighted_loss(self, per_token_mse, gates, valid_mask, modality_ids):
        weights = self._balanced_weights(valid_mask, modality_ids)
        # The factor d/2 converts feature-mean MSE to upstream half-L2 SUM.
        # Head weights are independent: there is intentionally no division by H.
        return (0.5 * self.head_dim * per_token_mse * gates.float() * weights).sum()

    def _reported_mse(self, per_token_mse, valid_mask, modality_ids):
        # Keep an ungated, normalized MSE for cross-run diagnostics. This value
        # is NOT differentiated to update fast weights.
        weights = self._balanced_weights(valid_mask, modality_ids)
        numerator = (per_token_mse * weights).sum(dim=(1, 2))
        denominator = weights.sum(dim=(1, 2)) * self.num_heads
        return (numerator / denominator.clamp_min(1.0e-12)).sum()

    def _gate_metrics(self, gates, valid_mask, modality_ids):
        mask = self._write_mask(valid_mask, modality_ids)[:, None, :].expand_as(gates)
        count = mask.sum().clamp_min(1)
        effective = self.eta_base / self.head_dim * gates.float() * self._balanced_weights(
            valid_mask, modality_ids)
        eta_min = effective.masked_fill(~mask, float("inf")).amin()
        eta_min = torch.where(mask.any(), eta_min, effective.new_zeros(()))
        return {"inner_update_upstream": gates.new_ones(()),
                "token_gate_mean": (gates.float() * mask).sum() / count,
                "eta_mean": (effective * mask).sum() / count,
                "eta_min": eta_min,
                "eta_max": effective.masked_fill(~mask, 0).amax()}

    def _inner_objective(self, state, embeddings, valid_mask, modality_ids,
                         role_ids, segment_ids, lagged_embeddings, lagged_mask):
        query, key, target, diagnostics = self._project_current(
            embeddings, valid_mask, modality_ids, role_ids, segment_ids)
        gates = self._token_gates(embeddings)
        per_token = (self._fast_read(key, state).float() - target.float()).square().mean(-1)
        reconstruction = self._weighted_loss(per_token, gates, valid_mask, modality_ids)
        diagnostics.update(self._per_modality_metrics(
            "reconstruction", per_token, valid_mask, modality_ids))
        diagnostics.update(self._gate_metrics(gates, valid_mask, modality_ids))
        diagnostics["reconstruction_mse"] = self._reported_mse(
            per_token, valid_mask, modality_ids).detach()
        long_loss = reconstruction.new_zeros(())
        diagnostics["long_span_mse"] = long_loss.detach()
        if lagged_embeddings is not None and lagged_mask is not None:
            # Deliberately preserve our existing independent long-key objective.
            # This experiment changes update semantics, not long-span structure.
            long_key, long_target = self._project_long(embeddings, lagged_embeddings)
            long_valid = valid_mask & lagged_mask
            long_per_token = (self._fast_read(long_key, state).float()
                              - long_target.float()).square().mean(-1)
            long_loss = self._weighted_loss(long_per_token, gates, long_valid, modality_ids)
            diagnostics.update(self._per_modality_metrics(
                "long_span", long_per_token, long_valid, modality_ids))
            diagnostics["long_span_mse"] = self._reported_mse(
                long_per_token, long_valid, modality_ids).detach()
        return (reconstruction + self.long_span_weight * long_loss,
                reconstruction, long_loss, query, diagnostics)

    def _explicit_weighted_term(self, state, inputs, target, valid_mask, modality_ids, gates):
        context = (torch.autocast(inputs.device.type, enabled=False)
                   if self.fast_weight_fp32 else nullcontext())
        with context:
            weights = self._balanced_weights(valid_mask, modality_ids) * gates.float()
            return self._explicit_mlp_terms(
                state, inputs, target, valid_mask, modality_ids, update_weights=weights)

    def _explicit_inner_gradients(self, state, embeddings, valid_mask, modality_ids,
                                  role_ids, segment_ids, lagged_embeddings, lagged_mask):
        with torch.no_grad():
            query, key, target, diagnostics = self._project_current(
                embeddings, valid_mask, modality_ids, role_ids, segment_ids)
            gates = self._token_gates(embeddings)
            reconstruction, gradients, per_token = self._explicit_weighted_term(
                state, key, target, valid_mask, modality_ids, gates)
            diagnostics.update(self._per_modality_metrics(
                "reconstruction", per_token, valid_mask, modality_ids))
            diagnostics.update(self._gate_metrics(gates, valid_mask, modality_ids))
            diagnostics["reconstruction_mse"] = self._reported_mse(
                per_token, valid_mask, modality_ids)
            long_loss = reconstruction.new_zeros(())
            diagnostics["long_span_mse"] = long_loss
            if lagged_embeddings is not None and lagged_mask is not None:
                long_key, long_target = self._project_long(embeddings, lagged_embeddings)
                long_valid = valid_mask & lagged_mask
                long_loss, long_gradients, long_per_token = self._explicit_weighted_term(
                    state, long_key, long_target, long_valid, modality_ids, gates)
                gradients = tuple(g + self.long_span_weight * lg
                                  for g, lg in zip(gradients, long_gradients))
                diagnostics.update(self._per_modality_metrics(
                    "long_span", long_per_token, long_valid, modality_ids))
                diagnostics["long_span_mse"] = self._reported_mse(
                    long_per_token, long_valid, modality_ids)
            return (reconstruction + self.long_span_weight * long_loss,
                    reconstruction, long_loss, query, gradients, diagnostics)

    def _history_loss(self, state, history, projected):
        # Preserve the replay-loss interface for future combinations, although
        # this matched Fixed experiment leaves replay disabled.
        if history is None or projected is None:
            return state.w1.new_zeros((), dtype=torch.float32), {}
        key, target = projected
        per_token = (self._fast_read(key, state).float() - target).square().mean(-1)
        loss = self._weighted_loss(per_token, self._token_gates(history.embeddings),
                                   history.valid_mask, history.modality_ids)
        return loss, self._per_modality_metrics(
            "history_replay", per_token, history.valid_mask, history.modality_ids)

    def _explicit_objective_term(self, state, inputs, target, valid_mask,
                                 modality_ids, gate_embeddings=None):
        if gate_embeddings is None:
            raise ValueError("Token-wise updates require the original gate embeddings")
        loss, gradients, _ = self._explicit_weighted_term(
            state, inputs, target, valid_mask, modality_ids, self._token_gates(gate_embeddings))
        return loss, gradients

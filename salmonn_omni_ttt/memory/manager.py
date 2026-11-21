"""TTT minibatch updates and independently-clocked explicit-memory commits.

The two clocks intentionally mirror video-SALMONN-S' separation between its
TTT minibatch scan and outer recursive memory step. A minibatch updates only
the session fast weights. Candidate visibility is controlled by the runtime's
fixed-WRITE versus HANDOFF-full commit policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
from torch import nn

from ..config import MemoryConfig
from .pool import update_memory_pool_with_metadata
from .replay import initial_replay_state, insert_history, sample_history
from .structure import StructuredMemoryInput
from .ttt import SharedTTTLayer
from .upstream_update import UpstreamBalancedTTTLayer
from .types import MemoryBatch, MemoryManagerState, UpdateMode


@dataclass
class MemoryManagerOutput:
    embeddings: torch.Tensor
    mask: torch.Tensor
    modality_ids: torch.Tensor
    role_ids: torch.Tensor
    turn_ids: torch.Tensor
    segment_ids: torch.Tensor
    order_ids: torch.Tensor
    state: MemoryManagerState
    metrics: Dict[str, torch.Tensor]


@dataclass
class TTTMinibatchOutput:
    """One fast-weight update whose candidates are not committed yet."""

    candidates: MemoryBatch
    state: MemoryManagerState
    metrics: Dict[str, torch.Tensor]


class SharedTTTMemoryManager(nn.Module):
    def __init__(self, hidden_size: int, config: MemoryConfig) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.config = config
        self.structure = StructuredMemoryInput(hidden_size, config.turn_buckets)
        if not config.use_structural_metadata:
            self.structure.requires_grad_(False)
        # ABLATION INTERFACE: leave the legacy writer, parameter names and
        # checkpoint shapes unchanged for existing/pending training jobs.
        layer = (UpstreamBalancedTTTLayer
                 if config.inner_update_rule == "upstream_balanced"
                 else SharedTTTLayer)
        self.ttt = layer(hidden_size, config)

    @property
    def writer_managers(self):
        """Leaf writers for eta ablations/parameter policies; shared stays 1:1."""

        return (self,)

    @property
    def minibatch_tokens(self) -> int:
        return self.config.ttt_minibatch_tokens

    @property
    def minibatches_per_commit(self) -> int:
        return self.config.compression_step_tokens // self.minibatch_tokens

    @property
    def long_span_minibatches(self) -> int:
        if self.config.long_span_tokens == 0:
            return 0
        return self.config.long_span_tokens // self.minibatch_tokens

    def initial_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        mode: UpdateMode,
    ) -> MemoryManagerState:
        fast_weights = self.ttt.initial_state(
            batch_size,
            detached=mode == UpdateMode.DETACHED,
        )
        fast_weights = type(fast_weights)(
            *(
                tensor.to(
                    device=device,
                    dtype=torch.float32 if self.config.fast_weight_fp32 else dtype,
                )
                for tensor in fast_weights.tensors()
            )
        )
        return MemoryManagerState(
            fast_weights=fast_weights,
            memory_embeddings=torch.zeros(
                batch_size, 0, self.hidden_size, device=device, dtype=dtype
            ),
            memory_mask=torch.zeros(batch_size, 0, device=device, dtype=torch.bool),
            memory_modality_ids=torch.zeros(
                batch_size, 0, device=device, dtype=torch.long
            ),
            memory_role_ids=torch.zeros(batch_size, 0, device=device, dtype=torch.long),
            memory_turn_ids=torch.zeros(batch_size, 0, device=device, dtype=torch.long),
            memory_segment_ids=torch.full(
                (batch_size, 0), -1, device=device, dtype=torch.long
            ),
            memory_order_ids=torch.full(
                (batch_size, 0), -1, device=device, dtype=torch.long
            ),
            lag_ring=tuple(),
            history_replay=(
                initial_replay_state(
                    batch_size,
                    self.hidden_size,
                    device,
                    dtype,
                    self.config.history_replay_seed,
                )
                if self.config.history_replay_weight > 0
                else None
            ),
        )

    @staticmethod
    def _assert_unique_segments(batch: MemoryBatch) -> None:
        if batch.segment_ids is None:
            return
        for batch_index in range(batch.segment_ids.shape[0]):
            ids = batch.segment_ids[batch_index][batch.valid_mask[batch_index]]
            ids = ids[ids >= 0]
            transitions = torch.unique_consecutive(ids)
            if transitions.numel() != torch.unique(transitions).numel():
                raise ValueError("A memory segment reappears after a later segment")

    @staticmethod
    def _assert_prefix_contiguous(batch: MemoryBatch) -> None:
        """Streaming batches may be padded only after their valid prefix."""

        for row in batch.valid_mask:
            length = int(row.sum().item())
            if length and not bool(row[:length].all().item()):
                raise ValueError("Memory valid tokens must form a contiguous prefix")
            if bool(row[length:].any().item()):
                raise ValueError("Memory padding may only follow valid tokens")

    def _pad_minibatch(self, block: MemoryBatch) -> MemoryBatch:
        current = block.embeddings.shape[1]
        target = self.minibatch_tokens
        if current == target:
            return block
        pad = target - current
        if pad < 0:
            raise ValueError("A block exceeds memory.ttt_minibatch_tokens")
        embeddings = torch.nn.functional.pad(block.embeddings, (0, 0, 0, pad))
        valid_mask = torch.nn.functional.pad(block.valid_mask, (0, pad), value=False)
        modality_ids = torch.nn.functional.pad(block.modality_ids, (0, pad), value=0)
        role_ids = torch.nn.functional.pad(block.role_ids, (0, pad), value=0)
        turn_ids = torch.nn.functional.pad(block.turn_ids, (0, pad), value=0)
        segment_ids = None
        if block.segment_ids is not None:
            segment_ids = torch.nn.functional.pad(block.segment_ids, (0, pad), value=-1)
        order_ids = None
        if block.order_ids is not None:
            order_ids = torch.nn.functional.pad(block.order_ids, (0, pad), value=-1)
        return MemoryBatch(
            embeddings=embeddings,
            valid_mask=valid_mask,
            modality_ids=modality_ids,
            role_ids=role_ids,
            turn_ids=turn_ids,
            segment_ids=segment_ids,
            order_ids=order_ids,
        )

    @staticmethod
    def concatenate_batches(blocks: Sequence[MemoryBatch]) -> MemoryBatch:
        if not blocks:
            raise ValueError("At least one candidate minibatch is required")
        return MemoryBatch(
            embeddings=torch.cat([block.embeddings for block in blocks], dim=1),
            valid_mask=torch.cat([block.valid_mask for block in blocks], dim=1),
            modality_ids=torch.cat([block.modality_ids for block in blocks], dim=1),
            role_ids=torch.cat([block.role_ids for block in blocks], dim=1),
            turn_ids=torch.cat([block.turn_ids for block in blocks], dim=1),
            segment_ids=torch.cat(
                [
                    block.segment_ids
                    if block.segment_ids is not None
                    else torch.full_like(block.turn_ids, -1)
                    for block in blocks
                ],
                dim=1,
            ),
            order_ids=torch.cat(
                [
                    block.order_ids
                    if block.order_ids is not None
                    else torch.full_like(block.turn_ids, -1)
                    for block in blocks
                ],
                dim=1,
            ),
        )

    def update_minibatch(
        self,
        block: MemoryBatch,
        state: Optional[MemoryManagerState] = None,
        mode: UpdateMode = UpdateMode.DIFFERENTIABLE,
    ) -> TTTMinibatchOutput:
        """Update fast weights once without changing the explicit memory pool."""

        block.validate(self.hidden_size)
        self._assert_unique_segments(block)
        if block.embeddings.shape[1] > self.minibatch_tokens:
            raise ValueError("TTT update received more than one minibatch")
        block = self._pad_minibatch(block)
        batch_size = block.embeddings.shape[0]
        if state is None:
            state = self.initial_state(
                batch_size,
                block.embeddings.device,
                block.embeddings.dtype,
                mode,
            )
        if state.memory_embeddings.shape[0] != batch_size:
            raise ValueError("Memory state batch size does not match the minibatch")

        if self.config.use_structural_metadata:
            structured = self.structure(
                block.embeddings,
                block.modality_ids,
                block.role_ids,
                block.turn_ids,
                block.valid_mask,
            )
        else:
            structured = block.embeddings * block.valid_mask.unsqueeze(-1).to(
                block.embeddings.dtype
            )

        lagged_embeddings = None
        lagged_mask = None
        if (
            self.long_span_minibatches > 0
            and len(state.lag_ring) >= self.long_span_minibatches
        ):
            lagged_embeddings, lagged_mask = state.lag_ring[-self.long_span_minibatches]

        # Replay only already-written history. It adds a loss, not new timeline
        # positions, candidates, inner steps, or compression commits.
        replay_state = state.history_replay
        replay_batch = None
        if replay_state is not None:
            replay_batch, replay_state = sample_history(
                replay_state, self.config, block.valid_mask.any(dim=1)
            )
        step_output = self.ttt.step(
            embeddings=structured,
            valid_mask=block.valid_mask,
            modality_ids=block.modality_ids,
            role_ids=block.role_ids,
            segment_ids=block.segment_ids,
            state=state.fast_weights,
            mode=mode,
            lagged_embeddings=lagged_embeddings,
            lagged_mask=lagged_mask,
            history=replay_batch,
            residual_base_embeddings=(
                block.embeddings
                if self.config.candidate_residual_base == "raw"
                else structured
            ),
        )
        segment_ids = (
            block.segment_ids
            if block.segment_ids is not None
            else torch.full_like(block.turn_ids, -1)
        )
        order_ids = (
            block.order_ids
            if block.order_ids is not None
            else torch.full_like(block.turn_ids, -1)
        )
        candidates = MemoryBatch(
            embeddings=step_output.candidates,
            valid_mask=block.valid_mask,
            modality_ids=block.modality_ids,
            role_ids=block.role_ids,
            turn_ids=block.turn_ids,
            segment_ids=segment_ids,
            order_ids=order_ids,
        )
        lag_ring = state.lag_ring + ((structured, block.valid_mask),)
        if self.long_span_minibatches > 0:
            lag_ring = lag_ring[-self.long_span_minibatches :]
        else:
            lag_ring = tuple()
        if replay_state is not None:
            replay_state = insert_history(
                replay_state,
                structured,
                block.valid_mask,
                block.modality_ids,
                self.config,
            )
        updated_state = MemoryManagerState(
            fast_weights=step_output.state,
            memory_embeddings=state.memory_embeddings,
            memory_mask=state.memory_mask,
            memory_modality_ids=state.memory_modality_ids,
            memory_role_ids=state.memory_role_ids,
            memory_turn_ids=state.memory_turn_ids,
            memory_segment_ids=state.memory_segment_ids,
            memory_order_ids=state.memory_order_ids,
            lag_ring=lag_ring,
            history_replay=replay_state,
        )
        return TTTMinibatchOutput(
            candidates=candidates,
            state=updated_state,
            metrics=step_output.metrics,
        )

    def commit_candidates(
        self,
        candidates: MemoryBatch,
        state: MemoryManagerState,
        *,
        allow_padded_group: bool = False,
        allow_variable_group: bool = False,
    ) -> MemoryManagerState:
        """Make one candidate group visible as the new memory prefix.

        Normal fixed-WRITE commits contain exactly ``compression_step_tokens``.
        fixed_write retains that physical size even at a partial HANDOFF
        boundary. handoff_full may instead contain any positive number of
        complete minibatch slots, with masked padding at its final minibatch.
        """

        candidates.validate(self.hidden_size)
        physical_tokens = candidates.embeddings.shape[1]
        if physical_tokens <= 0 or (
            physical_tokens % self.minibatch_tokens != 0
        ):
            raise ValueError("A memory commit must contain complete minibatch slots")
        if (
            not allow_variable_group
            and physical_tokens != self.config.compression_step_tokens
        ):
            raise ValueError(
                "A memory commit must contain one fixed compression group"
            )
        valid_counts = candidates.valid_mask.sum(dim=1)
        active = valid_counts > 0
        invalid = valid_counts > physical_tokens
        if not allow_padded_group:
            invalid = invalid | (active & (valid_counts != physical_tokens))
        if torch.any(invalid):
            raise ValueError(
                "A memory commit has an invalid number of candidate tokens"
            )
        segment_ids = (
            candidates.segment_ids
            if candidates.segment_ids is not None
            else torch.full_like(candidates.turn_ids, -1)
        )
        order_ids = (
            candidates.order_ids
            if candidates.order_ids is not None
            else torch.full_like(candidates.turn_ids, -1)
        )
        memory_embeddings, memory_mask, metadata = update_memory_pool_with_metadata(
            state.memory_embeddings,
            state.memory_mask,
            {
                "modality_ids": state.memory_modality_ids,
                "role_ids": state.memory_role_ids,
                "turn_ids": state.memory_turn_ids,
                "segment_ids": state.memory_segment_ids,
                "order_ids": state.memory_order_ids,
            },
            candidates.embeddings,
            candidates.valid_mask,
            {
                "modality_ids": candidates.modality_ids,
                "role_ids": candidates.role_ids,
                "turn_ids": candidates.turn_ids,
                "segment_ids": segment_ids,
                "order_ids": order_ids,
            },
            self.config.memory_tokens,
            protected_modality_budgets=(
                {2: self.config.protected_boundary_tokens}
                if self.config.protected_boundary_tokens > 0
                else None
            ),
        )
        return MemoryManagerState(
            fast_weights=state.fast_weights,
            memory_embeddings=memory_embeddings,
            memory_mask=memory_mask,
            memory_modality_ids=metadata["modality_ids"],
            memory_role_ids=metadata["role_ids"],
            memory_turn_ids=metadata["turn_ids"],
            memory_segment_ids=metadata["segment_ids"],
            memory_order_ids=metadata["order_ids"],
            lag_ring=state.lag_ring,
            history_replay=state.history_replay,
        )

    def update(
        self,
        batch: MemoryBatch,
        state: Optional[MemoryManagerState] = None,
        mode: UpdateMode = UpdateMode.DIFFERENTIABLE,
    ) -> MemoryManagerOutput:
        """Causally scan complete commit groups and return the final prefix.

        Partial groups belong to the runtime handoff bridge and therefore must
        not be passed here. This keeps training's single final prefix exactly
        aligned with evaluation's repeated online commits.
        """

        batch.validate(self.hidden_size)
        self._assert_unique_segments(batch)
        self._assert_prefix_contiguous(batch)
        batch_size = batch.embeddings.shape[0]
        valid_lengths = batch.valid_mask.sum(dim=1)
        if torch.any(valid_lengths % self.config.compression_step_tokens != 0):
            raise ValueError(
                "Memory scan accepts only complete compression groups; partial "
                "history must remain in the handoff bridge"
            )
        max_length = int(valid_lengths.max().item()) if valid_lengths.numel() else 0
        batch = batch.slice_tokens(0, max_length)
        if state is None:
            state = self.initial_state(
                batch_size,
                batch.embeddings.device,
                batch.embeddings.dtype,
                mode,
            )
        initial_memory_tokens = state.memory_mask.sum(dim=1).float()
        initial_modality_tokens = {
            modality: (state.memory_mask & (state.memory_modality_ids == modality))
            .sum(dim=1)
            .float()
            for modality in range(4)
        }
        if max_length == 0:
            return self._build_output(
                batch,
                state,
                {},
                initial_memory_tokens,
                initial_modality_tokens,
                compression_commits=0,
            )

        candidate_group = []
        metrics_by_name: Dict[str, list[torch.Tensor]] = {}
        compression_commits = 0
        for start in range(0, max_length, self.minibatch_tokens):
            result = self.update_minibatch(
                batch.slice_tokens(start, start + self.minibatch_tokens),
                state=state,
                mode=mode,
            )
            state = result.state
            candidate_group.append(result.candidates)
            for name, value in result.metrics.items():
                metrics_by_name.setdefault(name, []).append(value)
            if len(candidate_group) == self.minibatches_per_commit:
                state = self.commit_candidates(
                    self.concatenate_batches(candidate_group),
                    state,
                )
                candidate_group = []
                compression_commits += 1
        if candidate_group:
            raise RuntimeError("A complete scan ended with uncommitted candidates")

        averaged_metrics = {
            name: torch.stack(values).mean()
            for name, values in metrics_by_name.items()
        }
        return self._build_output(
            batch,
            state,
            averaged_metrics,
            initial_memory_tokens,
            initial_modality_tokens,
            compression_commits=compression_commits,
        )

    def _build_output(
        self,
        batch: MemoryBatch,
        state: MemoryManagerState,
        metrics: Dict[str, torch.Tensor],
        initial_memory_tokens: torch.Tensor,
        initial_modality_tokens: Dict[int, torch.Tensor],
        *,
        compression_commits: int,
    ) -> MemoryManagerOutput:
        metrics = dict(metrics)
        write_tokens = batch.valid_mask.sum(dim=1).float()
        memory_tokens = state.memory_mask.sum(dim=1).float()
        compression_input_tokens = initial_memory_tokens + write_tokens
        discarded_tokens = compression_input_tokens - memory_tokens
        metrics.update(
            {
                "memory_tokens": memory_tokens.mean(),
                "write_tokens": write_tokens.mean(),
                "compression_input_tokens": compression_input_tokens.mean(),
                "discarded_tokens": discarded_tokens.mean(),
                "compression_applied": (
                    compression_input_tokens > self.config.memory_tokens
                ).float().mean(),
                "no_compression_required": write_tokens.new_tensor(
                    float(self.config.require_no_compression)
                ),
                "memory_fill_ratio": memory_tokens.mean()
                / float(self.config.memory_tokens),
                "ttt_minibatches_processed": write_tokens.new_tensor(
                    int(write_tokens.max().item()) // self.minibatch_tokens
                    if write_tokens.numel()
                    else 0
                ),
                "compression_commits": write_tokens.new_tensor(compression_commits),
                "candidate_residual_base_raw": write_tokens.new_tensor(
                    float(self.config.candidate_residual_base == "raw")
                ),
                "structural_metadata_enabled": write_tokens.new_tensor(
                    float(self.config.use_structural_metadata)
                ),
                "protected_boundary_budget": write_tokens.new_tensor(
                    float(self.config.protected_boundary_tokens)
                ),
            }
        )
        if self.config.require_no_compression and torch.any(discarded_tokens != 0):
            raise RuntimeError("No-compression mode discarded memory tokens")
        for name, modality in (
            ("audio", 0),
            ("text", 1),
            ("boundary", 2),
            ("state", 3),
        ):
            modality_write = (
                batch.valid_mask & (batch.modality_ids == modality)
            ).sum(dim=1).float()
            modality_memory = (
                state.memory_mask & (state.memory_modality_ids == modality)
            ).sum(dim=1).float()
            metrics[f"write_{name}_tokens"] = modality_write.mean()
            metrics[f"memory_{name}_tokens"] = modality_memory.mean()
            metrics[f"discarded_{name}_tokens"] = (
                initial_modality_tokens[modality]
                + modality_write
                - modality_memory
            ).mean()
        return MemoryManagerOutput(
            embeddings=state.memory_embeddings,
            mask=state.memory_mask,
            modality_ids=state.memory_modality_ids,
            role_ids=state.memory_role_ids,
            turn_ids=state.memory_turn_ids,
            segment_ids=state.memory_segment_ids,
            order_ids=state.memory_order_ids,
            state=state,
            metrics=metrics,
        )

    def forward(
        self,
        batch: MemoryBatch,
        mode: UpdateMode = UpdateMode.DIFFERENTIABLE,
    ) -> MemoryManagerOutput:
        """Scan each batch row from an independent learned initial state."""

        return self.update(batch=batch, state=None, mode=mode)

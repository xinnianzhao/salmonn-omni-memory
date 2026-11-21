"""Causal SALMONN timeline allocation and conversation-scoped TTT state.

The session is shared by offline replay and online evaluation. ``raw`` retains
the newest 1024 positions and ``handoff`` retains the preceding 3072 positions
by default. Only write-eligible positions are copied from HANDOFF into the TTT
write buffer. Commit timing is an explicit ablation: either 512 WRITE tokens,
with a partial flush when HANDOFF fills, or one variable-size commit containing
all WRITE tokens whenever HANDOFF fills.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Iterable, List, Optional

import torch

from ..data.serialization import (
    TimelineEmbeddingBatch,
    TimelineTokenKind,
    build_write_stream,
    is_ttt_write_kind,
)
from ..memory.manager import SharedTTTMemoryManager
from ..memory.types import MemoryBatch, MemoryManagerState, UpdateMode


@dataclass(frozen=True)
class HistorySnapshot:
    """The exact LLM-visible state at one causal timeline position."""

    memory_embeddings: torch.Tensor
    memory_mask: torch.Tensor
    handoff: TimelineEmbeddingBatch
    raw: TimelineEmbeddingBatch
    memory_version: int
    ttt_updates: int
    compression_commits: int
    peak_handoff_positions: int
    handoff_boundary_commits: int
    padded_ttt_minibatches: int
    padded_ttt_slots: int
    visibility_compactions: int
    # Detached weighted sums from every real TTT minibatch. Keeping sums and
    # denominators separate lets offline replay aggregate conversations without
    # allowing padded slots or inactive long-span steps to dilute the losses.
    ttt_loss_metrics: Dict[str, torch.Tensor]


MemoryRefreshCallback = Callable[[HistorySnapshot], None]


@dataclass(frozen=True)
class TimelineAllocationStats:
    """Tensor-free allocator accounting used by extraction and DDP grouping."""

    moved_write_tokens: int
    compression_commits: int
    handoff_positions: int
    raw_positions: int
    peak_handoff_positions: int
    ttt_updates: int
    committed_write_tokens: int
    handoff_boundary_commits: int
    padded_ttt_minibatches: int
    padded_ttt_slots: int
    visibility_compactions: int


def simulate_timeline_allocation(
    token_kinds: Iterable[int],
    *,
    raw_history_tokens: int,
    handoff_history_tokens: int,
    minibatch_tokens: int,
    compression_step_tokens: int,
    commit_policy: str,
    write_kind_ids: Iterable[int],
) -> TimelineAllocationStats:
    """Replay only allocator ownership/counts, without model embeddings.

    This mirrors :class:`DuplexMemorySession` so extracted manifest counts and
    distributed graph bucketing remain exact for either commit policy.
    """

    raw_capacity = int(raw_history_tokens)
    handoff_capacity = int(handoff_history_tokens)
    minibatch = int(minibatch_tokens)
    step = int(compression_step_tokens)
    if raw_capacity <= 0 or handoff_capacity <= 0:
        raise ValueError("RAW and HANDOFF budgets must be positive")
    if minibatch <= 0 or step % minibatch != 0:
        raise ValueError("compression_step_tokens must divide into minibatches")
    if commit_policy not in {"fixed_write", "handoff_full"}:
        raise ValueError("Unknown commit_policy")
    minibatches_per_commit = step // minibatch
    write_kinds = frozenset(int(value) for value in write_kind_ids)
    if not write_kinds:
        raise ValueError("write_kind_ids cannot be empty")
    raw: Deque[int] = deque()
    handoff: Deque[int] = deque()
    moved_write_tokens = 0
    pending_writes = 0
    candidate_blocks = 0
    candidate_write_tokens = 0
    ttt_updates = 0
    committed_write_tokens = 0
    commits = 0
    peak_handoff_positions = 0
    handoff_boundary_commits = 0
    padded_ttt_minibatches = 0
    padded_ttt_slots = 0
    visibility_compactions = 0

    def commit(*, handoff_boundary: bool) -> None:
        nonlocal candidate_blocks, candidate_write_tokens, commits
        nonlocal committed_write_tokens, handoff_boundary_commits
        if candidate_blocks <= 0 or candidate_write_tokens <= 0:
            raise RuntimeError("Cannot commit an empty simulated candidate group")
        if not handoff_boundary and candidate_blocks != minibatches_per_commit:
            raise RuntimeError("A fixed-WRITE commit must contain one fixed group")
        # Both policies retire the complete chronological HANDOFF represented
        # by this commit, including its non-write timing/state positions.
        handoff.clear()
        committed_write_tokens += candidate_write_tokens
        candidate_blocks = 0
        candidate_write_tokens = 0
        commits += 1
        if handoff_boundary:
            handoff_boundary_commits += 1

    def update(*, valid_tokens: int, auto_commit: bool = True) -> None:
        nonlocal pending_writes, candidate_blocks, candidate_write_tokens
        nonlocal ttt_updates, padded_ttt_minibatches, padded_ttt_slots
        if valid_tokens < 0 or valid_tokens > minibatch:
            raise RuntimeError("A simulated TTT minibatch has an invalid size")
        if valid_tokens != pending_writes:
            raise RuntimeError("Simulated pending-write accounting diverged")
        candidate_write_tokens += valid_tokens
        pending_writes = 0
        candidate_blocks += 1
        ttt_updates += 1
        padding = minibatch - valid_tokens
        if padding:
            padded_ttt_minibatches += 1
            padded_ttt_slots += padding
        if auto_commit and candidate_blocks == minibatches_per_commit:
            commit(handoff_boundary=False)

    def update_full_policy_buffer() -> None:
        """Scan every HANDOFF write in 256-token minibatches at its boundary."""

        nonlocal pending_writes
        remaining = pending_writes
        pending_writes = 0
        while remaining:
            valid_tokens = min(remaining, minibatch)
            # ``update`` models exactly one buffered minibatch at a time.
            pending_writes = valid_tokens
            update(valid_tokens=valid_tokens, auto_commit=False)
            remaining -= valid_tokens

    def flush_handoff() -> None:
        nonlocal pending_writes, visibility_compactions
        # Match _flush_handoff_boundary: a span containing only echo/state
        # positions has no candidate prototype and must not create PAD updates.
        # Padding it here also leaves phantom candidate_blocks for the next
        # real writes, corrupting both update counts and DDP graph buckets.
        if not candidate_blocks and not pending_writes:
            visibility_compactions += 1
            handoff.clear()
            return
        if commit_policy == "handoff_full":
            update_full_policy_buffer()
        else:
            if pending_writes:
                # The residual WRITE tokens update fast weights once after
                # padding to the 256-token minibatch cadence.
                update(valid_tokens=pending_writes, auto_commit=False)
            # fixed_write retains a fixed 512-slot commit tensor. Any remaining
            # candidate minibatch is all-padding and is a fast-weight no-op.
            while candidate_blocks < minibatches_per_commit:
                update(valid_tokens=0, auto_commit=False)
        if candidate_write_tokens:
            commit(handoff_boundary=True)
            return
        visibility_compactions += 1
        handoff.clear()

    def move_oldest_raw() -> None:
        nonlocal moved_write_tokens, pending_writes
        nonlocal peak_handoff_positions
        if not raw:
            raise RuntimeError("Cannot move from an empty RAW buffer")
        kind = raw.popleft()
        handoff.append(kind)
        peak_handoff_positions = max(peak_handoff_positions, len(handoff))
        if kind in write_kinds:
            moved_write_tokens += 1
            pending_writes += 1
            if commit_policy == "fixed_write" and pending_writes == minibatch:
                update(valid_tokens=minibatch)
        if len(handoff) == handoff_capacity:
            flush_handoff()

    for value in token_kinds:
        raw.append(int(value))
        if len(raw) > raw_capacity:
            move_oldest_raw()
        if len(raw) > raw_capacity or len(handoff) > handoff_capacity:
            raise RuntimeError("Timeline allocation exceeded a fixed budget")

    return TimelineAllocationStats(
        moved_write_tokens=moved_write_tokens,
        compression_commits=commits,
        handoff_positions=len(handoff),
        raw_positions=len(raw),
        peak_handoff_positions=peak_handoff_positions,
        ttt_updates=ttt_updates,
        committed_write_tokens=committed_write_tokens,
        handoff_boundary_commits=handoff_boundary_commits,
        padded_ttt_minibatches=padded_ttt_minibatches,
        padded_ttt_slots=padded_ttt_slots,
        visibility_compactions=visibility_compactions,
    )


class DuplexMemorySession:
    """One causal memory state, reset at a conversation boundary.

    The handoff bridge is an ownership invariant, not an extra prefix budget.
    It is the oldest contiguous prefix of the same uncompressed tail as RAW.
    Every position stays directly visible until the WRITE tokens inside its
    chronological span have completed a compression commit.
    """

    def __init__(
        self,
        manager: SharedTTTMemoryManager,
        raw_history_tokens: int,
        handoff_history_tokens: int,
        *,
        mode: UpdateMode = UpdateMode.DETACHED,
        retain_state_tokens: bool = False,
        on_memory_refresh: Optional[MemoryRefreshCallback] = None,
    ) -> None:
        if raw_history_tokens <= 0 or handoff_history_tokens <= 0:
            raise ValueError("RAW and HANDOFF budgets must be positive")
        self.manager = manager
        self.raw_history_tokens = int(raw_history_tokens)
        self.handoff_history_tokens = int(handoff_history_tokens)
        self.uncompressed_history_tokens = (
            self.raw_history_tokens + self.handoff_history_tokens
        )
        self.commit_policy = self.manager.config.commit_policy
        self.mode = mode
        self.retain_state_tokens = retain_state_tokens
        self.on_memory_refresh = on_memory_refresh
        self.reset()

    def reset(self) -> None:
        self.state: Optional[MemoryManagerState] = None
        self.memory_version = 0
        self.ttt_updates = 0
        self.compression_commits = 0
        self.peak_handoff_positions = 0
        self.handoff_boundary_commits = 0
        self.padded_ttt_minibatches = 0
        self.padded_ttt_slots = 0
        self.visibility_compactions = 0
        self.committed_write_tokens = 0
        self.consumed_through_order = -1
        self._prototype: Optional[TimelineEmbeddingBatch] = None
        self._raw: Deque[TimelineEmbeddingBatch] = deque()
        self._handoff: Deque[TimelineEmbeddingBatch] = deque()
        self._pending_write: List[MemoryBatch] = []
        self._candidate_blocks: List[MemoryBatch] = []
        self._ttt_loss_sums: Dict[str, torch.Tensor] = {}
        self._ttt_loss_valid_tokens: Optional[torch.Tensor] = None
        self._ttt_long_span_valid_tokens: Optional[torch.Tensor] = None
        self._ttt_loss_updates: Optional[torch.Tensor] = None
        self._ttt_long_span_loss_updates: Optional[torch.Tensor] = None
        self._ttt_history_replay_valid_tokens: Optional[torch.Tensor] = None
        self._ttt_history_replay_loss_updates: Optional[torch.Tensor] = None
        self._write_modality_counts: Dict[str, torch.Tensor] = {}

    def _record_ttt_loss_metrics(
        self,
        metrics: Dict[str, torch.Tensor],
    ) -> None:
        """Accumulate detached inner objectives from one non-padding update."""

        weight = metrics.get("objective_valid_tokens")
        if weight is None:
            return
        weight = weight.detach().float()
        if self._ttt_loss_valid_tokens is None:
            self._ttt_loss_valid_tokens = torch.zeros_like(weight)
            self._ttt_loss_updates = torch.zeros_like(weight)
        self._ttt_loss_valid_tokens = self._ttt_loss_valid_tokens + weight
        assert self._ttt_loss_updates is not None
        self._ttt_loss_updates = self._ttt_loss_updates + weight.gt(0).float()
        for name in (
            "inner_loss",
            "reconstruction_loss",
            "inner_loss_post_update",
            "reconstruction_loss_post_update",
            "history_replay_contribution",
        ):
            value = metrics.get(name)
            if value is None:
                raise KeyError(f"TTT update omitted required metric {name!r}")
            weighted = value.detach().float() * weight
            self._ttt_loss_sums[name] = (
                self._ttt_loss_sums.get(name, torch.zeros_like(weight)) + weighted
            )

        long_weight = metrics.get("long_span_valid_tokens")
        if long_weight is None:
            raise KeyError("TTT update omitted long_span_valid_tokens")
        long_weight = long_weight.detach().float()
        if self._ttt_long_span_valid_tokens is None:
            self._ttt_long_span_valid_tokens = torch.zeros_like(long_weight)
            self._ttt_long_span_loss_updates = torch.zeros_like(long_weight)
        self._ttt_long_span_valid_tokens = (
            self._ttt_long_span_valid_tokens + long_weight
        )
        assert self._ttt_long_span_loss_updates is not None
        self._ttt_long_span_loss_updates = (
            self._ttt_long_span_loss_updates + long_weight.gt(0).float()
        )
        for name in ("long_span_loss", "long_span_loss_post_update"):
            value = metrics.get(name)
            if value is None:
                raise KeyError(f"TTT update omitted required metric {name!r}")
            weighted = value.detach().float() * long_weight
            self._ttt_loss_sums[name] = (
                self._ttt_loss_sums.get(name, torch.zeros_like(long_weight)) + weighted
            )

        replay_weight = (
            metrics.get("history_replay_valid_tokens", torch.zeros_like(weight))
            .detach()
            .float()
        )
        if self._ttt_history_replay_valid_tokens is None:
            self._ttt_history_replay_valid_tokens = torch.zeros_like(weight)
            self._ttt_history_replay_loss_updates = torch.zeros_like(weight)
        self._ttt_history_replay_valid_tokens = (
            self._ttt_history_replay_valid_tokens + replay_weight
        )
        self._ttt_history_replay_loss_updates = (
            self._ttt_history_replay_loss_updates + replay_weight.gt(0).float()
        )
        for name in ("history_replay_loss", "history_replay_loss_post_update"):
            value = metrics.get(name, torch.zeros_like(weight)).detach().float()
            self._ttt_loss_sums[name] = (
                self._ttt_loss_sums.get(name, torch.zeros_like(weight))
                + value * replay_weight
            )
        for name in (
            "update_norm",
            "relative_update_norm",
            "gradient_norm",
            "fast_weight_fp32",
            # ABLATION DIAGNOSTICS: actual token-wise writer mode, gate and
            # normalized MSE (separate from the differentiated update objective).
            "inner_update_upstream",
            "token_gate_mean",
            "eta_mean",
            "reconstruction_mse",
            # ABLATION DIAGNOSTIC: carry the actual readout branch through
            # timeline replay, rather than inferring it from configuration.
            "rms_residual_enabled",
        ):
            value = metrics.get(name, torch.zeros_like(weight)).detach().float()
            self._ttt_loss_sums[name] = (
                self._ttt_loss_sums.get(name, torch.zeros_like(weight)) + value * weight
            )

    def _snapshot_ttt_loss_metrics(self) -> Dict[str, torch.Tensor]:
        """Return replay-aggregatable detached sums and denominators."""

        assert self._prototype is not None
        zero = self._prototype.embeddings.new_zeros((), dtype=torch.float32)
        return {
            # ABLATION DIAGNOSTICS: actual tokens processed by inner updates,
            # excluding masked padding/echo/state removed by the allocator.
            **{f"write_{name}_tokens": self._write_modality_counts.get(name, zero)
               for name in ("audio", "text", "boundary", "state")},
            **{f"memory_{name}_tokens": (
                zero if self.state is None else (
                    self.state.memory_mask & self.state.memory_modality_ids.eq(modality)
                ).sum().detach().float())
               for name, modality in (("audio", 0), ("text", 1), ("boundary", 2), ("state", 3))},
            **{
                f"{name}_weighted_sum": self._ttt_loss_sums.get(name, zero)
                for name in (
                    "inner_loss",
                    "reconstruction_loss",
                    "long_span_loss",
                    "inner_loss_post_update",
                    "reconstruction_loss_post_update",
                    "long_span_loss_post_update",
                    "history_replay_loss",
                    "history_replay_loss_post_update",
                    "history_replay_contribution",
                    "update_norm",
                    "relative_update_norm",
                    "gradient_norm",
                    "fast_weight_fp32",
                    "inner_update_upstream",
                    "token_gate_mean",
                    "eta_mean",
                    "reconstruction_mse",
                    "rms_residual_enabled",
                )
            },
            "loss_valid_tokens": (
                zero
                if self._ttt_loss_valid_tokens is None
                else self._ttt_loss_valid_tokens
            ),
            "long_span_valid_tokens": (
                zero
                if self._ttt_long_span_valid_tokens is None
                else self._ttt_long_span_valid_tokens
            ),
            "loss_updates": (
                zero if self._ttt_loss_updates is None else self._ttt_loss_updates
            ),
            "long_span_loss_updates": (
                zero
                if self._ttt_long_span_loss_updates is None
                else self._ttt_long_span_loss_updates
            ),
            "history_replay_valid_tokens": (
                zero
                if self._ttt_history_replay_valid_tokens is None
                else self._ttt_history_replay_valid_tokens
            ),
            "history_replay_loss_updates": (
                zero
                if self._ttt_history_replay_loss_updates is None
                else self._ttt_history_replay_loss_updates
            ),
        }

    @staticmethod
    def _compact_timeline(timeline: TimelineEmbeddingBatch) -> TimelineEmbeddingBatch:
        timeline.validate()
        if timeline.embeddings.shape[0] != 1:
            raise ValueError("A runtime memory session accepts one conversation")
        indices = torch.nonzero(timeline.valid_mask[0], as_tuple=False).flatten()
        if indices.numel() == timeline.embeddings.shape[1]:
            return timeline
        oracle = (
            None
            if timeline.oracle_mask is None
            else timeline.oracle_mask[:, indices]
        )
        return TimelineEmbeddingBatch(
            embeddings=timeline.embeddings[:, indices],
            token_kinds=timeline.token_kinds[:, indices],
            turn_ids=timeline.turn_ids[:, indices],
            segment_ids=timeline.segment_ids[:, indices],
            order_ids=timeline.order_ids[:, indices],
            valid_mask=torch.ones(
                1,
                indices.numel(),
                dtype=torch.bool,
                device=timeline.valid_mask.device,
            ),
            oracle_mask=oracle,
        )

    @staticmethod
    def _concatenate_timeline(
        pieces: List[TimelineEmbeddingBatch],
        prototype: TimelineEmbeddingBatch,
    ) -> TimelineEmbeddingBatch:
        if not pieces:
            return TimelineEmbeddingBatch(
                embeddings=prototype.embeddings[:, :0],
                token_kinds=prototype.token_kinds[:, :0],
                turn_ids=prototype.turn_ids[:, :0],
                segment_ids=prototype.segment_ids[:, :0],
                order_ids=prototype.order_ids[:, :0],
                valid_mask=prototype.valid_mask[:, :0],
                oracle_mask=(
                    None
                    if prototype.oracle_mask is None
                    else prototype.oracle_mask[:, :0]
                ),
            )
        oracle_mask = None
        if all(piece.oracle_mask is not None for piece in pieces):
            oracle_mask = torch.cat(
                [piece.oracle_mask for piece in pieces if piece.oracle_mask is not None],
                dim=1,
            )
        return TimelineEmbeddingBatch(
            embeddings=torch.cat([piece.embeddings for piece in pieces], dim=1),
            token_kinds=torch.cat([piece.token_kinds for piece in pieces], dim=1),
            turn_ids=torch.cat([piece.turn_ids for piece in pieces], dim=1),
            segment_ids=torch.cat([piece.segment_ids for piece in pieces], dim=1),
            order_ids=torch.cat([piece.order_ids for piece in pieces], dim=1),
            valid_mask=torch.cat([piece.valid_mask for piece in pieces], dim=1),
            oracle_mask=oracle_mask,
        )

    @staticmethod
    def _write_kind(kind: int, retain_state_tokens: bool) -> bool:
        return is_ttt_write_kind(
            kind,
            retain_state_tokens=retain_state_tokens,
        )

    def _append_handoff_token(
        self,
        token: TimelineEmbeddingBatch,
    ) -> None:
        """Move one complete timeline position from RAW into HANDOFF.

        HANDOFF retains state/silence as well as content.  The independent TTT
        write buffer is the only place where the setup's write-kind filter is
        applied.
        """

        self._handoff.append(token)
        self.peak_handoff_positions = max(
            self.peak_handoff_positions,
            len(self._handoff),
        )
        kind = int(token.token_kinds[0, 0].item())
        if self._write_kind(kind, self.retain_state_tokens):
            write = build_write_stream(token)
            if self.retain_state_tokens and write.embeddings.shape[1] == 0:
                # Setup-5 retains dense states using the existing STATE metadata.
                write = MemoryBatch(
                    embeddings=token.embeddings,
                    valid_mask=token.valid_mask,
                    modality_ids=torch.full_like(token.turn_ids, 3),
                    role_ids=torch.full_like(token.turn_ids, 1),
                    turn_ids=token.turn_ids,
                    segment_ids=token.segment_ids,
                    order_ids=token.order_ids,
                )
            self._pending_write.append(write)
            if (
                self.commit_policy == "fixed_write"
                and len(self._pending_write) == self.manager.minibatch_tokens
            ):
                self._update_pending_write()
        if len(self._handoff) == self.handoff_history_tokens:
            self._flush_handoff_boundary()
        elif len(self._handoff) > self.handoff_history_tokens:
            raise RuntimeError("HANDOFF exceeded its fixed position budget")

    def _update_pending_write(
        self,
        *,
        pad_to_minibatch: bool = False,
        auto_commit: bool = True,
    ) -> None:
        """Run one fixed-shape TTT minibatch from valid pending writes."""

        if not self._pending_write:
            raise RuntimeError("Cannot update an empty TTT write buffer")
        valid_count = min(
            len(self._pending_write),
            self.manager.minibatch_tokens,
        )
        if not pad_to_minibatch and valid_count != self.manager.minibatch_tokens:
            raise RuntimeError("A regular TTT update requires one full minibatch")
        minibatch = self.manager.concatenate_batches(
            self._pending_write[:valid_count]
        )
        self._pending_write = self._pending_write[valid_count:]
        self._apply_minibatch_update(
            minibatch,
            valid_count=valid_count,
            auto_commit=auto_commit,
        )

    def _apply_minibatch_update(
        self,
        minibatch: MemoryBatch,
        *,
        valid_count: int,
        auto_commit: bool,
    ) -> None:
        """Apply one fixed-slot update; masked padding is a fast-weight no-op."""

        if valid_count < 0 or valid_count > self.manager.minibatch_tokens:
            raise RuntimeError("A TTT minibatch has an invalid valid-token count")
        result = self.manager.update_minibatch(
            minibatch,
            state=self.state,
            mode=self.mode,
        )
        self._record_ttt_loss_metrics(result.metrics)
        for name, modality in (("audio", 0), ("text", 1), ("boundary", 2), ("state", 3)):
            count = (minibatch.valid_mask & minibatch.modality_ids.eq(modality)).sum().detach().float()
            self._write_modality_counts[name] = self._write_modality_counts.get(name, torch.zeros_like(count)) + count
        self.state = (
            result.state.detach()
            if self.mode == UpdateMode.DETACHED
            else result.state
        )
        self._candidate_blocks.append(result.candidates)
        self.ttt_updates += 1
        padding = self.manager.minibatch_tokens - valid_count
        if padding:
            self.padded_ttt_minibatches += 1
            self.padded_ttt_slots += padding
        if (
            auto_commit
            and len(self._candidate_blocks) == self.manager.minibatches_per_commit
        ):
            self._commit_candidates()

    def _append_all_padding_minibatch(self) -> None:
        """Fill a fixed-WRITE commit group without changing fast weights."""

        if not self._candidate_blocks:
            raise RuntimeError("Padding requires a valid candidate prototype")
        empty = self._candidate_blocks[-1].slice_tokens(0, 0)
        self._apply_minibatch_update(
            empty,
            valid_count=0,
            auto_commit=False,
        )

    def _flush_handoff_boundary(self) -> None:
        """Commit all HANDOFF writes, padding only the last 256-token update."""

        if not self._candidate_blocks and not self._pending_write:
            self._compact_nonwrite_handoff()
            return

        # handoff_full deliberately defers all fast-weight updates until the
        # fixed 3072-position visibility boundary. fixed_write may already have
        # one staged 256-token block and only needs to flush its residual.
        while len(self._pending_write) >= self.manager.minibatch_tokens:
            self._update_pending_write(auto_commit=False)
        if self._pending_write:
            self._update_pending_write(
                pad_to_minibatch=True,
                auto_commit=False,
            )
        variable_group = self.commit_policy == "handoff_full"
        if not variable_group:
            while len(self._candidate_blocks) < self.manager.minibatches_per_commit:
                self._append_all_padding_minibatch()
            if len(self._candidate_blocks) != self.manager.minibatches_per_commit:
                raise RuntimeError("Fixed-WRITE boundary exceeded one commit group")
        self._commit_candidates(
            handoff_boundary=True,
            variable_group=variable_group,
        )

    def _compact_nonwrite_handoff(self) -> None:
        """Drop a full all-non-write span and version the visible prefix once."""

        if not self._handoff:
            raise RuntimeError("Cannot compact an empty HANDOFF")
        for token in self._handoff:
            kind = int(token.token_kinds[0, 0].item())
            if self._write_kind(kind, self.retain_state_tokens):
                raise RuntimeError("A WRITE token reached non-write compaction")
        self._handoff.clear()
        self.visibility_compactions += 1
        self.memory_version += 1
        if self.on_memory_refresh is not None:
            self.on_memory_refresh(self.snapshot())

    def _commit_candidates(
        self,
        *,
        handoff_boundary: bool = False,
        variable_group: bool = False,
    ) -> None:
        if self.state is None:
            raise RuntimeError("Cannot commit candidates before a TTT update")
        candidates = self.manager.concatenate_batches(self._candidate_blocks)
        self.state = self.manager.commit_candidates(
            candidates,
            self.state,
            allow_padded_group=handoff_boundary,
            allow_variable_group=variable_group,
        )
        if self.mode == UpdateMode.DETACHED:
            self.state = self.state.detach()
        valid_orders = candidates.order_ids[candidates.valid_mask]
        valid_count = int(valid_orders.numel())
        if valid_count <= 0:
            raise RuntimeError("A candidate commit contains no valid WRITE token")
        if (
            not handoff_boundary
            and valid_count != self.manager.config.compression_step_tokens
        ):
            raise RuntimeError("Candidate staging violated the compression cadence")
        # A commit always represents the whole current HANDOFF span. A normal
        # fixed-WRITE commit is triggered by its newest (512th) WRITE token;
        # a boundary commit also includes trailing non-write clock positions.
        self._handoff.clear()
        self._candidate_blocks = []
        self.memory_version += 1
        self.compression_commits += 1
        self.committed_write_tokens += valid_count
        if handoff_boundary:
            self.handoff_boundary_commits += 1
        if self.on_memory_refresh is not None:
            self.on_memory_refresh(self.snapshot())

    def append_stream(self, timeline: TimelineEmbeddingBatch, *, snapshot_at_end: bool = True) -> Optional[HistorySnapshot]:
        """Consume new SALMONN positions in order and return the final snapshot."""

        timeline = self._compact_timeline(timeline)
        if timeline.embeddings.shape[1] == 0:
            if self._prototype is None:
                self._prototype = timeline
            return self.snapshot() if snapshot_at_end else None
        first_order = int(timeline.order_ids[0, 0].item())
        if first_order <= self.consumed_through_order:
            raise ValueError("Timeline positions were replayed or arrived out of order")
        self._prototype = timeline
        for position in range(timeline.embeddings.shape[1]):
            token = timeline.slice_tokens(position, position + 1)
            order = int(token.order_ids[0, 0].item())
            if order <= self.consumed_through_order:
                raise ValueError("Timeline order_ids must be strictly increasing")
            self._raw.append(token)
            self.consumed_through_order = order
            if len(self._raw) > self.raw_history_tokens:
                self._append_handoff_token(self._raw.popleft())
            if len(self._raw) > self.raw_history_tokens:
                raise RuntimeError("RAW exceeded its fixed position budget")
            if self.uncompressed_positions > self.uncompressed_history_tokens:
                raise RuntimeError("Direct history exceeded RAW+HANDOFF budgets")
        return self.snapshot() if snapshot_at_end else None

    def snapshot(self) -> HistorySnapshot:
        if self._prototype is None:
            raise RuntimeError("A session has no timeline prototype yet")
        if self.state is None:
            memory_embeddings = self._prototype.embeddings.new_zeros(
                1, 0, self.manager.hidden_size
            )
            memory_mask = torch.zeros(
                1,
                0,
                dtype=torch.bool,
                device=self._prototype.embeddings.device,
            )
        else:
            memory_embeddings = self.state.memory_embeddings
            memory_mask = self.state.memory_mask
        return HistorySnapshot(
            memory_embeddings=memory_embeddings,
            memory_mask=memory_mask,
            handoff=self._concatenate_timeline(
                list(self._handoff), self._prototype
            ),
            raw=self._concatenate_timeline(list(self._raw), self._prototype),
            memory_version=self.memory_version,
            ttt_updates=self.ttt_updates,
            compression_commits=self.compression_commits,
            peak_handoff_positions=self.peak_handoff_positions,
            handoff_boundary_commits=self.handoff_boundary_commits,
            padded_ttt_minibatches=self.padded_ttt_minibatches,
            padded_ttt_slots=self.padded_ttt_slots,
            visibility_compactions=self.visibility_compactions,
            ttt_loss_metrics=self._snapshot_ttt_loss_metrics(),
        )

    @property
    def pending_write_tokens(self) -> int:
        return len(self._pending_write)

    @property
    def staged_candidate_tokens(self) -> int:
        return len(self._candidate_blocks) * self.manager.minibatch_tokens

    @property
    def uncompressed_positions(self) -> int:
        return len(self._handoff) + len(self._raw)

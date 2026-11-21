"""ABLATION: independent audio/text TTT, one global commit/visibility clock.

Reuse the existing TTT update and similarity-discard implementation unchanged.
Modality masks isolate both fast weights and candidate budgets. Global timeline
order_ids survive every selection; a chronological merge, NOT text/audio
concatenation, forms the single prefix consumed by the unchanged LLM reader.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
from torch import nn

from ..config import MemoryConfig
from .manager import SharedTTTMemoryManager, TTTMinibatchOutput
from .types import MemoryBatch, MemoryManagerState, UpdateMode

_BATCH_FIELDS = (
    "embeddings", "valid_mask", "modality_ids", "role_ids",
    "turn_ids", "segment_ids", "order_ids",
)


def _state_batch(state: MemoryManagerState) -> MemoryBatch:
    return MemoryBatch(
        embeddings=state.memory_embeddings,
        valid_mask=state.memory_mask,
        modality_ids=state.memory_modality_ids,
        role_ids=state.memory_role_ids,
        turn_ids=state.memory_turn_ids,
        segment_ids=state.memory_segment_ids,
        order_ids=state.memory_order_ids,
    )


def _chronological_merge(audio: MemoryBatch, text: MemoryBatch) -> MemoryBatch:
    """Gather embeddings AND all metadata with the same original-position sort.

    Never sort by turn/segment: real overlap may interleave roles inside a
    turn. Never renumber per modality: that loses cross-modality chronology.
    Absolute gaps are not recreated as silence/padding in the compressed LLM
    prefix; only the original relative ordering is preserved.
    """
    combined = SharedTTTMemoryManager.concatenate_batches((audio, text))
    assert combined.order_ids is not None
    maximum = int(combined.valid_mask.sum(dim=1).max().item())
    orders = combined.order_ids.masked_fill(~combined.valid_mask, torch.iinfo(torch.long).max)
    indices = orders.argsort(dim=1, stable=True)[:, :maximum]

    def gather(value):
        if value is None:
            return None
        positions = indices
        if value.ndim == 3:
            positions = indices.unsqueeze(-1).expand(-1, -1, value.shape[-1])
        return value.gather(1, positions)

    result = MemoryBatch(**{name: gather(getattr(combined, name)) for name in _BATCH_FIELDS})
    _assert_order(result)
    return result


def _assert_order(batch: MemoryBatch) -> None:
    if batch.order_ids is None:
        raise ValueError("Dual TTT requires original global order_ids")
    if batch.order_ids.dtype != torch.long:
        raise TypeError("Dual TTT order_ids must be int64 original positions")
    for ids in (row[mask] for row, mask in zip(batch.order_ids, batch.valid_mask)):
        if torch.any(ids < 0) or torch.any(ids[1:] <= ids[:-1]):
            raise ValueError("Dual TTT requires unique, strictly increasing global order_ids")


@dataclass
class DualMemoryManagerState:
    audio: MemoryManagerState
    text: MemoryManagerState
    memory: MemoryBatch

    @property
    def memory_embeddings(self):
        return self.memory.embeddings

    @property
    def memory_mask(self):
        return self.memory.valid_mask

    @property
    def memory_modality_ids(self):
        return self.memory.modality_ids

    @property
    def memory_role_ids(self):
        return self.memory.role_ids

    @property
    def memory_turn_ids(self):
        return self.memory.turn_ids

    @property
    def memory_segment_ids(self):
        return self.memory.segment_ids

    @property
    def memory_order_ids(self):
        return self.memory.order_ids

    def detach(self):
        memory = MemoryBatch(**{
            name: getattr(self.memory, name).detach() for name in _BATCH_FIELDS
        })
        return DualMemoryManagerState(self.audio.detach(), self.text.detach(), memory)


class DualTTTMemoryManager(SharedTTTMemoryManager):
    """Same session API, two independent leaf writers, no extra RAW/HANDOFF.

    A GLOBAL 256-write minibatch becomes two masked 256-slot minibatches. Their
    valid counts sum to the original count; absent-modality/padding slots have
    zero objective weight and cannot create candidates. Both lag rings advance
    on the original clock, so long_span_tokens keeps its baseline meaning.
    A GLOBAL 512-slot commit publishes both pools atomically, once.
    """

    def __init__(self, hidden_size: int, config: MemoryConfig):
        nn.Module.__init__(self)
        if (
            min(config.audio_memory_tokens, config.text_memory_tokens) <= 0
            or config.audio_memory_tokens + config.text_memory_tokens != config.memory_tokens
        ):
            raise ValueError("Dual audio/text budgets must be positive and sum to memory_tokens")
        if config.protected_boundary_tokens or config.retain_state_tokens_override:
            raise ValueError("Dual TTT removes state writes and has no protected boundary quota")
        self.hidden_size, self.config = hidden_size, config
        self.audio_manager = SharedTTTMemoryManager(
            hidden_size, replace(config, memory_tokens=config.audio_memory_tokens)
        )
        self.text_manager = SharedTTTMemoryManager(
            hidden_size, replace(config, memory_tokens=config.text_memory_tokens)
        )

    @property
    def writer_managers(self):
        return self.audio_manager, self.text_manager

    def initial_state(self, batch_size, device, dtype, mode):
        audio, text = (
            manager.initial_state(batch_size, device, dtype, mode)
            for manager in self.writer_managers
        )
        memory = _chronological_merge(_state_batch(audio), _state_batch(text))
        return DualMemoryManagerState(audio, text, memory)

    @staticmethod
    def _route(batch, modality):
        # Keep the original global slots. Only validity changes; cross-modal
        # metadata/timestamps are never renumbered or interpreted as padding.
        selected = batch.modality_ids.eq(modality)
        if modality == 1:
            # Headers/EOT are TEXTUAL boundary embeddings in the original
            # write stream. Preserve them and their modality=2 metadata in
            # the text quota, rather than dropping them/changing commit times.
            selected = selected | batch.modality_ids.eq(2)
        return replace(batch, valid_mask=batch.valid_mask & selected)

    @staticmethod
    def _combine_metrics(audio_output, text_output):
        """Combine logging objectives by their actual valid-token denominators."""
        zero = audio_output.candidates.embeddings.new_zeros((), dtype=torch.float32)
        normalized = []
        for output in (audio_output, text_output):
            values = dict(output.metrics)
            # The inherited all-padding fast-weight NO-OP intentionally returns
            # only all_padding_noop. Give that branch explicit ZERO weight;
            # otherwise a missing modality would erase the other branch's logs.
            values.setdefault("objective_valid_tokens", zero)
            values.setdefault("long_span_valid_tokens", zero)
            values.setdefault("history_replay_valid_tokens", zero)
            for name in (
                "inner_loss", "reconstruction_loss", "inner_loss_post_update",
                "reconstruction_loss_post_update", "long_span_loss", "long_span_loss_post_update",
                "history_replay_loss", "history_replay_loss_post_update", "history_replay_contribution",
            ):
                values.setdefault(name, zero)
            normalized.append(values)
        audio, text = normalized
        metrics = {}
        counts = ("objective_valid_tokens", "long_span_valid_tokens", "history_replay_valid_tokens")
        for name in audio.keys() | text.keys():
            if name in counts or name.endswith("_tokens"):
                metrics[name] = audio.get(name, zero) + text.get(name, zero)
                continue
            if name.startswith("long_span_loss"):
                denominator = "long_span_valid_tokens"
            elif name.startswith("history_replay_loss"):
                denominator = "history_replay_valid_tokens"
            else:
                denominator = "objective_valid_tokens"
            left, right = audio[denominator], text[denominator]
            metrics[name] = (
                audio.get(name, zero) * left + text.get(name, zero) * right
            ) / (left + right).clamp_min(1.0)
        return metrics

    def update_minibatch(
        self,
        block: MemoryBatch,
        state: Optional[DualMemoryManagerState] = None,
        mode: UpdateMode = UpdateMode.DIFFERENTIABLE,
    ):
        block.validate(self.hidden_size)
        _assert_order(block)
        if torch.any(block.valid_mask & (block.modality_ids > 2)):
            raise ValueError("Dual TTT cannot route state writes")
        block = self._pad_minibatch(block)
        if state is None:
            state = self.initial_state(
                block.embeddings.shape[0], block.embeddings.device, block.embeddings.dtype, mode
            )
        audio = self.audio_manager.update_minibatch(self._route(block, 0), state.audio, mode)
        text = self.text_manager.update_minibatch(self._route(block, 1), state.text, mode)
        # Both outputs retain the SAME global slot layout. Restore exactly one
        # transformed candidate per real source token, not 2x256 new positions.
        embeddings = torch.where(
            audio.candidates.valid_mask.unsqueeze(-1),
            audio.candidates.embeddings,
            text.candidates.embeddings,
        )
        candidates = replace(block, embeddings=embeddings)
        updated = DualMemoryManagerState(audio.state, text.state, state.memory)
        return TTTMinibatchOutput(candidates, updated, self._combine_metrics(audio, text))

    def commit_candidates(
        self,
        candidates: MemoryBatch,
        state: DualMemoryManagerState,
        *,
        allow_padded_group=False,
        allow_variable_group=False,
    ):
        candidates.validate(self.hidden_size)
        _assert_order(candidates)
        slots = candidates.embeddings.shape[1]
        if slots <= 0 or slots % self.minibatch_tokens or (
                not allow_variable_group and slots != self.config.compression_step_tokens):
            raise ValueError("Dual commit must preserve the global compression cadence")
        counts = candidates.valid_mask.sum(dim=1)
        if not allow_padded_group and torch.any((counts > 0) & (counts != slots)):
            raise ValueError("A normal dual commit cannot contain masked global slots")
        if torch.any(candidates.valid_mask & (candidates.modality_ids > 2)):
            raise ValueError("Dual TTT cannot commit state writes")
        # Each branch sees the same global commit boundary, with the OTHER
        # modality masked out. Its fixed quota is never lent to the other pool.
        audio = self.audio_manager.commit_candidates(
            self._route(candidates, 0), state.audio,
            allow_padded_group=True, allow_variable_group=allow_variable_group,
        )
        text = self.text_manager.commit_candidates(
            self._route(candidates, 1), state.text,
            allow_padded_group=True, allow_variable_group=allow_variable_group,
        )
        memory = _chronological_merge(_state_batch(audio), _state_batch(text))
        if torch.any(memory.valid_mask.sum(dim=1) > self.config.memory_tokens):
            raise RuntimeError("Dual TTT exceeded the combined prefix budget")
        return DualMemoryManagerState(audio, text, memory)

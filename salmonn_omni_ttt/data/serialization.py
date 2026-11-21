"""Filtering rules for converting evicted dialogue events into write tokens."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import torch

from ..memory.types import MemoryBatch, MemoryModality, MemoryRole


class TimelineTokenKind(IntEnum):
    USER_AUDIO = 0
    ASSISTANT_TEXT = 1
    TURN_BOUNDARY = 2
    USER_SILENCE = 3
    # The simple-mode assistant clock may contain silence or echo-scaled
    # assistant audio.  It remains LLM/RAW-visible for temporal alignment but
    # is deliberately absent from the TTT write stream.
    ASSISTANT_PLAYBACK_CLOCK = 4
    # Serialized timelines created before the echo policy used this name.
    ASSISTANT_SILENCE = 4
    DENSE_STATE = 5


TTT_CONTENT_WRITE_KINDS = frozenset(
    {
        TimelineTokenKind.USER_AUDIO,
        TimelineTokenKind.ASSISTANT_TEXT,
        TimelineTokenKind.TURN_BOUNDARY,
    }
)


def is_ttt_write_kind(kind: int, *, retain_state_tokens: bool = False) -> bool:
    """Return whether one evicted timeline position may update fast weights."""

    value = int(kind)
    if value in TTT_CONTENT_WRITE_KINDS:
        return True
    return retain_state_tokens and value == int(TimelineTokenKind.DENSE_STATE)


@dataclass
class TimelineEmbeddingBatch:
    embeddings: torch.Tensor
    token_kinds: torch.Tensor
    turn_ids: torch.Tensor
    segment_ids: torch.Tensor
    order_ids: torch.Tensor
    valid_mask: torch.Tensor
    oracle_mask: Optional[torch.Tensor] = None

    def validate(self) -> None:
        if self.embeddings.ndim != 3:
            raise ValueError(
                "Timeline embeddings must have shape [batch, sequence, hidden]"
            )
        expected = self.embeddings.shape[:2]
        for name in (
            "token_kinds",
            "turn_ids",
            "segment_ids",
            "order_ids",
            "valid_mask",
        ):
            if tuple(getattr(self, name).shape) != tuple(expected):
                raise ValueError(
                    "Timeline field '%s' has an incompatible shape" % name
                )
        if self.oracle_mask is not None and tuple(self.oracle_mask.shape) != tuple(
            expected
        ):
            raise ValueError("Timeline oracle_mask has an incompatible shape")
        if self.valid_mask.dtype != torch.bool:
            raise TypeError("Timeline valid_mask must be boolean")
        valid_orders = self.order_ids[self.valid_mask]
        if valid_orders.numel() and torch.any(valid_orders[1:] <= valid_orders[:-1]):
            # The flattened check is intentionally strict for the single-session
            # stream contract. Batched callers validate rows before replay.
            if self.embeddings.shape[0] == 1:
                raise ValueError("Timeline order_ids must be strictly increasing")

    def slice_tokens(self, start: int, end: int) -> "TimelineEmbeddingBatch":
        return TimelineEmbeddingBatch(
            embeddings=self.embeddings[:, start:end],
            token_kinds=self.token_kinds[:, start:end],
            turn_ids=self.turn_ids[:, start:end],
            segment_ids=self.segment_ids[:, start:end],
            order_ids=self.order_ids[:, start:end],
            valid_mask=self.valid_mask[:, start:end],
            oracle_mask=(
                None if self.oracle_mask is None else self.oracle_mask[:, start:end]
            ),
        )


def build_write_stream(timeline: TimelineEmbeddingBatch) -> MemoryBatch:
    timeline.validate()

    # ASSISTANT_PLAYBACK_CLOCK includes deterministic simple-mode echo when
    # echo_ratio > 0.  It is context timing, not independent memory evidence.
    content_mask = torch.zeros_like(timeline.valid_mask)
    for kind in TTT_CONTENT_WRITE_KINDS:
        content_mask |= timeline.token_kinds == int(kind)
    content_mask = content_mask & timeline.valid_mask
    batch_items = []
    for batch_index in range(timeline.embeddings.shape[0]):
        batch_items.append(
            torch.nonzero(content_mask[batch_index], as_tuple=False).flatten()
        )
    max_length = max((indices.numel() for indices in batch_items), default=0)
    batch_size, _, hidden_size = timeline.embeddings.shape
    embeddings = timeline.embeddings.new_zeros(batch_size, max_length, hidden_size)
    valid_mask = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.bool,
        device=timeline.embeddings.device,
    )
    modality_ids = torch.zeros_like(valid_mask, dtype=torch.long)
    role_ids = torch.zeros_like(valid_mask, dtype=torch.long)
    turn_ids = torch.zeros_like(valid_mask, dtype=torch.long)
    segment_ids = torch.full_like(valid_mask, -1, dtype=torch.long)
    order_ids = torch.full_like(valid_mask, -1, dtype=torch.long)

    for batch_index, indices in enumerate(batch_items):
        length = indices.numel()
        if length == 0:
            continue
        kinds = timeline.token_kinds[batch_index, indices]
        embeddings[batch_index, :length] = timeline.embeddings[batch_index, indices]
        valid_mask[batch_index, :length] = True
        modality_ids[batch_index, :length] = torch.where(
            kinds == int(TimelineTokenKind.USER_AUDIO),
            int(MemoryModality.AUDIO),
            torch.where(
                kinds == int(TimelineTokenKind.ASSISTANT_TEXT),
                int(MemoryModality.TEXT),
                int(MemoryModality.BOUNDARY),
            ),
        )
        role_ids[batch_index, :length] = torch.where(
            kinds == int(TimelineTokenKind.USER_AUDIO),
            int(MemoryRole.USER),
            int(MemoryRole.ASSISTANT),
        )
        turn_ids[batch_index, :length] = timeline.turn_ids[batch_index, indices]
        segment_ids[batch_index, :length] = timeline.segment_ids[batch_index, indices]
        order_ids[batch_index, :length] = timeline.order_ids[batch_index, indices]

    return MemoryBatch(
        embeddings=embeddings,
        valid_mask=valid_mask,
        modality_ids=modality_ids,
        role_ids=role_ids,
        turn_ids=turn_ids,
        segment_ids=segment_ids,
        order_ids=order_ids,
    )

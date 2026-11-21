"""Data contracts shared by memory preprocessing, training, and runtime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Dict, Optional, Tuple

import torch

from .replay import HistoryReplayState


class MemoryModality(IntEnum):
    AUDIO = 0
    TEXT = 1
    BOUNDARY = 2
    STATE = 3


class MemoryRole(IntEnum):
    USER = 0
    ASSISTANT = 1
    SYSTEM = 2


class UpdateMode(str, Enum):
    DIFFERENTIABLE = "differentiable"
    DETACHED = "detached"


@dataclass
class MemoryBatch:
    embeddings: torch.Tensor
    valid_mask: torch.Tensor
    modality_ids: torch.Tensor
    role_ids: torch.Tensor
    turn_ids: torch.Tensor
    segment_ids: Optional[torch.Tensor] = None
    order_ids: Optional[torch.Tensor] = None

    def validate(self, hidden_size: Optional[int] = None) -> None:
        if self.embeddings.ndim != 3:
            raise ValueError("embeddings must have shape [batch, sequence, hidden]")
        batch_shape = self.embeddings.shape[:2]
        named_tensors = {
            "valid_mask": self.valid_mask,
            "modality_ids": self.modality_ids,
            "role_ids": self.role_ids,
            "turn_ids": self.turn_ids,
        }
        if self.segment_ids is not None:
            named_tensors["segment_ids"] = self.segment_ids
        if self.order_ids is not None:
            named_tensors["order_ids"] = self.order_ids
        for name, tensor in named_tensors.items():
            if tuple(tensor.shape) != tuple(batch_shape):
                raise ValueError(
                    "%s must match the first two embedding dimensions" % name
                )
        if hidden_size is not None and self.embeddings.shape[-1] != hidden_size:
            raise ValueError(
                "Memory embeddings do not match the configured hidden size"
            )
        if self.valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask must be a boolean tensor")
        valid_modalities = self.modality_ids[self.valid_mask]
        if valid_modalities.numel() and (
            valid_modalities.min() < int(MemoryModality.AUDIO)
            or valid_modalities.max() > int(MemoryModality.STATE)
        ):
            raise ValueError("modality_ids contain an unsupported value")
        valid_roles = self.role_ids[self.valid_mask]
        if valid_roles.numel() and (
            valid_roles.min() < int(MemoryRole.USER)
            or valid_roles.max() > int(MemoryRole.SYSTEM)
        ):
            raise ValueError("role_ids contain an unsupported value")

    def slice_tokens(self, start: int, end: int) -> "MemoryBatch":
        return MemoryBatch(
            embeddings=self.embeddings[:, start:end],
            valid_mask=self.valid_mask[:, start:end],
            modality_ids=self.modality_ids[:, start:end],
            role_ids=self.role_ids[:, start:end],
            turn_ids=self.turn_ids[:, start:end],
            segment_ids=(
                None if self.segment_ids is None else self.segment_ids[:, start:end]
            ),
            order_ids=(
                None if self.order_ids is None else self.order_ids[:, start:end]
            ),
        )


@dataclass
class FastWeightState:
    w1: torch.Tensor
    b1: torch.Tensor
    w2: torch.Tensor
    b2: torch.Tensor

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return self.w1, self.b1, self.w2, self.b2

    def detach(self) -> "FastWeightState":
        return FastWeightState(*(tensor.detach() for tensor in self.tensors()))


@dataclass
class TTTStepOutput:
    state: FastWeightState
    candidates: torch.Tensor
    metrics: Dict[str, torch.Tensor]


@dataclass
class MemoryManagerState:
    fast_weights: FastWeightState
    memory_embeddings: torch.Tensor
    memory_mask: torch.Tensor
    memory_modality_ids: torch.Tensor
    memory_role_ids: torch.Tensor
    memory_turn_ids: torch.Tensor
    memory_segment_ids: torch.Tensor
    memory_order_ids: torch.Tensor
    lag_ring: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    # Replay stores detached immutable tensors and conversation-local RNG state.
    history_replay: Optional[HistoryReplayState] = None

    def detach(self) -> "MemoryManagerState":
        return MemoryManagerState(
            fast_weights=self.fast_weights.detach(),
            memory_embeddings=self.memory_embeddings.detach(),
            memory_mask=self.memory_mask.detach(),
            memory_modality_ids=self.memory_modality_ids.detach(),
            memory_role_ids=self.memory_role_ids.detach(),
            memory_turn_ids=self.memory_turn_ids.detach(),
            memory_segment_ids=self.memory_segment_ids.detach(),
            memory_order_ids=self.memory_order_ids.detach(),
            lag_ring=tuple(
                (embeddings.detach(), mask.detach())
                for embeddings, mask in self.lag_ring
            ),
            history_replay=self.history_replay,
        )

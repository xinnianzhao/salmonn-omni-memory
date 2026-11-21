"""Variable-length memory-prefix packing for embedding-level injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import torch
from torch import nn


@dataclass(frozen=True)
class PrefixPackPlan:
    raw_lengths: torch.Tensor
    memory_lengths: torch.Tensor
    insertion_positions: torch.Tensor
    packed_lengths: torch.Tensor
    max_packed_length: int
    include_delimiters: bool

    @property
    def prefix_lengths(self) -> torch.Tensor:
        if not self.include_delimiters:
            return self.memory_lengths
        return torch.where(
            self.memory_lengths > 0,
            self.memory_lengths + 2,
            self.memory_lengths,
        )


class MemoryPrefixPacker(nn.Module):
    def __init__(self, hidden_size: int, max_context_length: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.max_context_length = max_context_length
        self.memory_start = nn.Parameter(torch.empty(hidden_size))
        self.memory_end = nn.Parameter(torch.empty(hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.memory_start, mean=0.0, std=0.02)
        nn.init.normal_(self.memory_end, mean=0.0, std=0.02)

    def make_plan(
        self,
        attention_mask: torch.Tensor,
        memory_mask: torch.Tensor,
        insertion_positions: torch.Tensor,
        *,
        include_delimiters: bool = True,
    ) -> PrefixPackPlan:
        if attention_mask.ndim != 2 or memory_mask.ndim != 2:
            raise ValueError("Attention and memory masks must be two-dimensional")
        if attention_mask.shape[0] != memory_mask.shape[0]:
            raise ValueError("Attention and memory masks must share a batch size")
        if tuple(insertion_positions.shape) != (attention_mask.shape[0],):
            raise ValueError("insertion_positions must have shape [batch]")

        raw_lengths = attention_mask.long().sum(dim=1)
        memory_lengths = memory_mask.long().sum(dim=1)
        if torch.any(insertion_positions < 0) or torch.any(
            insertion_positions > raw_lengths
        ):
            raise ValueError(
                "A memory prefix insertion position is outside raw history"
            )
        if include_delimiters:
            prefix_lengths = torch.where(
                memory_lengths > 0,
                memory_lengths + 2,
                memory_lengths,
            )
        else:
            prefix_lengths = memory_lengths
        packed_lengths = raw_lengths + prefix_lengths
        max_packed_length = int(packed_lengths.max().item())
        if max_packed_length > self.max_context_length:
            offending_index = int(torch.argmax(packed_lengths).item())
            raise ValueError(
                "Packed memory and raw history exceed the configured LLM context: "
                f"batch_index={offending_index}, "
                f"causal_answer_tokens={int(raw_lengths[offending_index].item())}, "
                f"visible_history_tokens={int(prefix_lengths[offending_index].item())}, "
                f"packed_tokens={max_packed_length}, "
                f"max_context_tokens={self.max_context_length}"
            )
        return PrefixPackPlan(
            raw_lengths=raw_lengths,
            memory_lengths=memory_lengths,
            insertion_positions=insertion_positions,
            packed_lengths=packed_lengths,
            max_packed_length=max_packed_length,
            include_delimiters=include_delimiters,
        )

    def pack_embeddings(
        self,
        raw_embeddings: torch.Tensor,
        memory_embeddings: torch.Tensor,
        memory_mask: torch.Tensor,
        plan: PrefixPackPlan,
    ) -> torch.Tensor:
        if raw_embeddings.ndim != 3 or memory_embeddings.ndim != 3:
            raise ValueError("Raw and memory embeddings must be three-dimensional")
        batch_size = raw_embeddings.shape[0]
        output = raw_embeddings.new_zeros(
            batch_size, plan.max_packed_length, self.hidden_size
        )
        for batch_index in range(batch_size):
            raw_length = int(plan.raw_lengths[batch_index].item())
            memory_length = int(plan.memory_lengths[batch_index].item())
            insert_at = int(plan.insertion_positions[batch_index].item())
            raw = raw_embeddings[batch_index, :raw_length]
            if memory_length == 0:
                output[batch_index, :raw_length] = raw
                continue
            memory = memory_embeddings[batch_index][memory_mask[batch_index]]
            if plan.include_delimiters:
                pieces = (
                    raw[:insert_at],
                    self.memory_start[None].to(raw.dtype),
                    memory.to(raw.dtype),
                    self.memory_end[None].to(raw.dtype),
                    raw[insert_at:],
                )
            else:
                pieces = (
                    raw[:insert_at],
                    memory.to(raw.dtype),
                    raw[insert_at:],
                )
            packed = torch.cat(pieces, dim=0)
            output[batch_index, : packed.shape[0]] = packed
        return output

    def pack_field(
        self,
        field: torch.Tensor,
        plan: PrefixPackPlan,
        prefix_value: Union[int, float, bool],
        padding_value: Union[int, float, bool],
    ) -> torch.Tensor:
        if field.ndim < 2:
            raise ValueError(
                "A packed sequence field must have at least two dimensions"
            )
        output_shape = (
            field.shape[0],
            plan.max_packed_length,
            *field.shape[2:],
        )
        output = torch.full(
            output_shape,
            prefix_value if plan.max_packed_length == 0 else padding_value,
            dtype=field.dtype,
            device=field.device,
        )
        for batch_index in range(field.shape[0]):
            raw_length = int(plan.raw_lengths[batch_index].item())
            prefix_length = int(plan.prefix_lengths[batch_index].item())
            insert_at = int(plan.insertion_positions[batch_index].item())
            output[batch_index, :insert_at] = field[batch_index, :insert_at]
            if prefix_length:
                output[batch_index, insert_at : insert_at + prefix_length] = (
                    prefix_value
                )
            tail_start = insert_at + prefix_length
            output[batch_index, tail_start : tail_start + raw_length - insert_at] = (
                field[batch_index, insert_at:raw_length]
            )
        return output

    def shift_positions(
        self,
        positions: torch.Tensor,
        plan: PrefixPackPlan,
    ) -> torch.Tensor:
        shifted = positions.clone()
        for batch_index in range(positions.shape[0]):
            insert_at = plan.insertion_positions[batch_index]
            prefix_length = plan.prefix_lengths[batch_index]
            shifted[batch_index] = torch.where(
                positions[batch_index] >= insert_at,
                positions[batch_index] + prefix_length,
                positions[batch_index],
            )
        return shifted

"""Structure embeddings for modality, role, and coarse turn order."""

from __future__ import annotations

import torch
from torch import nn


class StructuredMemoryInput(nn.Module):
    def __init__(self, hidden_size: int, turn_buckets: int) -> None:
        super().__init__()
        self.turn_buckets = turn_buckets
        self.modality_embedding = nn.Embedding(4, hidden_size)
        self.role_embedding = nn.Embedding(3, hidden_size)
        self.turn_embedding = nn.Embedding(turn_buckets, hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in (
            self.modality_embedding,
            self.role_embedding,
            self.turn_embedding,
        ):
            nn.init.normal_(embedding.weight, mean=0.0, std=0.02)

    def forward(
        self,
        content_embeddings: torch.Tensor,
        modality_ids: torch.Tensor,
        role_ids: torch.Tensor,
        turn_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        turn_ids = torch.remainder(turn_ids.clamp_min(0), self.turn_buckets)
        structured = (
            content_embeddings
            + self.modality_embedding(modality_ids)
            + self.role_embedding(role_ids)
            + self.turn_embedding(turn_ids)
        )
        return structured * valid_mask.unsqueeze(-1).to(structured.dtype)

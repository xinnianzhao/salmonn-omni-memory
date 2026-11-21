"""Order-preserving fixed-budget token memory."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F


def similarity_keep_indices(
    embeddings: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [sequence, hidden]")
    length = embeddings.shape[0]
    if length <= budget:
        return torch.arange(length, device=embeddings.device)
    if budget <= 0:
        return torch.zeros(0, dtype=torch.long, device=embeddings.device)

    normalized = F.normalize(embeddings.float(), p=2, dim=-1, eps=1.0e-8)
    adjacent_similarity = (normalized[:-1] * normalized[1:]).sum(dim=-1)
    discard_count = length - budget
    discard_successors = adjacent_similarity.topk(discard_count).indices + 1
    keep_mask = torch.ones(length, dtype=torch.bool, device=embeddings.device)
    keep_mask[discard_successors] = False
    return torch.nonzero(keep_mask, as_tuple=False).flatten()


def similarity_discard_one(
    embeddings: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    return embeddings[similarity_keep_indices(embeddings, budget)]


def uniform_keep_indices(indices: torch.Tensor, budget: int) -> torch.Tensor:
    """Keep a temporally uniform, order-preserving subset of existing indices."""

    if indices.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    length = indices.numel()
    if length <= budget:
        return indices
    if budget <= 0:
        return indices.new_zeros((0,))
    if budget == 1:
        return indices[:1]
    positions = torch.div(
        torch.arange(budget, device=indices.device) * (length - 1),
        budget - 1,
        rounding_mode="floor",
    )
    return indices[positions]


def protected_similarity_keep_indices(
    embeddings: torch.Tensor,
    modality_ids: torch.Tensor,
    budget: int,
    protected_modality_budgets: Mapping[int, int],
) -> torch.Tensor:
    """Apply the original similarity rule while protecting minimum modality slots."""

    if modality_ids.shape != (embeddings.shape[0],):
        raise ValueError("modality_ids must align with embeddings")
    if embeddings.shape[0] <= budget:
        return torch.arange(embeddings.shape[0], device=embeddings.device)
    if budget <= 0:
        return torch.zeros(0, dtype=torch.long, device=embeddings.device)
    protected_parts = []
    protected_mask = torch.zeros(
        embeddings.shape[0], dtype=torch.bool, device=embeddings.device
    )
    for modality, modality_budget in sorted(protected_modality_budgets.items()):
        if modality_budget < 0:
            raise ValueError("Protected modality budgets must be non-negative")
        candidates = torch.nonzero(
            modality_ids == int(modality), as_tuple=False
        ).flatten()
        selected = uniform_keep_indices(candidates, min(modality_budget, budget))
        if selected.numel():
            protected_parts.append(selected)
            protected_mask[selected] = True
    protected = (
        torch.cat(protected_parts)
        if protected_parts
        else torch.zeros(0, dtype=torch.long, device=embeddings.device)
    )
    if protected.numel() > budget:
        protected = uniform_keep_indices(torch.sort(protected).values, budget)
        protected_mask.zero_()
        protected_mask[protected] = True

    normalized = F.normalize(embeddings.float(), p=2, dim=-1, eps=1.0e-8)
    adjacent_similarity = (normalized[:-1] * normalized[1:]).sum(dim=-1)
    redundancy_scores = torch.cat(
        (
            adjacent_similarity.new_full((1,), float("-inf")),
            adjacent_similarity,
        )
    )
    eligible = torch.nonzero(~protected_mask, as_tuple=False).flatten()
    discard_count = embeddings.shape[0] - budget
    discard_scores = redundancy_scores[eligible]
    discard = eligible[discard_scores.topk(discard_count).indices]
    keep_mask = torch.ones(
        embeddings.shape[0], dtype=torch.bool, device=embeddings.device
    )
    keep_mask[discard] = False
    return torch.nonzero(keep_mask, as_tuple=False).flatten()


def update_memory_pool_with_metadata(
    old_embeddings: torch.Tensor,
    old_mask: torch.Tensor,
    old_metadata: Mapping[str, torch.Tensor],
    incoming_embeddings: torch.Tensor,
    incoming_mask: torch.Tensor,
    incoming_metadata: Mapping[str, torch.Tensor],
    budget: int,
    protected_modality_budgets: Optional[Mapping[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Update an embedding pool while applying identical selections to metadata."""

    if old_embeddings.shape[0] != incoming_embeddings.shape[0]:
        raise ValueError("Old and incoming memory must have the same batch size")
    if set(old_metadata) != set(incoming_metadata):
        raise ValueError("Old and incoming pool metadata must have identical fields")

    batch_size = incoming_embeddings.shape[0]
    selected_embeddings = []
    selected_metadata: Dict[str, list[torch.Tensor]] = {
        name: [] for name in old_metadata
    }
    for batch_index in range(batch_size):
        old_valid = old_embeddings[batch_index][old_mask[batch_index]]
        incoming_valid = incoming_embeddings[batch_index][incoming_mask[batch_index]]
        candidates = torch.cat((old_valid, incoming_valid), dim=0)
        if protected_modality_budgets:
            if "modality_ids" not in old_metadata:
                raise KeyError(
                    "Protected modality budgets require modality_ids metadata"
                )
            candidate_modalities = torch.cat(
                (
                    old_metadata["modality_ids"][batch_index][old_mask[batch_index]],
                    incoming_metadata["modality_ids"][batch_index][
                        incoming_mask[batch_index]
                    ],
                ),
                dim=0,
            )
            keep = protected_similarity_keep_indices(
                candidates,
                candidate_modalities,
                budget,
                protected_modality_budgets,
            )
        else:
            keep = similarity_keep_indices(candidates, budget)
        selected_embeddings.append(candidates[keep])
        for name in old_metadata:
            old_values = old_metadata[name][batch_index][old_mask[batch_index]]
            incoming_values = incoming_metadata[name][batch_index][
                incoming_mask[batch_index]
            ]
            selected_metadata[name].append(
                torch.cat((old_values, incoming_values), dim=0)[keep]
            )

    max_length = max((item.shape[0] for item in selected_embeddings), default=0)
    hidden_size = incoming_embeddings.shape[-1]
    output = incoming_embeddings.new_zeros(batch_size, max_length, hidden_size)
    output_mask = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.bool,
        device=incoming_embeddings.device,
    )
    metadata_output = {
        name: values[0].new_full(
            (batch_size, max_length),
            -1,
        )
        if values
        else incoming_metadata[name].new_full((batch_size, max_length), -1)
        for name, values in selected_metadata.items()
    }
    for batch_index, item in enumerate(selected_embeddings):
        length = item.shape[0]
        output[batch_index, :length] = item
        output_mask[batch_index, :length] = True
        for name, values in selected_metadata.items():
            metadata_output[name][batch_index, :length] = values[batch_index]
    return output, output_mask, metadata_output


def update_memory_pool(
    old_embeddings: torch.Tensor,
    old_mask: torch.Tensor,
    incoming_embeddings: torch.Tensor,
    incoming_mask: torch.Tensor,
    budget: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    old_order = torch.arange(
        old_embeddings.shape[1],
        device=old_embeddings.device,
    )[None].expand(old_embeddings.shape[0], -1)
    incoming_order = (
        torch.arange(
            incoming_embeddings.shape[1],
            device=incoming_embeddings.device,
        )[None].expand(incoming_embeddings.shape[0], -1)
        + old_embeddings.shape[1]
    )
    output, mask, _ = update_memory_pool_with_metadata(
        old_embeddings,
        old_mask,
        {"order": old_order},
        incoming_embeddings,
        incoming_mask,
        {"order": incoming_order},
        budget,
    )
    return output, mask

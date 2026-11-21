"""Bounded historical denoising replay; never a second LLM prefix.

Each conversation has four buckets: recent/history x audio/text. Only tokens
evicted from a recent FIFO enter its historical reservoir. Embeddings are compact
detached copies, not views retaining a full timeline. RNG belongs to the session.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Tuple

import torch

from ..config import MemoryConfig


@dataclass(frozen=True)
class ReplayRow:
    recent: Tuple[torch.Tensor, torch.Tensor]
    history: Tuple[torch.Tensor, torch.Tensor]
    seen: Tuple[int, int]
    rng_state: tuple


@dataclass(frozen=True)
class HistoryReplayState:
    rows: Tuple[ReplayRow, ...]


@dataclass(frozen=True)
class HistoryReplayBatch:
    embeddings: torch.Tensor
    valid_mask: torch.Tensor
    modality_ids: torch.Tensor
    keep_features: torch.Tensor  # [batch, head, replay-token, head-dim]


def initial_replay_state(
    batch_size: int,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> HistoryReplayState:
    rows = []
    for _ in range(batch_size):
        empty = tuple(
            torch.empty(0, hidden_size, device=device, dtype=dtype) for _ in range(4)
        )
        # Separate streams, with the same reproducible schedule on each reset;
        # independent of batch layout, rank, query, and eventual episode length.
        rows.append(
            ReplayRow(empty[:2], empty[2:], (0, 0), random.Random(seed).getstate())
        )
    return HistoryReplayState(tuple(rows))


def sample_history(
    state: HistoryReplayState, config: MemoryConfig, active_rows: torch.Tensor
) -> tuple[HistoryReplayBatch, HistoryReplayState]:
    example = state.rows[0].recent[0]
    batch_size, count = len(state.rows), config.history_replay_sample_tokens
    heads, dim = config.num_heads, example.shape[-1] // config.num_heads
    per_bucket = count // 4
    embeddings = example.new_zeros(batch_size, count, example.shape[-1])
    valid = torch.zeros(batch_size, count, dtype=torch.bool, device=example.device)
    modalities = torch.zeros(batch_size, count, dtype=torch.long, device=example.device)
    keep = torch.ones(
        batch_size, heads, count, dim, dtype=torch.bool, device=example.device
    )
    rows = []
    for b, (row, active) in enumerate(
        zip(state.rows, active_rows.detach().cpu().tolist())
    ):
        rng = random.Random()
        rng.setstate(row.rng_state)
        if active:
            for bucket_id, bucket in enumerate((*row.recent, *row.history)):
                n = min(per_bucket, bucket.shape[0])
                if not n:
                    continue
                indices = torch.tensor(
                    rng.sample(range(bucket.shape[0]), n), device=example.device
                )
                start = bucket_id * per_bucket
                embeddings[b, start : start + n] = bucket.index_select(0, indices)
                valid[b, start : start + n] = True
                modalities[b, start : start + per_bucket] = bucket_id % 2
                dropped = int(dim * config.history_replay_mask_ratio)
                if dropped:
                    generator = torch.Generator(device=example.device)
                    generator.manual_seed(rng.getrandbits(63))
                    scores = torch.rand(
                        heads, n, dim, device=example.device, generator=generator
                    )
                    indices = scores.topk(dropped, dim=-1).indices
                    keep[b, :, start : start + n].scatter_(-1, indices, False)
        rows.append(ReplayRow(row.recent, row.history, row.seen, rng.getstate()))
    return HistoryReplayBatch(embeddings, valid, modalities, keep), HistoryReplayState(
        tuple(rows)
    )


def insert_history(
    state: HistoryReplayState,
    embeddings: torch.Tensor,
    valid_mask: torch.Tensor,
    modality_ids: torch.Tensor,
    config: MemoryConfig,
) -> HistoryReplayState:
    """Insert AFTER the current inner update; replay cannot see X_t early."""
    capacity = config.history_replay_tokens // 4
    rows = []
    for b, row in enumerate(state.rows):
        rng = random.Random()
        rng.setstate(row.rng_state)
        recent, history, seen_counts = [], [], []
        for modality in (0, 1):
            new = embeddings[b][valid_mask[b] & (modality_ids[b] == modality)].detach()
            combined = torch.cat((row.recent[modality], new), dim=0)
            overflow = max(0, combined.shape[0] - capacity)
            recent.append(combined[overflow:].clone())
            old = row.history[modality]
            seen = row.seen[modality]
            if overflow:
                # Algorithm R on evicted tokens. Fresh storage avoids mutating
                # data used by earlier differentiable reads in this episode.
                candidates = torch.cat((old, combined[:overflow]), dim=0)
                slots = list(range(old.shape[0]))
                for i in range(overflow):
                    seen += 1
                    if len(slots) < capacity:
                        slots.append(old.shape[0] + i)
                    else:
                        slot = rng.randrange(seen)
                        if slot < capacity:
                            slots[slot] = old.shape[0] + i
                indices = torch.tensor(
                    slots, dtype=torch.long, device=embeddings.device
                )
                old = candidates.index_select(0, indices)
            history.append(old)
            seen_counts.append(seen)
        rows.append(
            ReplayRow(tuple(recent), tuple(history), tuple(seen_counts), rng.getstate())
        )
    return HistoryReplayState(tuple(rows))

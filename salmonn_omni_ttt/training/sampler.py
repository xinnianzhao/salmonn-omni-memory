"""Samplers that keep dynamic TTT update graphs aligned across data-parallel ranks."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import random
from typing import Any, Iterator, Mapping, Optional, Sequence

from torch.utils.data import Sampler

from ..runtime.session import simulate_timeline_allocation


def allocator_source_fingerprint() -> str:
    """Counts are valid for the allocator/layout implementation, not a v4 tag.

    A padding/visibility correction can change update depth without changing
    total positions or the named policy. Stale depths must never group DDP ranks.
    """
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in ('runtime/session.py', 'data/timeline_stream.py'):
        digest.update(relative.encode())
        digest.update((root/relative).read_bytes())
    return digest.hexdigest()


class TimelineReplayGroupedSampler(Sampler[int]):
    """Group each global micro-batch by the number of causal TTT updates.

    Accelerate assigns consecutive local batches from one shared sampler to
    data-parallel ranks. Padding each block-count bucket to a complete global
    micro-batch therefore guarantees that every rank executes the same number
    of recurrent TTT updates at a given step. Complete gradient-accumulation
    groups also prevent epoch-based Trainer step planning from dropping the
    final micro-batch when the bucket-padded epoch has a partial accumulation
    group.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        minibatch_tokens: int,
        per_device_batch_size: int,
        world_size: int,
        seed: int,
        gradient_accumulation_steps: int = 1,
        raw_history_tokens: Optional[int] = None,
        handoff_history_tokens: Optional[int] = None,
        compression_step_tokens: Optional[int] = None,
        commit_policy: str = "fixed_write",
        write_kind_ids: Sequence[int] = (0, 1, 2),
    ) -> None:
        if minibatch_tokens <= 0:
            raise ValueError("minibatch_tokens must be positive")
        if per_device_batch_size <= 0 or world_size <= 0:
            raise ValueError("batch size and world size must be positive")
        if gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        records = getattr(dataset, "records", None)
        if not isinstance(records, Mapping):
            raise TypeError("TimelineReplayGroupedSampler requires timeline records")
        self.dataset_size = len(dataset)
        self.minibatch_tokens = int(minibatch_tokens)
        self.global_batch_size = int(per_device_batch_size * world_size)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.seed = int(seed)
        self.raw_history_tokens = (
            None
            if raw_history_tokens is None
            else int(raw_history_tokens)
        )
        self.handoff_history_tokens = (
            None
            if handoff_history_tokens is None
            else int(handoff_history_tokens)
        )
        self.compression_step_tokens = (
            None
            if compression_step_tokens is None
            else int(compression_step_tokens)
        )
        allocator_values = (
            self.raw_history_tokens,
            self.handoff_history_tokens,
            self.compression_step_tokens,
        )
        if any(value is None for value in allocator_values) and not all(
            value is None for value in allocator_values
        ):
            raise ValueError(
                "raw_history_tokens, handoff_history_tokens, and "
                "compression_step_tokens must be provided together"
            )
        if commit_policy not in {"fixed_write", "handoff_full"}:
            raise ValueError("Unknown commit_policy")
        self.commit_policy = commit_policy
        self.write_kind_ids = frozenset(int(value) for value in write_kind_ids)
        if not self.write_kind_ids:
            raise ValueError("write_kind_ids cannot be empty")
        self.epoch = 0
        self.allocator_source_sha256 = allocator_source_fingerprint()
        self.block_counts = {
            index: self._block_count(dataset, index, records.get(index))
            for index in range(self.dataset_size)
        }
        bucket_sizes: dict[int, int] = defaultdict(int)
        for block_count in self.block_counts.values():
            bucket_sizes[block_count] += 1
        self.bucket_sizes = dict(sorted(bucket_sizes.items()))
        bucket_padded_size = sum(
            math.ceil(size / self.global_batch_size) * self.global_batch_size
            for size in self.bucket_sizes.values()
        )
        # HISTORY REPLAY: pad whole global micro-batches, never individual
        # rank-local samples, so all ranks retain identical recurrent depth.
        global_update_size = self.global_batch_size * self.gradient_accumulation_steps
        self.padded_size = (
            math.ceil(bucket_padded_size / global_update_size) * global_update_size
        )

    def _block_count(
        self,
        dataset: Any,
        index: int,
        record: Mapping[str, Any] | None,
    ) -> int:
        if record is None:
            return 0
        if (
            self.raw_history_tokens is None
            or (
                record.get("allocator_version")
                == "fixed_windows_v4_commit_policy"
                and record.get("allocator_source_sha256") == self.allocator_source_sha256
                and int(record.get("raw_history_tokens", -1))
                == self.raw_history_tokens
                and int(record.get("handoff_history_tokens", -1))
                == self.handoff_history_tokens
                and int(record.get("compression_step_tokens", -1))
                == self.compression_step_tokens
                and int(record.get("ttt_minibatch_tokens", -1))
                == self.minibatch_tokens
                and record.get("commit_policy") == self.commit_policy
            )
        ):
            write_tokens = int(record.get("evicted_write_tokens", 0))
            update_count = (
                write_tokens // self.minibatch_tokens
                if self.raw_history_tokens is None
                else int(record.get("ttt_updates", -1))
            )
            if update_count < 0:
                raise ValueError("Current allocator manifests require ttt_updates")
        else:
            loader = getattr(dataset, "load_timeline_kinds_for_index", None)
            if loader is None:
                raise ValueError(
                    "Allocator counts have no matching source fingerprint and "
                    "the dataset cannot load token kinds for safe reindexing"
                )
            token_kinds, valid_mask = loader(index)
            kinds = token_kinds[valid_mask]
            allocation = simulate_timeline_allocation(
                kinds.tolist(),
                raw_history_tokens=self.raw_history_tokens,
                handoff_history_tokens=self.handoff_history_tokens,
                minibatch_tokens=self.minibatch_tokens,
                compression_step_tokens=self.compression_step_tokens,
                commit_policy=self.commit_policy,
                write_kind_ids=self.write_kind_ids,
            )
            write_tokens = allocation.moved_write_tokens
            update_count = allocation.ttt_updates
        if write_tokens < 0:
            raise ValueError("write_tokens cannot be negative")
        return update_count

    @staticmethod
    def _repeat_to_length(values: list[int], target: int) -> list[int]:
        if not values:
            raise ValueError("Cannot pad an empty sampler bucket")
        repeated = list(values)
        while len(repeated) < target:
            remaining = target - len(repeated)
            repeated.extend(values[:remaining])
        return repeated

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        buckets: dict[int, list[int]] = defaultdict(list)
        for index, block_count in self.block_counts.items():
            buckets[block_count].append(index)

        global_batches: list[list[int]] = []
        for block_count in sorted(buckets):
            indices = buckets[block_count]
            rng.shuffle(indices)
            padded_length = (
                math.ceil(len(indices) / self.global_batch_size)
                * self.global_batch_size
            )
            padded = self._repeat_to_length(indices, padded_length)
            global_batches.extend(
                padded[start : start + self.global_batch_size]
                for start in range(0, padded_length, self.global_batch_size)
            )
        rng.shuffle(global_batches)
        target_batches = self.padded_size // self.global_batch_size
        if global_batches:
            original_batches = tuple(global_batches)
            while len(global_batches) < target_batches:
                remaining = target_batches - len(global_batches)
                global_batches.extend(original_batches[:remaining])
        return iter(index for batch in global_batches for index in batch)

    def __len__(self) -> int:
        return self.padded_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

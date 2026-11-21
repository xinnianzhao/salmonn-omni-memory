"""LLM KV lifecycle driven by versioned visible-prefix changes.

This controller is intentionally absent from the training forward. Evaluation
and a future demo attach a prefill callback to ``DuplexMemorySession``; the
callback receives an immutable causal snapshot and rebuilds the cache before
the next autoregressive token is decoded. Normal versions are memory commits;
an all-non-write hard-limit compaction also versions the visible prefix.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .session import HistorySnapshot


PrefillCallback = Callable[[HistorySnapshot], Any]


class MemoryRefreshKVController:
    """Invalidate and synchronously refill KV once per memory version."""

    def __init__(self, prefill: PrefillCallback, *, enabled: bool = True) -> None:
        self.prefill = prefill
        self.enabled = enabled
        self.cache: Optional[Any] = None
        self.cached_memory_version = -1
        self.rebuild_count = 0

    def reset(self) -> None:
        self.cache = None
        self.cached_memory_version = -1
        self.rebuild_count = 0

    def on_memory_refresh(self, snapshot: HistorySnapshot) -> None:
        if snapshot.memory_version <= self.cached_memory_version:
            raise ValueError("Memory versions must increase before a KV rebuild")
        self.cache = None
        if not self.enabled:
            self.cached_memory_version = snapshot.memory_version
            return
        self.cache = self.prefill(snapshot)
        self.cached_memory_version = snapshot.memory_version
        self.rebuild_count += 1

    def prefill_current(self, snapshot: HistorySnapshot) -> Any:
        """Build the initial cache (memory version zero included) on demand."""

        if not self.enabled:
            return None
        if snapshot.memory_version < self.cached_memory_version:
            raise ValueError("Cannot prefill an older memory version")
        if (
            snapshot.memory_version == self.cached_memory_version
            and self.cache is not None
        ):
            return self.cache
        self.cache = self.prefill(snapshot)
        self.cached_memory_version = snapshot.memory_version
        self.rebuild_count += 1
        return self.cache

    def replace_after_decode(self, snapshot: HistorySnapshot, cache: Any) -> None:
        """Install the extended autoregressive cache for the same prefix version."""

        if not self.enabled:
            return
        if snapshot.memory_version != self.cached_memory_version:
            raise RuntimeError("Cannot extend a stale LLM KV cache")
        if cache is None:
            raise ValueError("Autoregressive decode did not return past_key_values")
        self.cache = cache

    def require_current(self, snapshot: HistorySnapshot) -> Any:
        """Return a cache only when it was built for the visible memory prefix."""

        if not self.enabled:
            return None
        if self.cached_memory_version != snapshot.memory_version:
            raise RuntimeError("LLM KV cache is stale for the current memory prefix")
        if self.cache is None:
            raise RuntimeError("LLM KV cache was not produced by the prefill callback")
        return self.cache

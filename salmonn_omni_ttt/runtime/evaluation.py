"""Evaluation/demo bridge from causal SALMONN positions to LLM KV refreshes.

The input stream contract follows ``salmonn-omni-dev/evaluate_hf.py``: callers
append newly available semantic positions and decode incrementally. The memory
refresh contract follows video-SALMONN-S: fast weights scan chronological
minibatches while an outer memory step changes the explicit prefix. A versioned
prefix change (content commit, window-boundary padded commit, or non-write
compaction) invalidates and refills the LLM KV cache.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from ..data.serialization import TimelineEmbeddingBatch
from ..memory.types import UpdateMode
from .kv_cache import MemoryRefreshKVController
from .session import DuplexMemorySession, HistorySnapshot


PrefillInputs = Callable[[HistorySnapshot], Mapping[str, Any]]


def _past_key_values(output: Any) -> Any:
    if isinstance(output, Mapping):
        cache = output.get("past_key_values")
    else:
        cache = getattr(output, "past_key_values", None)
    if cache is None:
        raise ValueError("The LLM prefill/decode output has no past_key_values")
    return cache


class CausalEvaluationRuntime:
    """Own one online conversation's allocator, fast weights, and LLM cache.

    ``prefill_inputs`` supplies only the current non-history model fields
    (query token IDs, audio features, masks, and so on). Historical embeddings
    always come from the session snapshot, preventing a second raw/old split.
    Training does not instantiate this class; it replays the same session and
    performs one final cache-free forward instead.
    """

    def __init__(
        self,
        adapter: Any,
        prefill_inputs: PrefillInputs,
        *,
        rebuild_kv: bool = True,
    ) -> None:
        manager = getattr(adapter, "memory_manager", None)
        if manager is None:
            raise ValueError("Causal TTT evaluation requires a TTT memory manager")
        self.adapter = adapter
        self.prefill_inputs = prefill_inputs
        self.last_prefill_output: Any = None
        self.controller = MemoryRefreshKVController(
            self._rebuild,
            enabled=rebuild_kv,
        )
        self.session = DuplexMemorySession(
            manager,
            adapter.experiment_config.data.raw_history_tokens,
            adapter.experiment_config.data.handoff_history_tokens,
            mode=UpdateMode.DETACHED,
            retain_state_tokens=adapter.retain_state_tokens,
            on_memory_refresh=self.controller.on_memory_refresh,
        )

    def reset(self) -> None:
        self.session.reset()
        self.controller.reset()
        self.last_prefill_output = None

    def warmup(self, **kwargs):
        """Prepare a resident model before accepting a real conversation.

        A separate dummy session covers the expensive branches; resetting this
        runtime later does not undo prepared kernels or rerun startup warmup.
        """
        if self.session.consumed_through_order != -1:
            raise RuntimeError('Warm up before appending real history')
        from .warmup import warmup_inference
        return warmup_inference(self.adapter, **kwargs)

    def _visible_history(
        self, snapshot: HistorySnapshot
    ) -> tuple[Any, Any]:
        return self.adapter.compose_visible_prefix(
            snapshot.memory_embeddings,
            snapshot.memory_mask,
            snapshot.handoff.embeddings,
            snapshot.handoff.valid_mask,
            snapshot.raw.embeddings,
            snapshot.raw.valid_mask,
        )

    def _rebuild(self, snapshot: HistorySnapshot) -> Any:
        visible_embeddings, visible_mask = self._visible_history(snapshot)
        kwargs = dict(self.prefill_inputs(snapshot))
        self.last_prefill_output = self.adapter.runtime_prefill(
            visible_embeddings,
            visible_mask,
            **kwargs,
        )
        return _past_key_values(self.last_prefill_output)

    def append_stream(self, timeline: TimelineEmbeddingBatch) -> HistorySnapshot:
        """Append only newly emitted SALMONN positions in chronological order."""

        return self.session.append_stream(timeline)

    def prefill_current(self) -> Any:
        """Create the version-zero cache or recover after an explicit reset."""

        return self.controller.prefill_current(self.session.snapshot())

    def decode_next(self, **kwargs: Any) -> Any:
        """Decode new IDs/embeddings and advance KV without duplicating history."""

        snapshot = self.session.snapshot()
        cache = self.controller.require_current(snapshot)
        if kwargs.get("past_key_values") is not None:
            raise ValueError("CausalEvaluationRuntime owns past_key_values")
        output = self.adapter.runtime_decode(past_key_values=cache, **kwargs)
        self.controller.replace_after_decode(snapshot, _past_key_values(output))
        return output

"""One canonical history-plus-query timeline sidecar dataset.

Unlike the retired memory sidecar, this loader never accepts ``max_turn_id`` or
an old/raw split. Every record ends at the current query; the gold answer is
never present. The runtime allocator owns all eviction decisions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

from safetensors import safe_open
import torch
from torch.utils.data import Dataset


class TimelineSidecarDataset(Dataset):
    def __init__(
        self,
        upstream_dataset: Dataset,
        manifest_path: str,
        *,
        audio_chunk_seconds: float = 30.0,
    ) -> None:
        self.upstream_dataset = upstream_dataset
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.manifest_root = self.manifest_path.parent
        self.audio_chunk_seconds = audio_chunk_seconds
        self.records = self._read_manifest(self.manifest_path)

    @staticmethod
    def _read_manifest(path: Path) -> Dict[int, Mapping[str, Any]]:
        records: Dict[int, Mapping[str, Any]] = {}
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "index" not in record or "timeline_path" not in record:
                    raise ValueError(
                        "Timeline line %d requires index and timeline_path"
                        % line_number
                    )
                if record.get("timeline_scope") != "history_and_query":
                    raise ValueError(
                        "Timeline manifests require timeline_scope="
                        "'history_and_query'"
                    )
                if record.get("upstream_sample_scope") != "causal_answer_only":
                    raise ValueError(
                        "Timeline manifests require upstream_sample_scope="
                        "'causal_answer_only'"
                    )
                query_start = record.get("query_start_position")
                if not isinstance(query_start, int) or query_start < 0:
                    raise ValueError(
                        "Timeline manifests require a non-negative "
                        "query_start_position"
                    )
                forbidden = {
                    "max_turn_id",
                    "prefix_insert_position",
                    "old_turns",
                }.intersection(record)
                if forbidden:
                    raise ValueError(
                        "Timeline manifests cannot contain pre-split fields: %s"
                        % ", ".join(sorted(forbidden))
                    )
                index = int(record["index"])
                if index in records:
                    raise ValueError("Duplicate timeline index: %d" % index)
                records[index] = record
        return records

    def __len__(self) -> int:
        return len(self.upstream_dataset)

    def _source_row(self, index: int) -> Mapping[str, Any]:
        """Read causal metadata from the original JSON row.

        SALMONN-Omni consumes arbitrary JSON metadata while tensorizing a row
        and does not return it from ``__getitem__``. Timeline ownership must
        therefore be checked against ``dataset.data`` rather than the
        tensorized model sample.
        """

        rows = getattr(self.upstream_dataset, "data", None)
        if not isinstance(rows, list) or not 0 <= index < len(rows):
            raise TypeError("Timeline replay requires upstream dataset source rows")
        row = rows[index]
        if not isinstance(row, Mapping):
            raise TypeError("The upstream training row must be a mapping")
        return row

    def _validate_causal_answer_only(self, index: int) -> None:
        """Reject rows that are not one query/answer tensorization source."""

        row = self._source_row(index)
        metadata = row.get("metadata", {})
        if not isinstance(metadata, Mapping) or metadata.get("sample_scope") != (
            "causal_answer_only"
        ):
            raise ValueError(
                "The upstream row must be produced as causal_answer_only; "
                "history and query are owned by the timeline sidecar"
            )
        turns = row.get("text")
        if not isinstance(turns, list) or len(turns) != 1:
            raise ValueError(
                "A causal_answer_only upstream row must contain exactly one turn"
            )

    def _target_answer(self, index: int) -> str:
        row = self._source_row(index)
        metadata = row.get("metadata", {})
        if isinstance(metadata, Mapping):
            target = str(metadata.get("target_answer", "")).strip()
            if target:
                return target
        turns = row.get("text", [])
        if isinstance(turns, list) and turns and isinstance(turns[-1], Mapping):
            target = str(turns[-1].get("assistant", "")).strip()
            if target:
                return target
        raise ValueError("Timeline row %d has no target assistant answer" % index)

    def _load_timeline(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        path = self._timeline_path(record)
        if path.suffix == ".safetensors":
            tensor_prefix = str(record.get("tensor_prefix") or "").strip()
            if not tensor_prefix:
                raise ValueError("A safetensors timeline requires tensor_prefix")
            names = (
                "embeddings",
                "valid_mask",
                "token_kinds",
                "turn_ids",
                "segment_ids",
                "order_ids",
                "oracle_mask",
            )
            with safe_open(path, framework="pt", device="cpu") as stream:
                payload = {
                    name: stream.get_tensor(f"{tensor_prefix}.{name}")
                    for name in names
                    if f"{tensor_prefix}.{name}" in stream.keys()
                }
        else:
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, Mapping):
            raise TypeError("Timeline tensor file must contain a mapping")
        required = {
            "embeddings",
            "valid_mask",
            "token_kinds",
            "turn_ids",
            "segment_ids",
            "order_ids",
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise KeyError("Timeline sidecar is missing: %s" % ", ".join(missing))
        result = dict(payload)
        if "oracle_mask" not in result:
            result["oracle_mask"] = torch.zeros_like(
                torch.as_tensor(result["valid_mask"]), dtype=torch.bool
            )
        observed_chunk_seconds = float(
            record.get(
                "max_audio_chunk_seconds",
                result.get("max_audio_chunk_seconds", self.audio_chunk_seconds),
            )
        )
        if observed_chunk_seconds > self.audio_chunk_seconds:
            raise ValueError(
                "A timeline contains an encoder chunk longer than %.1f seconds"
                % self.audio_chunk_seconds
            )
        return result

    def _timeline_path(self, record: Mapping[str, Any]) -> Path:
        path = Path(str(record["timeline_path"]))
        if not path.is_absolute():
            path = self.manifest_root / path
        return path

    def load_timeline_kinds_for_index(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load only allocator metadata for grouped replay sampling."""

        record = self.records.get(index)
        if record is None:
            raise KeyError("No timeline sidecar exists for index %d" % index)
        path = self._timeline_path(record)
        if path.suffix == ".safetensors":
            tensor_prefix = str(record.get("tensor_prefix") or "").strip()
            if not tensor_prefix:
                raise ValueError("A safetensors timeline requires tensor_prefix")
            with safe_open(path, framework="pt", device="cpu") as stream:
                token_kinds = stream.get_tensor(f"{tensor_prefix}.token_kinds")
                valid_mask = stream.get_tensor(f"{tensor_prefix}.valid_mask")
        else:
            payload = torch.load(path, map_location="cpu")
            if not isinstance(payload, Mapping):
                raise TypeError("Timeline tensor file must contain a mapping")
            token_kinds = torch.as_tensor(payload["token_kinds"])
            valid_mask = torch.as_tensor(payload["valid_mask"])
        return token_kinds.long(), valid_mask.bool()

    def load_timeline_for_index(self, index: int) -> Dict[str, Any]:
        record = self.records.get(index)
        if record is None:
            raise KeyError("No timeline sidecar exists for index %d" % index)
        return self._load_timeline(record)

    def _query_start_position(self, index: int, timeline_length: int) -> int:
        record = self.records.get(index)
        if record is None:
            raise KeyError("No timeline sidecar exists for index %d" % index)
        position = int(record["query_start_position"])
        if not 0 <= position < timeline_length:
            raise ValueError(
                "Timeline row %d has query_start_position=%d outside [0,%d)"
                % (index, position, timeline_length)
            )
        return position

    @staticmethod
    def _slice_timeline(
        timeline: Mapping[str, Any], start: int, end: int
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for name, value in timeline.items():
            if torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] >= end:
                result[name] = value[start:end]
            else:
                result[name] = value
        return result

    def load_history_timeline_for_index(self, index: int) -> Dict[str, Any]:
        """Load only content strictly preceding this row's current query."""

        timeline = self.load_timeline_for_index(index)
        length = int(torch.as_tensor(timeline["valid_mask"]).shape[0])
        query_start = self._query_start_position(index, length)
        return self._slice_timeline(timeline, 0, query_start)

    def _load_query_suffix_for_index(self, index: int) -> Dict[str, Any]:
        timeline = self.load_timeline_for_index(index)
        length = int(torch.as_tensor(timeline["valid_mask"]).shape[0])
        query_start = self._query_start_position(index, length)
        query = self._slice_timeline(timeline, query_start, length)
        query["order_ids"] = torch.arange(length - query_start, dtype=torch.long)
        return query

    def load_query_timeline_for_index(self, index: int) -> Dict[str, Any]:
        """Load a standalone BOS-plus-query context without the gold answer."""

        query = self._load_query_suffix_for_index(index)
        record = self.records[index]
        if int(record["query_start_position"]) == 0:
            return query
        timeline = self.load_timeline_for_index(index)
        bos = self._slice_timeline(timeline, 0, 1)
        result: Dict[str, Any] = {}
        for name in (
            "embeddings",
            "valid_mask",
            "token_kinds",
            "turn_ids",
            "segment_ids",
            "oracle_mask",
        ):
            result[name] = torch.cat(
                (torch.as_tensor(bos[name]), torch.as_tensor(query[name])), dim=0
            )
        result["order_ids"] = torch.arange(
            result["valid_mask"].shape[0], dtype=torch.long
        )
        result["max_audio_chunk_seconds"] = float(
            query.get("max_audio_chunk_seconds", 0.0)
        )
        return result

    def compose_timeline_for_query(
        self,
        query_index: int,
        *,
        history_index: int | None,
    ) -> Dict[str, Any]:
        """Pair the current query with true, absent, or swapped history."""

        if history_index is None:
            return self.load_query_timeline_for_index(query_index)
        query = self._load_query_suffix_for_index(query_index)
        history = self.load_history_timeline_for_index(history_index)
        tensor_fields = (
            "embeddings",
            "valid_mask",
            "token_kinds",
            "turn_ids",
            "segment_ids",
            "oracle_mask",
        )
        result = {
            name: torch.cat(
                (torch.as_tensor(history[name]), torch.as_tensor(query[name])),
                dim=0,
            )
            for name in tensor_fields
        }
        result["order_ids"] = torch.arange(
            result["valid_mask"].shape[0], dtype=torch.long
        )
        result["max_audio_chunk_seconds"] = max(
            float(history.get("max_audio_chunk_seconds", 0.0)),
            float(query.get("max_audio_chunk_seconds", 0.0)),
        )
        return result

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self._validate_causal_answer_only(index)
        sample = dict(self.upstream_dataset[index])
        sample["timeline"] = self.load_timeline_for_index(index)
        sample["memory_target_answer"] = self._target_answer(index)
        return sample

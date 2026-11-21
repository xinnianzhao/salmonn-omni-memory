#!/usr/bin/env python3
"""Merge sharded causal timeline manifests and validate dataset alignment."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch

from salmonn_omni_ttt.data.serialization import TimelineTokenKind
from salmonn_omni_ttt.runtime.session import simulate_timeline_allocation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fragment-glob", required=True)
    parser.add_argument("--query-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-records", type=int, required=True)
    parser.add_argument("--raw-history-tokens", type=int, default=1024)
    parser.add_argument("--handoff-history-tokens", type=int, default=3072)
    parser.add_argument("--ttt-minibatch-tokens", type=int, default=256)
    parser.add_argument("--compression-step-tokens", type=int, default=512)
    parser.add_argument(
        "--commit-policy",
        choices=("fixed_write", "handoff_full"),
        default="fixed_write",
    )
    parser.add_argument("--retain-state-tokens", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_allocator_fields(record: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Read only token kinds/mask; never reload the large embedding tensor."""

    path = Path(str(record["timeline_path"]))
    if path.suffix == ".safetensors":
        prefix = str(record.get("tensor_prefix") or "").strip()
        if not prefix:
            raise ValueError("A safetensors timeline requires tensor_prefix")
        with safe_open(path, framework="pt", device="cpu") as stream:
            kinds = stream.get_tensor(f"{prefix}.token_kinds")
            valid = stream.get_tensor(f"{prefix}.valid_mask")
        return kinds.long(), valid.bool()
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Timeline payload is not a mapping: {path}")
    return (
        torch.as_tensor(payload["token_kinds"]).long(),
        torch.as_tensor(payload["valid_mask"]).bool(),
    )


def attach_allocator_accounting(record: dict[str, Any], args: argparse.Namespace) -> None:
    """Reindex completed legacy sidecars for the unified-tail allocator."""

    token_kinds, valid_mask = load_allocator_fields(record)
    write_kinds = {
        int(TimelineTokenKind.USER_AUDIO),
        int(TimelineTokenKind.ASSISTANT_TEXT),
        int(TimelineTokenKind.TURN_BOUNDARY),
    }
    if args.retain_state_tokens:
        write_kinds.add(int(TimelineTokenKind.DENSE_STATE))
    allocation = simulate_timeline_allocation(
        token_kinds[valid_mask].tolist(),
        raw_history_tokens=args.raw_history_tokens,
        handoff_history_tokens=args.handoff_history_tokens,
        minibatch_tokens=args.ttt_minibatch_tokens,
        compression_step_tokens=args.compression_step_tokens,
        commit_policy=args.commit_policy,
        write_kind_ids=write_kinds,
    )
    record.update(
        {
            "allocator_version": "fixed_windows_v4_commit_policy",
            "uncompressed_history_tokens": (
                args.raw_history_tokens + args.handoff_history_tokens
            ),
            "raw_history_tokens": args.raw_history_tokens,
            "handoff_history_tokens": args.handoff_history_tokens,
            "ttt_minibatch_tokens": args.ttt_minibatch_tokens,
            "compression_step_tokens": args.compression_step_tokens,
            "commit_policy": args.commit_policy,
            "evicted_write_tokens": allocation.moved_write_tokens,
            "committed_write_tokens": allocation.committed_write_tokens,
            "ttt_updates": allocation.ttt_updates,
            "compression_commits": allocation.compression_commits,
            "final_handoff_positions": allocation.handoff_positions,
            "final_raw_positions": allocation.raw_positions,
            "peak_handoff_positions": allocation.peak_handoff_positions,
            "handoff_boundary_commits": allocation.handoff_boundary_commits,
            "padded_ttt_minibatches": allocation.padded_ttt_minibatches,
            "padded_ttt_slots": allocation.padded_ttt_slots,
            "visibility_compactions": allocation.visibility_compactions,
        }
    )


def main() -> None:
    args = parse_args()
    fragments = [Path(value).resolve() for value in sorted(glob.glob(args.fragment_glob))]
    if not fragments:
        raise FileNotFoundError(f"No fragments match {args.fragment_glob}")
    with args.query_json.expanduser().resolve().open("r", encoding="utf-8") as stream:
        queries = json.load(stream)
    if not isinstance(queries, list) or len(queries) != args.expected_records:
        raise ValueError("Query JSON count does not match --expected-records")

    records: dict[int, dict[str, Any]] = {}
    for fragment in fragments:
        for source in read_jsonl(fragment):
            index = int(source["index"])
            if index in records:
                raise ValueError(f"Duplicate timeline index {index}")
            row = dict(source)
            timeline_path = Path(str(row["timeline_path"]))
            if not timeline_path.is_absolute():
                timeline_path = (fragment.parent / timeline_path).resolve()
            if not timeline_path.is_file() or timeline_path.stat().st_size <= 0:
                raise FileNotFoundError(f"Missing timeline payload {timeline_path}")
            row["timeline_path"] = str(timeline_path)
            if row.get("timeline_scope") != "history_and_query":
                raise ValueError(f"Index {index} has an invalid timeline scope")
            if row.get("upstream_sample_scope") != "causal_answer_only":
                raise ValueError(f"Index {index} has an invalid answer scope")
            if int(row.get("timeline_tokens", 0)) <= 4096:
                raise ValueError(f"Index {index} never exceeds the raw-history window")
            records[index] = row

    expected_indices = set(range(args.expected_records))
    if set(records) != expected_indices:
        missing = sorted(expected_indices.difference(records))
        extra = sorted(set(records).difference(expected_indices))
        raise ValueError(f"Timeline index mismatch: missing={missing[:8]} extra={extra[:8]}")

    output_rows = []
    for index, query in enumerate(queries):
        row = records[index]
        if str(row.get("id")) != str(query.get("id")):
            raise ValueError(f"ID mismatch at index {index}")
        attach_allocator_accounting(row, args)
        output_rows.append(row)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    summary = {
        "fragments": len(fragments),
        "records": len(output_rows),
        "timeline_tokens": sum(int(row["timeline_tokens"]) for row in output_rows),
        "evicted_write_tokens": sum(
            int(row["evicted_write_tokens"]) for row in output_rows
        ),
        "ttt_updates": sum(int(row["ttt_updates"]) for row in output_rows),
        "handoff_boundary_commits": sum(
            int(row["handoff_boundary_commits"]) for row in output_rows
        ),
        "padded_ttt_minibatches": sum(
            int(row["padded_ttt_minibatches"]) for row in output_rows
        ),
        "padded_ttt_slots": sum(
            int(row["padded_ttt_slots"]) for row in output_rows
        ),
        "visibility_compactions": sum(
            int(row["visibility_compactions"]) for row in output_rows
        ),
        "output": str(output),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

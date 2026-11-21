"""BASELINE: full conversation descriptors, without embedding sidecars/replay."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


def assistant_header_ids(tokenizer):
    """One shared answer boundary for teacher forcing and free generation."""
    return tokenizer("<|start_header_id|>assistant<|end_header_id|>\n\n",
                     add_special_tokens=False)["input_ids"]


def encode_full_context_prefix(episode, tokenizer, model, fbank, device, *, echo_ratio):
    """BASELINE: identical complete history+query encoding in train and rollout.

    Authoritative user WAVs already contain real overlap. The existing builder
    adds only the following assistant-only playback at the training echo gain.
    Pass neither the gold answer nor its WAV into this shared prefix path.
    """
    import torch
    from scripts.extract_timeline import materialize_conv_v2_timeline
    with torch.inference_mode():
        return materialize_conv_v2_timeline(
            episode["history"], episode["query"], tokenizer, model,
            model.model.model.embed_tokens, fbank, 0.08, device,
            include_dense_state=True, oracle_fallback="none",
            simple_mode_echo_ratio=float(echo_ratio))


class FullContextQADataset(Dataset):
    """Reuse the exact TTT QA split and repaired WAV paths, not its embeddings.

    The historical name ``old_turns`` means ALL history, not an eviction split.
    Keep overlap metadata and user recordings unchanged. Gold-answer WAV paths
    are removed here so no target audio can accidentally leak into the prefix.
    """

    def __init__(self, query_path: str, history_path: str, *, only_id: str | None = None):
        queries = json.loads(Path(query_path).read_text())
        histories = [json.loads(line) for line in Path(history_path).open() if line.strip()]
        query_by_id = {str(row["id"]): row for row in queries}
        history_by_id = {str(row["id"]): row for row in histories}
        if len(query_by_id) != len(queries) or len(history_by_id) != len(histories):
            raise ValueError("Duplicate episode IDs")
        if query_by_id.keys() != history_by_id.keys():
            raise ValueError("History/QA IDs differ; cannot silently drop episodes")
        self.episodes: list[dict[str, Any]] = []
        for query in queries:
            sample_id = str(query["id"])
            if only_id is not None and sample_id != only_id:
                continue
            history = history_by_id[sample_id]
            if len(query["text"]) != 1 or not history["old_turns"]:
                raise ValueError(f"{sample_id}: expected complete history and one final QA")
            final = query["text"][0]
            answer = str(final["assistant"]).strip()
            if not answer or query["metadata"]["target_answer"].strip() != answer:
                raise ValueError(f"{sample_id}: inconsistent answer supervision")
            for turn in history["old_turns"]:
                for key in ("user_path", "assistant_path", "assistant"):
                    if not str(turn.get(key, "")).strip():
                        raise ValueError(f"{sample_id}: incomplete history turn ({key})")
            # Keep only descriptive history, never oracle/evidence metadata.
            plan = {"id": sample_id, "old_turns": history["old_turns"],
                    "max_turn_id": history["max_turn_id"]}
            recent = {"id": sample_id, "text": [{"user": final["user"], "user_path": final["user_path"]}]}
            self.episodes.append({"id": sample_id, "history": plan, "query": recent, "answer": answer})
        if not self.episodes:
            raise ValueError(f"No episodes selected (only_id={only_id!r})")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        return self.episodes[index]


def full_context_collator(samples):
    # Waveforms are encoded by the frozen upstream encoder on the training GPU,
    # not in DataLoader subprocesses. There is no TTT buffer or memory prefix.
    if len(samples) != 1:
        raise ValueError("Full-context baseline currently uses microbatch 1")
    return {"episodes": samples}

"""Compose upstream answer sources with history-plus-query timelines."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch

from .objective import assistant_suffix_start, target_answer_token_mask


class DynamicAudioPaddingCollator:
    """Pad variable-duration upstream audio to the longest row in each batch."""

    AUDIO_FIELDS = ("env_fbank_features", "assist_fbank_features")

    def __init__(self, upstream_collator: Callable) -> None:
        self.upstream_collator = upstream_collator

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        copied = [dict(sample) for sample in samples]
        tensors = [
            sample.get(field)
            for sample in copied
            for field in self.AUDIO_FIELDS
            if sample.get(field) is not None
        ]
        if tensors:
            if any(not torch.is_tensor(tensor) or tensor.ndim < 2 for tensor in tensors):
                raise ValueError("Upstream audio features must have a frame dimension")
            max_frames = max(int(tensor.shape[1]) for tensor in tensors)
            for sample in copied:
                for field in self.AUDIO_FIELDS:
                    tensor = sample.get(field)
                    if tensor is None or tensor.shape[1] == max_frames:
                        continue
                    padded = tensor.new_zeros(
                        tensor.shape[0], max_frames, *tensor.shape[2:]
                    )
                    padded[:, : tensor.shape[1]] = tensor
                    sample[field] = padded
        return dict(self.upstream_collator(copied))


class TimelineAwareCollator:
    def __init__(
        self,
        upstream_collator: Callable,
        hidden_size: int,
        *,
        audio_chunk_seconds: float = 30.0,
        audio_feature_frames_per_second: float = 100.0,
        raw_audio_safety_seconds: float = 180.0,
        construction_slack_seconds: float = 35.0,
        allow_unbounded_audio: bool = False,
        tokenizer: Any = None,
    ) -> None:
        self.upstream_collator = upstream_collator
        self.hidden_size = hidden_size
        self.max_audio_chunk_frames = int(
            audio_chunk_seconds * audio_feature_frames_per_second
        )
        self.max_raw_audio_frames = int(
            (math.ceil(raw_audio_safety_seconds) + construction_slack_seconds)
            * audio_feature_frames_per_second
        )
        self.allow_unbounded_audio = allow_unbounded_audio
        self.tokenizer = tokenizer

    def _validate_audio_batches(self, batch: Mapping[str, Any]) -> None:
        if self.allow_unbounded_audio:
            return
        for name in ("env_fbank_feature_len", "assist_fbank_feature_len"):
            lengths = batch.get(name)
            if lengths is None or not torch.is_tensor(lengths) or lengths.numel() == 0:
                continue
            if int(lengths.max().item()) > self.max_raw_audio_frames:
                raise ValueError("%s exceeds the raw-audio safety limit" % name)

    @staticmethod
    def _normalize_timeline(timeline: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        required = (
            "embeddings",
            "valid_mask",
            "token_kinds",
            "turn_ids",
            "segment_ids",
            "order_ids",
        )
        missing = [key for key in required if key not in timeline]
        if missing:
            raise KeyError("Timeline sample is missing: %s" % ", ".join(missing))
        result = {key: torch.as_tensor(timeline[key]) for key in required}
        result["oracle_mask"] = torch.as_tensor(
            timeline.get("oracle_mask", torch.zeros_like(result["valid_mask"]))
        )
        result["valid_mask"] = result["valid_mask"].bool()
        result["oracle_mask"] = result["oracle_mask"].bool()
        for key in ("token_kinds", "turn_ids", "segment_ids", "order_ids"):
            result[key] = result[key].long()
        expected = result["embeddings"].shape[0]
        if result["embeddings"].ndim != 2:
            raise ValueError("Timeline embeddings must have shape [positions, hidden]")
        for key, value in result.items():
            if key != "embeddings" and value.shape != (expected,):
                raise ValueError("Timeline field '%s' has an invalid shape" % key)
        return result

    @staticmethod
    def _slice_sequence_field(
        field: torch.Tensor,
        starts: Sequence[int],
        lengths: Sequence[int],
        padding_value: float | int | bool,
    ) -> torch.Tensor:
        """Keep the causal assistant suffix of each padded sequence row."""

        if field.ndim != 2 or field.shape[0] != len(starts):
            raise ValueError("A causal sequence field must have shape [B,L]")
        suffix_lengths = [end - start for start, end in zip(starts, lengths)]
        if any(length <= 0 for length in suffix_lengths):
            raise ValueError("Every causal answer suffix must be non-empty")
        max_length = max(suffix_lengths)
        output = field.new_full((field.shape[0], max_length), padding_value)
        for batch_index, (start, end) in enumerate(zip(starts, lengths)):
            if not 0 <= start < end <= field.shape[1]:
                raise ValueError("A causal suffix boundary is outside its sequence")
            row = field[batch_index, start:end]
            output[batch_index, : row.shape[0]] = row
        return output

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        upstream_samples: List[Dict[str, Any]] = []
        timelines: List[Dict[str, torch.Tensor]] = []
        target_answers: List[Optional[str]] = []
        answer_masks: List[Optional[torch.Tensor]] = []
        suffix_starts: List[Optional[int]] = []
        full_lengths: List[Optional[int]] = []
        episodes = []
        for original in samples:
            sample = dict(original)
            timeline = sample.pop("timeline", None)
            episode = sample.pop("stream_episode", None)
            if (timeline is None) == (episode is None):
                raise ValueError("Every memory training sample requires a full timeline")
            if episode is not None:
                episodes.append(episode)
            target = sample.pop("memory_target_answer", None)
            target = None if target is None else str(target).strip()
            target_answers.append(target)
            if target is None:
                answer_masks.append(None)
                suffix_starts.append(None)
                full_lengths.append(None)
            else:
                if not target:
                    raise ValueError("The target answer cannot be empty")
                if self.tokenizer is None:
                    raise ValueError(
                        "Answer-only collation requires the upstream tokenizer"
                    )
                input_ids = torch.as_tensor(sample.get("input_ids"))
                labels = torch.as_tensor(sample.get("labels"))
                if input_ids.ndim != 1 or labels.shape != input_ids.shape:
                    raise ValueError(
                        "Answer-only samples require aligned 1-D input_ids/labels"
                    )
                full_length = int(sample.get("input_len", input_ids.shape[0]))
                if not 0 < full_length <= input_ids.shape[0]:
                    raise ValueError("The upstream input_len is invalid")
                answer_mask = target_answer_token_mask(
                    labels[:full_length], target, self.tokenizer
                )
                suffix_start = assistant_suffix_start(
                    input_ids[:full_length], answer_mask, self.tokenizer
                )
                padded_mask = torch.zeros_like(labels, dtype=torch.bool)
                padded_mask[:full_length] = answer_mask
                answer_masks.append(padded_mask)
                suffix_starts.append(suffix_start)
                full_lengths.append(full_length)
            upstream_samples.append(sample)
            if timeline is not None:
                timelines.append(self._normalize_timeline(timeline))

        batch = dict(self.upstream_collator(upstream_samples))
        self._validate_audio_batches(batch)
        if any(answer is not None for answer in target_answers):
            if any(answer is None for answer in target_answers):
                raise ValueError("A batch cannot mix QA and non-QA rows")
            assert all(mask is not None for mask in answer_masks)
            assert all(start is not None for start in suffix_starts)
            assert all(length is not None for length in full_lengths)
            starts = [int(value) for value in suffix_starts]
            lengths = [int(value) for value in full_lengths]
            labels = batch.get("labels")
            input_ids = batch.get("input_ids")
            if not torch.is_tensor(labels) or not torch.is_tensor(input_ids):
                raise ValueError("The upstream QA collator omitted inputs or labels")
            full_width = input_ids.shape[1]
            full_answer_mask = torch.stack(
                [torch.as_tensor(mask)[:full_width] for mask in answer_masks]
            ).to(device=labels.device)
            if full_answer_mask.shape != labels.shape:
                raise ValueError("The answer mask does not match collated labels")

            # This is the authoritative outer objective: only lexical answer
            # tokens and the answer's EOT remain supervised. Query/listen,
            # state, shift, and historical targets are all ignored.
            batch["labels"] = labels.masked_fill(~full_answer_mask, -100)
            batch["causal_source_input_ids"] = input_ids.clone()
            source_speech_tokens = batch.get("n_speech_tokens")
            if source_speech_tokens is not None:
                batch["causal_source_n_speech_tokens"] = list(
                    source_speech_tokens
                )

            sequence_fields = {
                "input_ids": 0,
                "attention_mask": 0,
                "input_type_ids": 0,
                "labels": -100,
                "loss_weights": 0.0,
                "latent_mask": 0.0,
                "duplex_labels": -100,
            }
            for name, padding_value in sequence_fields.items():
                value = batch.get(name)
                if value is not None:
                    batch[name] = self._slice_sequence_field(
                        value,
                        starts,
                        lengths,
                        padding_value,
                    )
            # The LLM-to-TTS objective is not part of memory-recall training.
            # Omitting these fields also prevents a zero-weight TTS forward.
            batch.pop("tts_features", None)
            batch.pop("sent_lens", None)
            batch["causal_suffix_start_positions"] = torch.tensor(
                starts, dtype=torch.long
            )
            batch["causal_full_lengths"] = torch.tensor(
                lengths, dtype=torch.long
            )
        # ABLATION: retain the EXACT upstream answer suffix, masks and loss
        # tensorization while encoding history with a trainable adapter online.
        if episodes:
            if len(episodes) != len(samples) or len(samples) != 1 or timelines:
                raise ValueError("Streaming collation requires one episode and no sidecar")
            batch['stream_episodes'] = episodes
            return batch
        max_length = max(item["embeddings"].shape[0] for item in timelines)
        batch_size = len(timelines)
        # Preserve BF16 sidecars; silently promoting a 30-minute timeline to
        # FP32 roughly doubles host memory and data-transfer cost.
        embeddings = timelines[0]["embeddings"].new_zeros(
            batch_size, max_length, self.hidden_size
        )
        valid_mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
        token_kinds = torch.zeros(batch_size, max_length, dtype=torch.long)
        turn_ids = torch.zeros(batch_size, max_length, dtype=torch.long)
        segment_ids = torch.full((batch_size, max_length), -1, dtype=torch.long)
        order_ids = torch.full((batch_size, max_length), -1, dtype=torch.long)
        oracle_mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
        for batch_index, item in enumerate(timelines):
            length = item["embeddings"].shape[0]
            if item["embeddings"].shape[-1] != self.hidden_size:
                raise ValueError("Timeline embeddings have an incompatible width")
            embeddings[batch_index, :length] = item["embeddings"]
            valid_mask[batch_index, :length] = item["valid_mask"]
            token_kinds[batch_index, :length] = item["token_kinds"]
            turn_ids[batch_index, :length] = item["turn_ids"]
            segment_ids[batch_index, :length] = item["segment_ids"]
            order_ids[batch_index, :length] = item["order_ids"]
            oracle_mask[batch_index, :length] = item["oracle_mask"]
        batch.update(
            {
                "timeline_embeddings": embeddings,
                "timeline_valid_mask": valid_mask,
                "timeline_token_kinds": token_kinds,
                "timeline_turn_ids": turn_ids,
                "timeline_segment_ids": segment_ids,
                "timeline_order_ids": order_ids,
                "timeline_oracle_mask": oracle_mask,
            }
        )
        return batch

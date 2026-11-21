"""Answer-only causal controls for long-memory recall evaluation."""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..data.objective import (
    find_answer_token_mask as find_answer_token_mask,
    target_answer_token_mask,
)
from ..integration.model import SalmonnOmniTTTAdapter
from ..memory.types import UpdateMode


_LOSS_ONLY_FIELDS = {
    "labels",
    "loss_weights",
    "tts_features",
    "sent_lens",
    "duplex_labels",
    "reason_level_labels",
}

_MEMORY_EVAL_METRICS = (
    "inner_loss_per_conversation",
    "inner_loss_post_update_per_conversation",
    "inner_loss_relative_reduction",
    "reconstruction_loss_per_conversation",
    "reconstruction_loss_post_update_per_conversation",
    "reconstruction_loss_relative_reduction",
    "long_span_loss_per_conversation",
    "long_span_loss_post_update_per_conversation",
    "long_span_loss_relative_reduction",
    "history_replay_loss",
    "history_replay_loss_post_update",
    "history_replay_loss_relative_reduction",
    "ttt_history_replay_valid_tokens",
    "ttt_history_replay_loss_updates",
    "fast_weight_fp32",
    "gradient_norm",
    "update_norm",
    "relative_update_norm",
    "eta_mean",
    "write_tokens",
    "memory_tokens",
    "discarded_tokens",
    "compression_applied",
    "no_compression_required",
    "blocks_processed",
    "segment_denoising_target_enabled",
    "reconstruction_target_shuffle_enabled",
    "reconstruction_target_shuffle_fraction",
)


def _read_json_array(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise TypeError("Recall metadata must be a JSON array of objects")
    return rows


def build_same_taxonomy_swap_indices(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[int, int]:
    """Build a deterministic derangement within each evidence taxonomy."""

    groups: Dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        metadata = row.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise TypeError("Every recall row requires a metadata object")
        taxonomy = str(metadata.get("taxonomy", "")).strip()
        if not taxonomy:
            raise ValueError("Every recall row requires metadata.taxonomy")
        groups.setdefault(taxonomy, []).append(index)

    mapping: Dict[int, int] = {}
    for taxonomy, indices in groups.items():
        if len(indices) < 2:
            raise ValueError(
                "The swap control requires at least two samples for taxonomy "
                f"{taxonomy!r}"
            )
        for position, index in enumerate(indices):
            mapping[index] = indices[(position + 1) % len(indices)]
    return mapping


def answer_token_statistics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    answer_mask: torch.Tensor,
) -> Dict[str, float]:
    """Measure teacher-forced likelihood and argmax accuracy on answer tokens."""

    if logits.ndim != 3 or labels.ndim != 2 or answer_mask.ndim != 2:
        raise ValueError("Expected logits [B,L,V] and labels/mask [B,L]")
    if logits.shape[:2] != labels.shape or labels.shape != answer_mask.shape:
        raise ValueError("Logits, labels, and answer mask are not sequence-aligned")
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    selected = answer_mask[:, 1:] & (shift_labels != -100)
    token_count = int(selected.sum().item())
    if token_count == 0:
        raise ValueError("The aligned answer contains no predictable tokens")
    selected_logits = shift_logits[selected]
    selected_labels = shift_labels[selected].to(selected_logits.device)
    losses = F.cross_entropy(selected_logits, selected_labels, reduction="none")
    predictions = selected_logits.argmax(dim=-1)
    correct = predictions.eq(selected_labels)
    nll_sum = float(losses.sum().item())
    return {
        "nll_sum": nll_sum,
        "answer_nll": nll_sum / token_count,
        "token_count": float(token_count),
        "correct_tokens": float(correct.sum().item()),
        "teacher_forced_exact": float(bool(correct.all().item())),
    }


def answer_nll_per_sample(
    logits: torch.Tensor,
    labels: torch.Tensor,
    answer_mask: torch.Tensor,
) -> torch.Tensor:
    """Return a differentiable mean answer-token NLL for every batch row."""

    if logits.ndim != 3 or labels.ndim != 2 or answer_mask.ndim != 2:
        raise ValueError("Expected logits [B,L,V] and labels/mask [B,L]")
    if logits.shape[:2] != labels.shape or labels.shape != answer_mask.shape:
        raise ValueError("Logits, labels, and answer mask are not sequence-aligned")
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    selected = answer_mask[:, 1:] & (shift_labels != -100)
    losses = []
    for batch_index in range(logits.shape[0]):
        row_mask = selected[batch_index]
        if not bool(row_mask.any().item()):
            raise ValueError(f"Batch row {batch_index} has no answer tokens")
        losses.append(
            F.cross_entropy(
                shift_logits[batch_index][row_mask],
                shift_labels[batch_index][row_mask],
                reduction="mean",
            )
        )
    return torch.stack(losses)


def _move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _tokenize(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(
        text,
        padding=False,
        return_token_type_ids=False,
        add_special_tokens=False,
        return_tensors=None,
    )
    values = encoded["input_ids"]
    if torch.is_tensor(values):
        values = values.tolist()
    if values and isinstance(values[0], list):
        values = values[0]
    return [int(value) for value in values]


@contextlib.contextmanager
def _preserve_random_state(seed: int) -> Iterator[None]:
    """Keep evaluation sampling from changing the subsequent training stream."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class RecallEvaluator:
    """Evaluate correct, absent, and same-taxonomy incorrect memories."""

    def __init__(
        self,
        config: ExperimentConfig,
        dataset: Any,
        collator: Any,
        tokenizer: Any,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.collator = collator
        self.tokenizer = tokenizer
        metadata_path = Path(
            config.evaluation.metadata_path
            or config.evaluation.dataset_path
            or config.data.dataset_dir
        ).expanduser().resolve()
        self.rows = _read_json_array(metadata_path)
        if len(self.rows) != len(dataset):
            raise ValueError(
                "Recall metadata and the upstream dataset must have identical lengths"
            )
        if not hasattr(dataset, "records") or not (
            hasattr(dataset, 'load_timeline_for_index') or hasattr(dataset, 'compose_stream_for_query')
        ):
            raise TypeError("Recall evaluation requires sidecar or streaming records")
        if hasattr(dataset, 'compose_stream_for_query') and config.evaluation.conditions != ('true',):
            raise ValueError('Streaming currently supports only true-history dev evaluation')
        missing_timelines = [
            index for index in range(len(dataset)) if index not in dataset.records
        ]
        if missing_timelines:
            raise ValueError(
                "Recall evaluation requires a timeline for every sample; missing "
                f"indices include {missing_timelines[:5]}"
            )
        for index, row in enumerate(self.rows):
            row_id = str(row.get("id", ""))
            timeline_id = str(dataset.records[index].get("id", row_id))
            if row_id and timeline_id and row_id != timeline_id:
                raise ValueError(
                    f"Metadata/timeline ID mismatch at index {index}: "
                    f"{row_id!r} != {timeline_id!r}"
                )
        self.swap_indices = (build_same_taxonomy_swap_indices(self.rows)
                             if "swap" in config.evaluation.conditions else {})
        self.output_dir = Path(config.training.output_dir).expanduser().resolve()
        self.output_dir = self.output_dir / "recall_eval"

    @staticmethod
    def _target_answer(row: Mapping[str, Any]) -> str:
        metadata = row.get("metadata", {})
        if isinstance(metadata, Mapping):
            value = str(metadata.get("target_answer", "")).strip()
            if value:
                return value
        turns = row.get("text", [])
        if isinstance(turns, list) and turns and isinstance(turns[-1], Mapping):
            value = str(turns[-1].get("assistant", "")).strip()
            if value:
                return value
        raise ValueError("Recall row is missing its target assistant answer")

    def _answer_mask(self, labels: torch.Tensor, row: Mapping[str, Any]) -> torch.Tensor:
        return target_answer_token_mask(
            labels,
            self._target_answer(row),
            self.tokenizer,
        )

    def _condition_batches(
        self,
        index: int,
        sample: Mapping[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        true_batch = dict(self.collator([sample]))
        batches = {"true": true_batch}
        if "null" in self.config.evaluation.conditions:
            null_sample = dict(sample)
            null_sample["timeline"] = (
                self.dataset.compose_timeline_for_query(
                    index, history_index=None
                )
            )
            batches["null"] = dict(self.collator([null_sample]))
        if "swap" in self.config.evaluation.conditions:
            swap_index = self.swap_indices[index]
            swap_sample = dict(sample)
            swap_sample["timeline"] = (
                self.dataset.compose_timeline_for_query(
                    index, history_index=swap_index
                )
            )
            batches["swap"] = dict(self.collator([swap_sample]))
        return batches

    @staticmethod
    def _forward_inputs(batch: Mapping[str, Any]) -> Dict[str, Any]:
        inputs = {
            name: value
            for name, value in batch.items()
            if name not in _LOSS_ONLY_FIELDS
        }
        inputs["use_cache"] = False
        inputs["return_dict"] = True
        return inputs

    @staticmethod
    def _model_device(model: torch.nn.Module) -> torch.device:
        try:
            return next(model.parameters()).device
        except StopIteration as exc:
            raise RuntimeError("Cannot evaluate a model without parameters") from exc

    def _write_report(
        self,
        metric_key_prefix: str,
        global_step: int,
        payload: Mapping[str, Any],
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", metric_key_prefix)
        output = self.output_dir / f"{safe_prefix}_step_{global_step:08d}.json"
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
        temporary.replace(output)
        return output

    def evaluate(
        self,
        model: SalmonnOmniTTTAdapter,
        *,
        global_step: int,
        metric_key_prefix: str = "eval",
        process_index: int = 0,
        world_size: int = 1,
    ) -> Dict[str, float]:
        """Run all configured memory controls without changing training RNG state."""

        if world_size <= 0 or not 0 <= process_index < world_size:
            raise ValueError("Invalid distributed recall-evaluation rank")
        if world_size > 1 and not torch.distributed.is_initialized():
            raise RuntimeError(
                "Distributed recall evaluation requires an initialized process group"
            )
        conditions = self.config.evaluation.conditions
        limit = self.config.evaluation.max_samples
        indices = list(range(len(self.rows)))
        if limit is not None:
            indices = indices[:limit]
        indices = indices[process_index::world_size]
        was_training = model.training
        previous_update_mode = model.update_mode
        device = self._model_device(model)
        records = []
        aggregates = {
            condition: {
                "nll_sum": 0.0,
                "token_count": 0.0,
                "correct_tokens": 0.0,
                "exact": 0.0,
                "sample_nll": [],
            }
            for condition in conditions
        }

        model.eval()
        model.set_update_mode(UpdateMode.DETACHED)
        try:
            with _preserve_random_state(self.config.training.seed + global_step):
                for index in indices:
                    sample_seed = (
                        self.config.training.seed + global_step * 100_003 + index
                    )
                    random.seed(sample_seed)
                    np.random.seed(sample_seed % (2**32))
                    torch.manual_seed(sample_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sample_seed)
                    sample = self.dataset[index]
                    batches = self._condition_batches(index, sample)
                    raw_labels = batches["true"]["labels"]
                    if raw_labels.shape[0] != 1:
                        raise RuntimeError("Recall evaluation requires batch size one")
                    raw_answer_mask = self._answer_mask(
                        raw_labels[0],
                        self.rows[index],
                    ).unsqueeze(0)
                    condition_results: Dict[str, Dict[str, float]] = {}
                    true_memory_metrics: Dict[str, float] = {}
                    for condition in conditions:
                        batch = _move_to_device(batches[condition], device)
                        labels = batch["labels"]
                        answer_mask = raw_answer_mask.to(device)
                        with torch.no_grad(), torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=(
                                device.type == "cuda"
                                and self.config.training.bf16
                            ),
                        ):
                            output = model(**self._forward_inputs(batch))
                        logits = (
                            output.logits
                            if hasattr(output, "logits")
                            else output["logits"]
                        )
                        packed_labels = model.pack_field_from_last_forward(
                            labels,
                            prefix_value=-100,
                            padding_value=-100,
                        )
                        packed_answer_mask = model.pack_field_from_last_forward(
                            answer_mask,
                            prefix_value=False,
                            padding_value=False,
                        )
                        stats = answer_token_statistics(
                            logits,
                            packed_labels,
                            packed_answer_mask,
                        )
                        condition_results[condition] = stats
                        if condition == "true":
                            for name in _MEMORY_EVAL_METRICS:
                                value = model.last_memory_metrics.get(name)
                                if torch.is_tensor(value) and value.numel() == 1:
                                    true_memory_metrics[name] = float(
                                        value.detach().float().item()
                                    )
                        aggregate = aggregates[condition]
                        aggregate["nll_sum"] += stats["nll_sum"]
                        aggregate["token_count"] += stats["token_count"]
                        aggregate["correct_tokens"] += stats["correct_tokens"]
                        aggregate["exact"] += stats["teacher_forced_exact"]
                        aggregate["sample_nll"].append(stats["answer_nll"])
                        del output, logits, batch

                    row = self.rows[index]
                    metadata = row.get("metadata", {})
                    record: Dict[str, Any] = {
                        "index": index,
                        "id": row.get("id"),
                        "taxonomy": (
                            metadata.get("taxonomy")
                            if isinstance(metadata, Mapping)
                            else None
                        ),
                        "conditions": condition_results,
                        "memory_metrics": true_memory_metrics,
                    }
                    if "swap" in conditions:
                        swap_index = self.swap_indices[index]
                        record["swap_index"] = swap_index
                        record["swap_id"] = self.rows[swap_index].get("id")
                    records.append(record)
        finally:
            model.set_update_mode(previous_update_mode)
            model.train(was_training)

        if world_size > 1:
            gathered_records: list[Any] = [None] * world_size
            torch.distributed.all_gather_object(gathered_records, records)
            records = sorted(
                (
                    record
                    for rank_records in gathered_records
                    for record in rank_records
                ),
                key=lambda record: int(record["index"]),
            )

        aggregates = {
            condition: {
                "nll_sum": 0.0,
                "token_count": 0.0,
                "correct_tokens": 0.0,
                "exact": 0.0,
                "sample_nll": [],
            }
            for condition in conditions
        }
        for record in records:
            for condition in conditions:
                stats = record["conditions"][condition]
                aggregate = aggregates[condition]
                aggregate["nll_sum"] += stats["nll_sum"]
                aggregate["token_count"] += stats["token_count"]
                aggregate["correct_tokens"] += stats["correct_tokens"]
                aggregate["exact"] += stats["teacher_forced_exact"]
                aggregate["sample_nll"].append(stats["answer_nll"])

        metrics: Dict[str, float] = {}
        summaries: Dict[str, Dict[str, float]] = {}
        sample_count = len(records)
        for condition, aggregate in aggregates.items():
            token_count = aggregate["token_count"]
            if token_count <= 0 or sample_count == 0:
                raise RuntimeError("Recall evaluation produced no answer tokens")
            sample_nll = aggregate["sample_nll"]
            summary = {
                "answer_nll": float(sum(sample_nll) / len(sample_nll)),
                "token_weighted_answer_nll": float(
                    aggregate["nll_sum"] / token_count
                ),
                "teacher_forced_token_accuracy": float(
                    aggregate["correct_tokens"] / token_count
                ),
                "teacher_forced_sequence_accuracy": float(
                    aggregate["exact"] / sample_count
                ),
                "geometric_mean_gold_probability": float(
                    math.exp(-sum(sample_nll) / len(sample_nll))
                ),
                "answer_tokens": float(token_count),
            }
            summaries[condition] = summary
            for name, value in summary.items():
                metrics[f"{metric_key_prefix}_{name}_{condition}"] = value

        true_nlls = [
            record["conditions"]["true"]["answer_nll"] for record in records
        ]
        if "null" in conditions:
            null_nlls = [
                record["conditions"]["null"]["answer_nll"] for record in records
            ]
            metrics[f"{metric_key_prefix}_delta_use_nll"] = float(
                sum(null_nll - true_nll for true_nll, null_nll in zip(true_nlls, null_nlls))
                / sample_count
            )
            metrics[f"{metric_key_prefix}_true_beats_null_rate"] = float(
                sum(
                    true_nll < null_nll
                    for true_nll, null_nll in zip(true_nlls, null_nlls)
                )
                / sample_count
            )
        if "swap" in conditions:
            swap_nlls = [
                record["conditions"]["swap"]["answer_nll"] for record in records
            ]
            metrics[f"{metric_key_prefix}_delta_specificity_nll"] = float(
                sum(swap_nll - true_nll for true_nll, swap_nll in zip(true_nlls, swap_nlls))
                / sample_count
            )
            metrics[f"{metric_key_prefix}_true_beats_swap_rate"] = float(
                sum(
                    true_nll < swap_nll
                    for true_nll, swap_nll in zip(true_nlls, swap_nlls)
                )
                / sample_count
            )
        metrics[f"{metric_key_prefix}_samples"] = float(sample_count)
        metrics[f"{metric_key_prefix}_loss"] = summaries["true"]["answer_nll"]
        memory_metric_names = sorted(
            {
                name
                for record in records
                for name in record.get("memory_metrics", {})
            }
        )
        for name in memory_metric_names:
            values = [
                float(record["memory_metrics"][name])
                for record in records
                if name in record.get("memory_metrics", {})
            ]
            if values:
                metrics[f"{metric_key_prefix}_ttt/{name}"] = float(
                    sum(values) / len(values)
                )
        report = {
            "global_step": global_step,
            "metric_key_prefix": metric_key_prefix,
            "conditions": list(conditions),
            "metrics": metrics,
            "summaries": summaries,
            "records": records,
        }
        report_written = False
        if process_index == 0:
            report_path = self._write_report(
                metric_key_prefix,
                global_step,
                report,
            )
            report_written = report_path.exists()
        metrics[f"{metric_key_prefix}_report_written"] = float(report_written)
        return metrics

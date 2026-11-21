#!/usr/bin/env python3
"""Roll out spoken duplex-memory QA answers with a frozen model checkpoint.

The evaluator reuses the training timeline, either streamed from waveforms or
loaded from frozen speech-connector sidecars. It forces only the assistant turn boundary after the user
query finishes; all answer tokens are generated autoregressively. This isolates
generative memory recall from the separate speak/listen timing decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Mapping

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from salmonn_omni_ttt.config import load_experiment_config
from salmonn_omni_ttt.data.streaming import StreamingQADataset
from salmonn_omni_ttt.integration.lora import install_memory_lora
from salmonn_omni_ttt.integration.model import SalmonnOmniTTTAdapter
from salmonn_omni_ttt.integration.upstream import build_upstream_components
from salmonn_omni_ttt.memory.types import UpdateMode
from salmonn_omni_ttt.training.checkpoint import load_memory_checkpoint


LOSS_ONLY_FIELDS = {
    "labels",
    "loss_weights",
    "tts_features",
    "sent_lens",
    "duplex_labels",
    "reason_level_labels",
}


def parse_args() -> argparse.Namespace:
    """Evaluate a trained memory checkpoint on history+query timelines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--memory-checkpoint", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-answer-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attention-backend", choices=("auto", "eager", "sdpa"), default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--memory-prefix-mode", choices=("ttt", "ttt_no_inner_update"), default="ttt")
    parser.add_argument('--no-warmup', action='store_true',
                        help='TEST: retain first-use cold latency; default prepares downstream inference once')
    return parser.parse_args()


def read_json_array(path: Path) -> list[dict[str, Any]]:
    """Read one upstream-compatible evaluation JSON array."""

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise TypeError("The rollout dataset must be a JSON array of objects")
    return value


def resolve_qa_text(row: Mapping[str, Any]) -> tuple[str, str]:
    """Resolve judge-visible QA text from metadata or the causal QA turn.

    Older memory benchmarks duplicate the question in ``memory_question``.
    GigaSpeech causal examples intentionally keep only ``target_answer`` in
    metadata and store the spoken query in the final upstream-format turn.
    Keeping this fallback here makes rollout records complete without changing
    either dataset representation.
    """

    metadata = row.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    question = str(metadata.get("memory_question") or "").strip()
    reference_answer = str(metadata.get("target_answer") or "").strip()
    turns = row.get("text")
    if isinstance(turns, list) and turns and isinstance(turns[-1], Mapping):
        question = question or str(turns[-1].get("user") or "").strip()
        reference_answer = reference_answer or str(
            turns[-1].get("assistant") or ""
        ).strip()
    if not question:
        raise ValueError("Rollout row is missing a memory question")
    if not reference_answer:
        raise ValueError("Rollout row is missing a reference answer")
    return question, reference_answer


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    """Append and flush one record for interruption-safe resume."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()


def completed_ids(path: Path) -> set[str]:
    """Return sample IDs already written successfully."""

    if not path.is_file():
        return set()
    result: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            sample_id = str(value.get("id") or "").strip()
            if sample_id and value.get("status") == "ok":
                result.add(sample_id)
    return result


def configure_attention_backend(model: Any, backend: str) -> int:
    """Replace runtime attention backends without modifying upstream source files.

    The shared B200 environment contains a FlashAttention wheel compiled for
    Blackwell. H100 jobs therefore select PyTorch SDPA after construction. Both
    the decoder and the streaming speech encoder retain their config objects on
    submodules, so all distinct configs must be updated before the first forward.
    """

    if backend == "auto":
        return 0
    updated_config_ids: set[int] = set()
    for module in model.modules():
        module_config = getattr(module, "config", None)
        if module_config is None or not hasattr(module_config, "_attn_implementation"):
            continue
        config_id = id(module_config)
        if config_id in updated_config_ids:
            continue
        module_config._attn_implementation = backend
        updated_config_ids.add(config_id)
    if not updated_config_ids:
        raise RuntimeError(
            f"Could not locate an attention config for backend override {backend!r}"
        )
    return len(updated_config_ids)


def install_speech_attention_mask_adapter(model: Any, backend: str) -> int:
    """Convert the upstream speech encoder's 2-D mask for SDPA or eager use.

    The transformer-v2 speech encoder sends a FlashAttention-style boolean key
    mask directly to each custom attention layer. PyTorch SDPA and eager
    attention expect an additive mask shaped ``[batch, 1, query, key]``. Runtime
    pre-hooks keep the compatibility change local to this rollout process.
    """

    if backend == "auto":
        return 0

    def adapt_mask(
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        attention_mask = kwargs.get("attention_mask")
        if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2:
            return args, kwargs
        hidden_states = kwargs.get("hidden_states")
        if hidden_states is None and args:
            hidden_states = args[0]
        if not torch.is_tensor(hidden_states):
            raise TypeError("Speech attention hook could not locate hidden states")
        batch_size, query_length = hidden_states.shape[:2]
        if tuple(attention_mask.shape) != (batch_size, query_length):
            raise ValueError(
                "Speech attention mask and hidden-state dimensions disagree: "
                f"{tuple(attention_mask.shape)} vs {tuple(hidden_states.shape)}"
            )
        allowed = attention_mask.to(dtype=torch.bool)[:, None, None, :]
        allowed = allowed.expand(batch_size, 1, query_length, query_length)
        if bool(getattr(module, "is_causal", False)):
            causal = torch.ones(
                (query_length, query_length),
                device=hidden_states.device,
                dtype=torch.bool,
            ).tril()
            allowed = allowed & causal[None, None]
        additive_mask = torch.zeros(
            allowed.shape,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        additive_mask.masked_fill_(~allowed, torch.finfo(hidden_states.dtype).min)
        kwargs["attention_mask"] = additive_mask
        return args, kwargs

    hook_count = 0
    for module in model.modules():
        if (
            module.__class__.__name__ == "LlamaAttention"
            and "streaming_transformer_encoder_v2" in module.__class__.__module__
        ):
            module.register_forward_pre_hook(adapt_mask, with_kwargs=True)
            hook_count += 1
    if hook_count == 0:
        raise RuntimeError("Could not locate transformer-v2 speech attention layers")
    return hook_count


def tokenize(tokenizer: Any, text: str) -> torch.Tensor:
    """Tokenize without adding a second BOS or task-dependent padding."""

    return tokenizer(
        text,
        padding=False,
        return_token_type_ids=False,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0]





class DuplexQARollout:
    """Replay one complete timeline and autoregress its final answer."""

    def __init__(
        self, model: SalmonnOmniTTTAdapter, tokenizer: Any, eval_dataset: Any, *,
        device: torch.device, max_answer_tokens: int, max_context_tokens: int = 8192,
        memory_prefix_mode: str = "ttt",
    ) -> None:
        if memory_prefix_mode not in {"ttt", "ttt_no_inner_update"}:
            raise ValueError("Only causal TTT and eta=0 rollouts are supported")
        self.model = model
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.device = device
        self.max_answer_tokens = max_answer_tokens
        self.max_context_tokens = max_context_tokens
        self.memory_prefix_mode = memory_prefix_mode
        self.start_header_id = int(tokenizer.convert_tokens_to_ids("<|start_header_id|>"))
        self.eot_id = int(tokenizer.convert_tokens_to_ids("<|eot_id|>"))
        self._last_causal_memory_metrics: dict[str, float] = {}


    def _uses_causal_timeline_replay(self, index: int) -> bool:
        """Return whether this sample uses the canonical history+query contract."""

        return (
            self.memory_prefix_mode in {"ttt", "ttt_no_inner_update"}
            and index in self.eval_dataset.records
            and (
                callable(getattr(self.eval_dataset, "load_timeline_for_index", None))
                or isinstance(self.eval_dataset, StreamingQADataset)
            )
        )

    def _causal_visible_prefix(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replay history+query through RAW/HANDOFF/TTT exactly as in training."""

        if isinstance(self.eval_dataset, StreamingQADataset):
            return self._causal_streaming_visible_prefix(index)
        payload = self.eval_dataset.load_timeline_for_index(index)

        def tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
            return torch.as_tensor(
                payload[name], device=self.device, dtype=dtype
            ).unsqueeze(0)

        manager = self.model.memory_manager
        if manager is None:
            raise RuntimeError("Causal timeline replay requires a TTT manager")
        writers = getattr(manager, "writer_managers", (manager,))
        original_etas = [float(writer.ttt.eta_base) for writer in writers]
        original_eta = original_etas[0]
        if self.memory_prefix_mode == "ttt_no_inner_update":
            # ABLATION INTERFACE: eta=0 disables fast-weight adaptation only;
            # static transforms, compression, and memory reading stay enabled.
            for writer in writers:
                writer.ttt.eta_base = 0.0
        try:
            (
                memory_embeddings,
                memory_mask,
                handoff_embeddings,
                handoff_mask,
                raw_embeddings,
                raw_mask,
                metrics,
            ) = self.model._replay_shared_timeline(
                tensor("embeddings", torch.bfloat16),
                tensor("valid_mask", torch.bool),
                tensor("token_kinds", torch.long),
                tensor("turn_ids", torch.long),
                tensor("segment_ids", torch.long),
                tensor("order_ids", torch.long),
                tensor("oracle_mask", torch.bool),
            )
            visible_embeddings, visible_mask = self.model.compose_visible_prefix(
                memory_embeddings,
                memory_mask,
                handoff_embeddings,
                handoff_mask,
                raw_embeddings,
                raw_mask,
            )
        finally:
            for writer, eta in zip(writers, original_etas):
                writer.ttt.eta_base = eta

        self._last_causal_memory_metrics = {
            name: float(value.detach().float().item())
            for name, value in metrics.items()
            if torch.is_tensor(value) and value.numel() == 1
        }
        self._last_causal_memory_metrics.update(
            {
                "trained_eta_base": original_eta,
                "effective_eta_base": (
                    0.0
                    if self.memory_prefix_mode == "ttt_no_inner_update"
                    else original_eta
                ),
                "timeline_tokens": float(
                    torch.as_tensor(payload["valid_mask"]).sum().item()
                ),
                "committed_memory_tokens": float(memory_mask.sum().item()),
                "handoff_tokens": float(handoff_mask.sum().item()),
                "raw_tokens": float(raw_mask.sum().item()),
                "visible_prefix_tokens": float(visible_mask.sum().item()),
            }
        )
        return (
            visible_embeddings.detach(),
            visible_mask.detach(),
            torch.zeros(1, device=self.device, dtype=torch.long),
        )

    def _causal_streaming_visible_prefix(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """STREAMING EVAL: use the training encoder/writer, never a feature cache.

        The descriptor resolves the original history plus this question only.
        Gold answers stay in the separate text dataset and cannot enter replay.
        Each call starts a fresh memory session, as during multi-query training.
        """
        manager = self.model.memory_manager
        if manager is None:
            raise RuntimeError("Causal streaming replay requires a TTT manager")
        writers = getattr(manager, "writer_managers", (manager,))
        original_etas = [float(writer.ttt.eta_base) for writer in writers]
        original_eta = original_etas[0]
        if self.memory_prefix_mode == "ttt_no_inner_update":
            for writer in writers:
                writer.ttt.eta_base = 0.0
        try:
            visible, mask, metrics = self.model.replay_stream_episode(
                self.eval_dataset.records[index]
            )
        finally:
            for writer, eta in zip(writers, original_etas):
                writer.ttt.eta_base = eta
        self._last_causal_memory_metrics = {
            name: float(value.detach().float().item())
            for name, value in metrics.items()
            if torch.is_tensor(value) and value.numel() == 1
        }
        self._last_causal_memory_metrics.update(
            trained_eta_base=original_eta,
            effective_eta_base=(
                0.0 if self.memory_prefix_mode == "ttt_no_inner_update" else original_eta
            ),
            visible_prefix_tokens=float(mask.sum().item()),
            raw_tokens=self._last_causal_memory_metrics.get("raw_history_tokens", 0.0),
        )
        return visible.detach(), mask.detach(), torch.zeros(
            1, device=self.device, dtype=torch.long
        )

    @staticmethod
    def _cache_length(cache: Any) -> int:
        """Read the sequence length from current and legacy Transformers caches."""

        get_seq_length = getattr(cache, "get_seq_length", None)
        if callable(get_seq_length):
            return int(get_seq_length())
        if isinstance(cache, (tuple, list)) and cache:
            first = cache[0]
            if isinstance(first, (tuple, list)) and first:
                return int(first[0].shape[-2])
        raise TypeError("Could not determine the autoregressive KV-cache length")

    def _generate_from_causal_visible(
        self,
        prepared_visible: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> dict[str, Any]:
        """Prefill the replayed state once, then decode only the gold-answer slot."""

        visible_embeddings, visible_mask, insertion_positions = prepared_visible
        assistant_header = tokenize(
            self.tokenizer,
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        ).unsqueeze(0).to(self.device)
        attention_mask = torch.ones_like(assistant_header)
        plan = self.model.prefix_packer.make_plan(
            attention_mask,
            visible_mask,
            insertion_positions,
            # compose_visible_prefix already wraps committed memory, while
            # HANDOFF and RAW remain ordinary chronological positions.
            include_delimiters=False,
        )
        self.model.last_prefix_plan = plan
        kwargs = self.model._expand_model_fields(
            {
                "input_ids": assistant_header,
                "attention_mask": attention_mask,
                "use_cache": True,
                "return_dict": True,
            },
            plan,
        )
        output = self.model._call_with_prefix(
            kwargs,
            visible_embeddings,
            visible_mask,
            plan,
        )
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("Causal timeline prefill did not return a KV cache")

        output_ids: list[int] = []
        stop_reason = "max_answer_tokens"
        for _ in range(self.max_answer_tokens):
            token_id = int(output.logits[0, -1].float().argmax().item())
            if token_id == self.start_header_id:
                stop_reason = "next_header"
                break
            output_ids.append(token_id)
            if token_id == self.eot_id:
                stop_reason = "eot"
                break
            next_id = torch.tensor(
                [[token_id]], dtype=torch.long, device=self.device
            )
            output = self.model.runtime_decode(
                input_ids=next_id,
                attention_mask=torch.ones(
                    1,
                    self._cache_length(cache) + 1,
                    dtype=torch.long,
                    device=self.device,
                ),
                past_key_values=cache,
                return_dict=True,
            )
            cache = output.past_key_values
            if cache is None:
                raise RuntimeError("Autoregressive decode dropped the KV cache")

        prediction = " ".join(
            self.tokenizer.decode(output_ids, skip_special_tokens=True).split()
        )
        packed_tokens = int(plan.packed_lengths[0].item())
        return {
            "prediction": prediction,
            "responded": bool(prediction),
            "generated_token_count": len(output_ids),
            "stop_reason": stop_reason,
            "raw_input_token_count": int(assistant_header.numel()) + len(output_ids),
            "prefill_input_token_count": int(assistant_header.numel()),
            "configured_context_limit": self.max_context_tokens,
            "prefill_context_limit_exceeded": bool(
                packed_tokens > self.max_context_tokens
            ),
            "context_limit_exceeded": bool(
                self._cache_length(cache) > self.max_context_tokens
            ),
            "speech_cache_enabled": False,
            "encoder_chunks": 0,
            "max_encoder_chunk_frames": 0,
            "memory_prefix_token_count": int(visible_mask.sum().item()),
            "causal_timeline_replay": True,
            "memory": dict(self._last_causal_memory_metrics),
        }


    def generate(self, row: Mapping[str, Any], index: int) -> dict[str, Any]:
        """Replay history+query once; the gold answer never enters the prefix."""
        if not self._uses_causal_timeline_replay(index):
            raise ValueError("Rollout requires a history_and_query stream or sidecar")
        return self._generate_from_causal_visible(self._causal_visible_prefix(index))


def build_model(
    args: argparse.Namespace,
) -> tuple[Any, SalmonnOmniTTTAdapter, Any, Any]:
    """Load the source model and optionally install trained memory modules."""

    config = load_experiment_config(args.config)
    components = build_upstream_components(config)
    updated_attention_configs = configure_attention_backend(
        components.model, args.attention_backend
    )
    if updated_attention_configs:
        speech_attention_hooks = install_speech_attention_mask_adapter(
            components.model, args.attention_backend
        )
        print(
            f"attention_backend={args.attention_backend} "
            f"updated_configs={updated_attention_configs} "
            f"speech_mask_hooks={speech_attention_hooks}",
            flush=True,
        )
    rollout_dataset = components.eval_dataset or components.train_dataset
    if not args.memory_checkpoint:
        raise ValueError("A memory model requires --memory-checkpoint")
    base_model = install_memory_lora(components.model, config)
    model = SalmonnOmniTTTAdapter(base_model, config)
    if config.data.timeline_input == "streaming":
        model.stream_tokenizer = components.tokenizer
    load_memory_checkpoint(model, args.memory_checkpoint)
    device = torch.device(args.device)
    model.to(device=device, dtype=torch.bfloat16).eval()
    model.set_update_mode(UpdateMode.DETACHED)
    return config, model, components, rollout_dataset


def main() -> None:
    """Run a resumable greedy rollout slice."""

    args = parse_args()
    if args.max_answer_tokens < 1:
        raise ValueError("--max-answer-tokens must be positive")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    config, model, components, rollout_dataset = build_model(args)
    metadata_path = (
        config.evaluation.metadata_path
        if config.evaluation.enabled
        else config.data.dataset_dir
    )
    rows = read_json_array(Path(metadata_path).resolve())
    stop = len(rows) if args.limit is None else min(len(rows), args.offset + args.limit)
    indices = list(range(args.offset, stop))
    output = Path(args.output_jsonl).resolve()
    error_output = output.with_name(output.stem + ".errors.jsonl")
    if args.no_resume and output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    done = set() if args.no_resume else completed_ids(output)
    runner = DuplexQARollout(
        model,
        components.tokenizer,
        rollout_dataset,
        device=torch.device(args.device),
        max_answer_tokens=args.max_answer_tokens,
        max_context_tokens=config.model.max_position_embeddings,
        memory_prefix_mode=args.memory_prefix_mode,
    )
    # Prepare the resident process once; real samples still start from W0 with
    # empty history/KV. Keep an explicit cold path for latency diagnostics.
    if not args.no_warmup and any(str(rows[i]['id']) not in done for i in indices):
        from salmonn_omni_ttt.runtime.warmup import prepare_rollout_inference
        prepare_rollout_inference(model,components.tokenizer,prefix_mode=args.memory_prefix_mode,
                                  report_path=output.with_name(output.stem+'.warmup.json'))
    print(
        f"model={args.model_name} kind=memory samples={len(indices)} "
        f"resume_completed={len(done)} "
        f"raw_history_tokens={config.data.raw_history_tokens} "
        f"handoff_history_tokens={config.data.handoff_history_tokens}",
        flush=True,
    )
    failures = 0
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=torch.device(args.device).type == "cuda",
        ),
    ):
        for sequence_number, index in enumerate(indices, start=1):
            row = rows[index]
            sample_id = str(row.get("id") or "").strip()
            if not sample_id:
                raise ValueError(f"Rollout row {index} is missing id")
            if sample_id in done:
                continue
            question, reference_answer = resolve_qa_text(row)
            started = time.time()
            record: dict[str, Any] = {
                "schema_version": "salmonn_omni_duplex_generative_qa_rollout_v1",
                "model_name": args.model_name,
                "model_kind": "memory",
                "ttt_prefix_enabled": args.memory_prefix_mode != "none",
                "memory_prefix_mode": args.memory_prefix_mode,
                "timeline_input": config.data.timeline_input,
                "checkpoint": (
                    str(Path(args.memory_checkpoint).resolve())
                    if args.memory_checkpoint
                    else str(Path(config.upstream.checkpoint).resolve())
                ),
                "index": index,
                "id": sample_id,
                "taxonomy": row.get("metadata", {}).get("taxonomy"),
                "history_policy": row.get("metadata", {}).get(
                    "history_policy", "fixed_token_windows"
                ),
                "raw_history_tokens": config.data.raw_history_tokens,
                "handoff_history_tokens": config.data.handoff_history_tokens,
                "uncompressed_history_tokens": (
                    config.data.raw_history_tokens
                    + config.data.handoff_history_tokens
                ),
                "source_raw_window_seconds": row.get("metadata", {}).get(
                    "source_raw_window_seconds"
                ),
                "question": question,
                "reference_answer": reference_answer,
                "answer_spans": row.get("metadata", {}).get("answer_spans", []),
                "evidence_role": row.get("metadata", {}).get("evidence_role"),
                "evidence_quote": row.get("metadata", {}).get("evidence_quote"),
                "evidence_query_gap_seconds": row.get("metadata", {}).get(
                    "evidence_query_gap_seconds"
                ),
                "benchmark": row.get("metadata", {}).get("benchmark"),
                "source_split": row.get("metadata", {}).get("source_split"),
                "support_position": row.get("metadata", {}).get("support_position"),
                "support_in_raw_history": row.get("metadata", {}).get(
                    "support_in_raw_history"
                ),
                "ttt_required": row.get("metadata", {}).get("ttt_required"),
                "oracle_turn_start": True,
                "status": "error",
            }
            try:
                record.update(runner.generate(row, index), status="ok")
            except Exception as exc:  # noqa: BLE001
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()
            record["latency_seconds"] = round(time.time() - started, 3)
            if record["status"] == "ok":
                append_jsonl(output, record)
            else:
                failures += 1
                append_jsonl(error_output, record)
            print(
                f"[{sequence_number}/{len(indices)}] {sample_id} "
                f"status={record['status']} tokens={record.get('generated_token_count')} "
                f"prediction={record.get('prediction', '')[:120]!r} "
                f"elapsed={record['latency_seconds']}s",
                flush=True,
            )
    if failures:
        raise RuntimeError(
            f"{failures} rollout samples failed; diagnostics are in {error_output}"
        )


if __name__ == "__main__":
    main()

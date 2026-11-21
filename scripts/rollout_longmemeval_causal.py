#!/usr/bin/env python3
"""Evaluate either causal handoff policy on user-TTS LongMemEval histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping

import torch
from lhotse import Fbank, FbankConfig


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from salmonn_omni_ttt.integration.upstream import _load_upstream_module
from scripts.extract_timeline import materialize_conv_v2_timeline
from scripts.rollout_gigaspeech import build_model, tokenize
from salmonn_omni_ttt.data.audio_archive import safe_name, stage_sample_audio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--memory-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--memory-prefix-mode",
        choices=("ttt", "ttt_no_inner_update"),
        required=True,
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--speech-plan", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-answer-tokens", type=int, default=128)
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument('--no-warmup', action='store_true',
                        help='TEST: measure cold first-use calls; default warms downstream inference once')
    return parser.parse_args()


def read_completed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = str(row.get("question_id") or "")
            if not question_id:
                raise ValueError(f"Missing question_id at {path}:{line_number}")
            if row.get("status") == "ok":
                completed.add(question_id)
    return completed


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def causal_rows(
    sample: Mapping[str, Any],
    exchanges: list[dict[str, Any]],
    query_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Adapt one staged speech-plan row to the canonical timeline extractor."""

    question_id = str(sample["question_id"])
    sample_id = f"longmemeval_{question_id}"
    old_turns = []
    oracle_evidence = []
    for exchange in exchanges:
        turn_id = int(exchange["turn_id"])
        value = dict(exchange)
        old_turns.append(value)
        if bool(value.get("user_is_evidence")):
            oracle_evidence.append({"turn_id": turn_id, "role": "user"})
        if bool(value.get("assistant_is_evidence")):
            oracle_evidence.append({"turn_id": turn_id, "role": "assistant"})
    plan_row = {
        "index": 0,
        "id": sample_id,
        "split": "eval",
        "max_turn_id": len(old_turns),
        "old_turns": old_turns,
        "oracle_evidence": oracle_evidence,
    }
    query = str(sample.get("spoken_query") or sample["question"])
    recent_row = {
        "id": sample_id,
        "task": "conv_ttt",
        "text": [
            {
                "user": query,
                "assistant": str(sample["answer"]),
                "user_path": str(query_path),
                "assistant_path": "",
            }
        ],
        "metadata": {
            "sample_scope": "causal_answer_only",
            "target_answer": str(sample["answer"]),
        },
    }
    return plan_row, recent_row


def replay_visible_history(
    model: Any,
    payload: Mapping[str, Any],
    device: torch.device,
    *,
    disable_inner_update: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Replay history+query through RAW/HANDOFF and return the visible prefix."""

    def tensor(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        value = torch.as_tensor(payload[name], device=device)
        if dtype is not None:
            value = value.to(dtype=dtype)
        return value.unsqueeze(0)

    manager = model.memory_manager
    if manager is None:
        raise RuntimeError("Causal LongMemEval requires a TTT manager")
    writers = getattr(manager, "writer_managers", (manager,))
    original_etas = [float(writer.ttt.eta_base) for writer in writers]
    original_eta = original_etas[0]
    if disable_inner_update:
        for writer in writers:
            writer.ttt.eta_base = 0.0
    try:
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            (
                memory_embeddings,
                memory_mask,
                handoff_embeddings,
                handoff_mask,
                raw_embeddings,
                raw_mask,
                metrics,
            ) = model._replay_shared_timeline(
                tensor("embeddings"),
                tensor("valid_mask", torch.bool),
                tensor("token_kinds", torch.long),
                tensor("turn_ids", torch.long),
                tensor("segment_ids", torch.long),
                tensor("order_ids", torch.long),
                tensor("oracle_mask", torch.bool),
            )
            visible_embeddings, visible_mask = model.compose_visible_prefix(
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
    diagnostics = {
        name: float(value.detach().float().item())
        for name, value in metrics.items()
        if torch.is_tensor(value) and value.numel() == 1
    }
    diagnostics.update(
        {
            "trained_eta_base": original_eta,
            "effective_eta_base": 0.0 if disable_inner_update else original_eta,
            "visible_prefix_tokens": float(visible_mask.sum().item()),
            "timeline_tokens": float(
                torch.as_tensor(payload["valid_mask"]).sum().item()
            ),
            "oracle_input_tokens": float(
                torch.as_tensor(payload["oracle_mask"]).sum().item()
            ),
        }
    )
    return visible_embeddings.detach(), visible_mask.detach(), diagnostics


def _cache_length(cache: Any) -> int:
    if callable(getattr(cache, "get_seq_length", None)):
        return int(cache.get_seq_length())
    if isinstance(cache, (tuple, list)) and cache:
        first = cache[0]
        if isinstance(first, (tuple, list)) and first:
            return int(first[0].shape[-2])
    raise TypeError("Could not determine the autoregressive KV-cache length")


@torch.inference_mode()
def generate_from_visible(
    model: Any,
    tokenizer: Any,
    visible_embeddings: torch.Tensor,
    visible_mask: torch.Tensor,
    *,
    max_answer_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Prefill the final visible state once, then decode from its KV cache."""

    assistant_header = tokenize(
        tokenizer,
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    ).unsqueeze(0).to(device)
    attention_mask = torch.ones_like(assistant_header)
    insertion_positions = torch.zeros(1, dtype=torch.long, device=device)
    plan = model.prefix_packer.make_plan(
        attention_mask,
        visible_mask,
        insertion_positions,
        # The adapter already places delimiters around committed memory only.
        include_delimiters=False,
    )
    model.last_prefix_plan = plan
    kwargs = model._expand_model_fields(
        {
            "input_ids": assistant_header,
            "attention_mask": attention_mask,
            "use_cache": True,
            "return_dict": True,
        },
        plan,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_started = time.perf_counter()
    output = model._call_with_prefix(
        kwargs,
        visible_embeddings,
        visible_mask,
        plan,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_seconds = time.perf_counter() - prefill_started
    cache = output.past_key_values
    if cache is None:
        raise RuntimeError("LongMemEval prefill did not return a KV cache")

    eot_id = int(tokenizer.convert_tokens_to_ids("<|eot_id|>"))
    start_header_id = int(
        tokenizer.convert_tokens_to_ids("<|start_header_id|>")
    )
    output_ids: list[int] = []
    stop_reason = "max_answer_tokens"
    decode_started = time.perf_counter()
    for _ in range(max_answer_tokens):
        token_id = int(output.logits[0, -1].float().argmax().item())
        if token_id == start_header_id:
            stop_reason = "next_header"
            break
        output_ids.append(token_id)
        if token_id == eot_id:
            stop_reason = "eot"
            break
        next_id = torch.tensor([[token_id]], dtype=torch.long, device=device)
        next_length = _cache_length(cache) + 1
        output = model.runtime_decode(
            input_ids=next_id,
            attention_mask=torch.ones(
                1, next_length, dtype=torch.long, device=device
            ),
            past_key_values=cache,
            return_dict=True,
        )
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("Autoregressive decode dropped the KV cache")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_seconds = time.perf_counter() - decode_started
    prediction = " ".join(
        tokenizer.decode(output_ids, skip_special_tokens=True).split()
    )
    return {
        "prediction": prediction,
        "responded": bool(prediction),
        "generated_token_count": len(output_ids),
        "stop_reason": stop_reason,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "prefill_tokens": int(plan.packed_lengths[0].item()),
        "kv_cache_tokens": _cache_length(cache),
    }


def main() -> None:
    args = parse_args()
    if args.offset < 0 or args.limit is not None and args.limit <= 0:
        raise ValueError("offset must be non-negative and limit must be positive")
    if args.max_answer_tokens <= 0:
        raise ValueError("max-answer-tokens must be positive")
    device = torch.device(args.device)
    model_args = argparse.Namespace(
        config=str(args.config.resolve()),
        model_kind="memory",
        memory_checkpoint=str(args.memory_checkpoint.resolve()),
        attention_backend=args.attention_backend,
        device=args.device,
    )
    config, model, components, _ = build_model(model_args)
    # Commit policy belongs to the checkpoint config and shared RAW/HANDOFF
    # runtime. Both fixed_write and handoff_full use this same causal rollout;
    # rejecting fixed_write here prevented evaluation before the first sample.
    upstream_utils = _load_upstream_module(
        "_salmonn_omni_longmemeval_causal_utils",
        Path(config.upstream.source_dir).resolve() / "utils.py",
    )
    embed_tokens = upstream_utils._get_decoder_embed_tokens(model.base_model)
    with Path(config.upstream.architecture_config).resolve().open(
        "r", encoding="utf-8"
    ) as stream:
        architecture = json.load(stream)
    delta = float(architecture["data_args"].get("delta", 0.08))
    fbank = Fbank(FbankConfig(num_mel_bins=128))
    plan = json.loads(args.speech_plan.resolve().read_text(encoding="utf-8"))
    stop = len(plan) if args.limit is None else min(len(plan), args.offset + args.limit)
    selected = plan[args.offset:stop]
    if not selected:
        raise ValueError("Selected LongMemEval range is empty")
    output_path = args.output_jsonl.resolve()
    completed = read_completed(output_path)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    # ABLATION INTERFACE: the eta=0 control retains the same memory read/commit path.
    disable_inner_update = args.memory_prefix_mode == "ttt_no_inner_update"
    if not args.no_warmup and any(str(row['question_id']) not in completed for row in selected):
        from salmonn_omni_ttt.runtime.warmup import prepare_rollout_inference
        prepare_rollout_inference(model,components.tokenizer,prefix_mode=args.memory_prefix_mode,
            report_path=output_path.with_name(output_path.stem+'.warmup.json'))

    print(
        f"model={args.model_name} samples={len(selected)} "
        f"resume_completed={len(completed)} "
        f"mode={args.memory_prefix_mode} "
        f"commit_policy={config.memory.commit_policy} "
        f"raw={config.data.raw_history_tokens} "
        f"handoff={config.data.handoff_history_tokens}",
        flush=True,
    )
    for position, sample in enumerate(selected, start=1):
        question_id = str(sample["question_id"])
        if question_id in completed:
            continue
        started = time.perf_counter()
        exchanges, query_path, _ = stage_sample_audio(
            sample,
            args.audio_root.resolve(),
            args.work_dir.resolve(),
        )
        plan_row, recent_row = causal_rows(sample, exchanges, query_path)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            payload = materialize_conv_v2_timeline(
                plan_row,
                recent_row,
                components.tokenizer,
                model.base_model,
                embed_tokens,
                fbank,
                delta,
                device,
                include_dense_state=True,
                oracle_fallback="none",
                simple_mode_echo_ratio=float(config.data.simple_mode_echo_ratio),
            )
            visible, visible_mask, memory = replay_visible_history(
                model,
                payload,
                device,
                disable_inner_update=disable_inner_update,
            )
            generation = generate_from_visible(
                model,
                components.tokenizer,
                visible,
                visible_mask,
                max_answer_tokens=args.max_answer_tokens,
                device=device,
            )
        record = {
            "schema_version": "salmonn_omni_longmemeval_causal_rollout_v1",
            "status": "ok",
            "model_name": args.model_name,
            "model_kind": "memory",
            "memory_prefix_mode": args.memory_prefix_mode,
            "checkpoint": str(args.memory_checkpoint.resolve()),
            "question_id": question_id,
            "question_type": sample["question_type"],
            "is_abstention": bool(sample["is_abstention"]),
            "question": sample["question"],
            "reference_answer": sample["answer"],
            "hypothesis": generation["prediction"],
            "source_sessions": int(sample["source_session_count"]),
            "total_exchanges": len(exchanges),
            "memory": memory,
            "generation": generation,
            "elapsed_seconds": time.perf_counter() - started,
        }
        append_jsonl(output_path, record)
        shutil.rmtree(
            args.work_dir.resolve() / safe_name(question_id),
            ignore_errors=True,
        )
        del payload, visible, visible_mask
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[{position}/{len(selected)}] {question_id}: "
            f"prediction={generation['prediction']!r} "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

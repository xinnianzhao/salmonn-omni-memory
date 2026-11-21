#!/usr/bin/env python3
"""Materialize history-plus-query timelines with frozen SALMONN-Omni connectors."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torchaudio
from lhotse import Fbank, FbankConfig
from safetensors.torch import save_file

from salmonn_omni_ttt.config import load_experiment_config
from salmonn_omni_ttt.data.serialization import TimelineTokenKind
from salmonn_omni_ttt.integration.upstream import _load_architecture_arguments
from salmonn_omni_ttt.memory.types import MemoryModality, MemoryRole
from salmonn_omni_ttt.runtime.session import simulate_timeline_allocation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--output-timeline-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--query-json",
        type=Path,
        required=True,
        help=(
            "Aligned causal-answer source JSON. Its final user turn is appended "
            "to the timeline and its gold assistant answer is excluded."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--storage-format",
        choices=("pt", "safetensors"),
        default="pt",
        help="Store one PT file per sample or grouped safetensors shards.",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=100,
        help="Number of samples in each safetensors file.",
    )
    parser.add_argument("--part-index", type=int, default=0)
    parser.add_argument("--part-count", type=int, default=1)
    return parser.parse_args()


def default_output_manifest(plan: Path) -> Path:
    suffix = ".memory_plan.jsonl"
    if not plan.name.endswith(suffix):
        raise ValueError(
            f"--output-manifest is required when plan does not end in {suffix!r}"
        )
    return plan.with_name(plan.name[: -len(suffix)] + ".timeline.jsonl")


def install_disabled_cosyvoice_import() -> None:
    """Allow utils.py to import while explicitly disabling the unused TTS path."""

    class DisabledCosyVoice:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("CosyVoice must stay disabled during memory extraction")

    cosyvoice_package = types.ModuleType("cosyvoice")
    cosyvoice_package.__path__ = []
    cli_package = types.ModuleType("cosyvoice.cli")
    cli_package.__path__ = []
    cosyvoice_module = types.ModuleType("cosyvoice.cli.cosyvoice")
    cosyvoice_module.CosyVoice2 = DisabledCosyVoice
    sys.modules.setdefault("cosyvoice", cosyvoice_package)
    sys.modules.setdefault("cosyvoice.cli", cli_package)
    sys.modules.setdefault("cosyvoice.cli.cosyvoice", cosyvoice_module)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Plan line {line_number} is not an object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def save_safetensors_shard(
    path: Path,
    tensors: dict[str, torch.Tensor],
    overwrite: bool,
) -> None:
    """Atomically save one grouped memory shard without partial visibility."""

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {path}; pass --overwrite explicitly"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(
        {name: value.contiguous() for name, value in tensors.items()},
        str(temporary),
    )
    temporary.replace(path)


def load_frozen_model(
    config_path: Path,
    device: torch.device,
) -> tuple[Any, Any, Any, float]:
    config = load_experiment_config(str(config_path))
    source_dir = str(Path(config.upstream.source_dir).expanduser().resolve())
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    install_disabled_cosyvoice_import()
    import utils as upstream_utils

    model_args, data_args = _load_architecture_arguments(config)
    model_args.speech_synthesizer_type = "none"
    data_args.rev_noise_ratio = 0.0
    data_args.random_echo = False
    data_args.random_echo_v2 = False
    tokenizer, model = upstream_utils.load_model(model_args, data_args)
    model.requires_grad_(False)
    model.eval()
    model.to(device)
    embed_tokens = upstream_utils._get_decoder_embed_tokens(model)
    return tokenizer, model, embed_tokens, float(data_args.delta)


def prepare_audio(path: Path) -> tuple[torch.Tensor, int]:
    audio, sample_rate = torchaudio.load(path)
    if sample_rate != 16000:
        audio = torchaudio.functional.resample(audio, sample_rate, 16000)
        sample_rate = 16000
    return audio[:1].contiguous(), sample_rate


def allocate_chunk_tokens(
    total_tokens: int,
    total_frames: int,
    chunk_frames: int,
) -> list[int]:
    """Preserve the exact speech-token count across chronological chunks."""

    if total_tokens <= 0 or total_frames <= 0 or chunk_frames <= 0:
        raise ValueError("Speech token and frame counts must be positive")
    boundaries = list(range(0, total_frames, chunk_frames)) + [total_frames]
    allocations = []
    previous_tokens = 0
    for boundary in boundaries[1:]:
        cumulative_tokens = round(total_tokens * boundary / total_frames)
        allocations.append(cumulative_tokens - previous_tokens)
        previous_tokens = cumulative_tokens
    if sum(allocations) != total_tokens or any(value < 0 for value in allocations):
        raise RuntimeError("Chunk allocation did not preserve speech tokens")
    return allocations


def iter_encoded_audio(
    model: Any,
    fbank: Fbank,
    path: Path,
    delta: float,
    device: torch.device,
    *,
    replace_with_silence: bool = False,
    waveform_scale: float = 1.0,
    max_chunk_seconds: float = 30.0,
    chunks_per_encoder_batch: int = 8,
    train_speech_adapter: bool = False,
):
    """Yield bounded encoder batches without retaining full-turn embeddings.

    Reuse the established per-turn waveform/Fbank and 30s chunk boundaries,
    including exact token allocations. This is file-fed streaming, not a live
    microphone frontend: CPU waveform/Fbank storage is still per turn.
    No grad/eval context may remain active across a yield: the consumer can be
    a differentiable TTT writer. Frozen frontend dropout is deterministic.
    """

    if max_chunk_seconds <= 0 or chunks_per_encoder_batch <= 0:
        raise ValueError("Audio chunk sizes must be positive")
    if waveform_scale < 0.0:
        raise ValueError("waveform_scale must be non-negative")
    if replace_with_silence and waveform_scale != 1.0:
        raise ValueError(
            "replace_with_silence and waveform_scale cannot both be set"
        )
    audio, sample_rate = prepare_audio(path)
    duration = audio.shape[1] / sample_rate
    if replace_with_silence:
        audio = torch.zeros_like(audio)
    elif waveform_scale != 1.0:
        audio = audio * waveform_scale
    n_speech_tokens = max(1, int(duration // delta))
    features = fbank.extract(audio.squeeze(0), sampling_rate=sample_rate)
    total_frames = int(features.shape[0])
    max_chunk_frames = max(
        1,
        int(
            round(
                max_chunk_seconds
                * total_frames
                / max(duration, torch.finfo(torch.float32).eps)
            )
        ),
    )
    allocations = allocate_chunk_tokens(
        n_speech_tokens,
        total_frames,
        max_chunk_frames,
    )
    chunks = [
        features[start : start + max_chunk_frames]
        for start in range(0, total_frames, max_chunk_frames)
    ]
    if len(chunks) != len(allocations):
        raise RuntimeError("Audio chunks and token allocations disagree")
    encoded_count = 0
    for batch_start in range(0, len(chunks), chunks_per_encoder_batch):
        batch_chunks = chunks[batch_start : batch_start + chunks_per_encoder_batch]
        batch_allocations = allocations[
            batch_start : batch_start + chunks_per_encoder_batch
        ]
        longest = max(int(chunk.shape[0]) for chunk in batch_chunks)
        padded = features.new_zeros(
            len(batch_chunks), longest, *features.shape[1:]
        )
        lengths = torch.tensor(
            [chunk.shape[0] for chunk in batch_chunks],
            dtype=torch.long,
            device=device,
        )
        for chunk_index, chunk in enumerate(batch_chunks):
            padded[chunk_index, : chunk.shape[0]] = chunk
        padded = padded.to(device)
        modes = [(module, module.training) for module in model.modules()] if hasattr(model, 'modules') else []
        try:
            for module, _ in modes:
                module.training = False
            # ABLATION: frozen encoder inputs/parameters create no encoder
            # autograd graph; the existing LayerNorm/MLP after it retain theirs.
            # The context MUST end before yield, so TTT owns its grad mode.
            track_adapter = train_speech_adapter and torch.is_grad_enabled()
            if track_adapter and any(p.requires_grad for p in model.speech_encoder.parameters()):
                raise RuntimeError("Streaming adapter training requires a frozen speech encoder")
            with torch.set_grad_enabled(track_adapter):
                encoded = model.encode_speech(
                    padded,
                    lengths,
                    torch.zeros_like(padded),
                    lengths.clone(),
                    batch_allocations,
                )
                encoded = (encoded.to(dtype=torch.bfloat16) if track_adapter
                           else encoded.detach().to(device='cpu', dtype=torch.bfloat16))
        finally:
            for module, training in modes:
                module.training = training
        if encoded.shape != (sum(batch_allocations), model.config.hidden_size):
            raise RuntimeError(f'Unexpected encoder block shape for {path}')
        encoded_count += encoded.shape[0]
        yield encoded, min(duration, max_chunk_seconds), n_speech_tokens
    if encoded_count != n_speech_tokens:
        raise RuntimeError(f'Encoder token allocation changed for {path}')


@torch.inference_mode()
def encode_user_audio(model, fbank, path, delta, device, **kwargs):
    """SIDECAR INTERFACE: materialize the same bounded encoder iterator."""
    blocks = list(iter_encoded_audio(model, fbank, path, delta, device, **kwargs))
    return torch.cat([b[0] for b in blocks], dim=0), blocks[0][1]


@torch.inference_mode()
def embed_token_ids(
    embed_tokens: Any,
    token_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    return embed_tokens(ids).detach().to(device="cpu", dtype=torch.bfloat16)


def append_fields(
    output: dict[str, list[torch.Tensor]],
    embeddings: torch.Tensor,
    modality: MemoryModality,
    role: MemoryRole,
    turn_id: int,
    segment_id: int,
    oracle: bool = False,
) -> None:
    length = embeddings.shape[0]
    output["embeddings"].append(embeddings)
    output["modality_ids"].append(torch.full((length,), int(modality)))
    output["role_ids"].append(torch.full((length,), int(role)))
    output["turn_ids"].append(torch.full((length,), turn_id))
    output["segment_ids"].append(torch.full((length,), segment_id))
    output["oracle_mask"].append(torch.full((length,), oracle, dtype=torch.bool))
    if modality == MemoryModality.AUDIO:
        kind = (
            TimelineTokenKind.USER_AUDIO
            if role == MemoryRole.USER
            else TimelineTokenKind.ASSISTANT_PLAYBACK_CLOCK
        )
    elif modality == MemoryModality.TEXT:
        kind = TimelineTokenKind.ASSISTANT_TEXT
    elif modality == MemoryModality.BOUNDARY:
        kind = TimelineTokenKind.TURN_BOUNDARY
    else:
        kind = TimelineTokenKind.DENSE_STATE
    output["token_kinds"].append(torch.full((length,), int(kind)))


def evidence_roles_for_turn(
    row: dict[str, Any],
    turn: dict[str, Any],
    turn_id: int,
    oracle_fallback: str,
) -> set[str]:
    """Resolve which roles in a turn contain blueprint-annotated evidence."""

    roles: set[str] = set()
    explicit = row.get("oracle_evidence", [])
    if isinstance(explicit, list):
        for item in explicit:
            if not isinstance(item, dict):
                continue
            if int(item.get("turn_id", -1)) == turn_id:
                role = str(item.get("role", "")).lower()
                if role in {"user", "assistant"}:
                    roles.add(role)
    oracle_turn_ids = {int(value) for value in row.get("oracle_turn_ids", [])}
    if turn_id in oracle_turn_ids:
        roles.update(("user", "assistant"))
    if bool(turn.get("user_is_evidence", False)):
        roles.add("user")
    if bool(turn.get("assistant_is_evidence", False)):
        roles.add("assistant")
    if not roles and oracle_fallback == "assistant_text":
        roles.add("assistant")
    elif not roles and oracle_fallback == "all_content":
        roles.update(("user", "assistant"))
    return roles


def token_ids(tokenizer: Any, text: str) -> list[int]:
    """Tokenize one exact conv_v2 control or content string."""

    return list(
        tokenizer(
            text,
            padding=False,
            return_token_type_ids=False,
            add_special_tokens=False,
        )["input_ids"]
    )


def append_token_sequence(
    output: dict[str, list[torch.Tensor]],
    embed_tokens: Any,
    ids: list[int],
    modality: MemoryModality,
    role: MemoryRole,
    turn_id: int,
    segment_id: int,
    device: torch.device,
    oracle: bool = False,
) -> None:
    """Append decoder-token embeddings with aligned memory metadata."""

    if not ids:
        return
    append_fields(
        output,
        embed_token_ids(embed_tokens, ids, device),
        modality,
        role,
        turn_id,
        segment_id,
        oracle=oracle,
    )


def combined_conv_v2_turns(
    row: dict[str, Any],
    recent_row: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Construct complete history followed by the current query only."""

    old_turns = row.get("old_turns")
    if not isinstance(old_turns, list) or not old_turns:
        raise ValueError(f"{row.get('id')}: old_turns must be a non-empty list")
    turns = [dict(turn) for turn in old_turns]
    max_old_turn = int(row.get("max_turn_id", turns[-1].get("turn_id", len(turns))))
    if str(recent_row.get("id")) != str(row.get("id")):
        raise ValueError(f"{row.get('id')}: recent-history row ID mismatch")
    recent_turns = recent_row.get("text")
    if not isinstance(recent_turns, list):
        raise ValueError(f"{row.get('id')}: recent conv_v2 row has no text turns")
    if not recent_turns:
        raise ValueError(f"{row.get('id')}: recent conv_v2 row is empty")
    for offset, turn in enumerate(recent_turns[:-1], start=1):
        value = dict(turn)
        value["turn_id"] = max_old_turn + offset
        turns.append(value)
    query_source = recent_turns[-1]
    for field in ("user", "user_path"):
        if not str(query_source.get(field, "")).strip():
            raise ValueError(f"{row.get('id')}: final query lacks {field}")
    turns.append(
        {
            "user": query_source["user"],
            "user_path": query_source["user_path"],
            "turn_id": max_old_turn + len(recent_turns),
            "_timeline_query_only": True,
        }
    )
    return turns, max_old_turn


def materialize_conv_v2_timeline(
    row: dict[str, Any],
    recent_row: dict[str, Any],
    tokenizer: Any,
    model: Any,
    embed_tokens: Any,
    fbank: Fbank,
    delta: float,
    device: torch.device,
    include_dense_state: bool,
    oracle_fallback: str,
    simple_mode_echo_ratio: float = 0.0,
) -> dict[str, Any]:
    """Reconstruct a deterministic conv_v2 audio/text token timeline.

    The timeline contains speech-encoder outputs for the authoritative user
    environment recording and echo-scaled assistant-only playback, plus
    assistant content, native role/turn tokens, and dense state tokens. It is
    built through the complete current query but stops before the assistant
    header and gold answer. No old/raw boundary is materialized; runtime
    position eviction owns that decision.
    """

    if not include_dense_state:
        raise ValueError(
            "conv_v2_timeline extraction must retain dense states in the sidecar; "
            "the training setup may filter them afterwards"
        )
    if not 0.0 <= simple_mode_echo_ratio <= 1.0:
        raise ValueError("simple_mode_echo_ratio must be in [0, 1]")
    turns, max_old_turn = combined_conv_v2_turns(row, recent_row)
    fields: dict[str, list[torch.Tensor]] = {
        "embeddings": [],
        "modality_ids": [],
        "role_ids": [],
        "turn_ids": [],
        "segment_ids": [],
        "oracle_mask": [],
        "token_kinds": [],
    }
    think_id = tokenizer.convert_tokens_to_ids("<|think|>")
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if think_id is None or think_id < 0 or eot_id is None or eot_id < 0:
        raise ValueError("conv_v2 timeline requires <|think|> and <|eot_id|>")
    state_embedding = embed_token_ids(embed_tokens, [int(think_id)], device)
    begin_ids = token_ids(tokenizer, "<|begin_of_text|>")
    user_header_ids = token_ids(
        tokenizer,
        "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>",
    )
    assistant_header_ids = token_ids(
        tokenizer,
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    )
    end_of_speech_ids = token_ids(tokenizer, "<|end_of_speech|>")
    max_audio_seconds = 0.0
    query_start_position: int | None = None

    first_turn_id = int(turns[0].get("turn_id", 1))
    append_token_sequence(
        fields,
        embed_tokens,
        begin_ids,
        MemoryModality.BOUNDARY,
        MemoryRole.SYSTEM,
        first_turn_id,
        0,
        device,
    )

    for local_index, turn in enumerate(turns, start=1):
        turn_id = int(turn.get("turn_id", local_index))
        evidence_roles = (
            evidence_roles_for_turn(row, turn, turn_id, oracle_fallback)
            if turn_id <= max_old_turn
            else set()
        )
        user_segment = 2 * turn_id
        assistant_segment = user_segment + 1
        query_only = bool(turn.get("_timeline_query_only", False))
        if query_only:
            if query_start_position is not None:
                raise ValueError("A timeline can contain only one current query")
            query_start_position = sum(
                int(chunk.shape[0]) for chunk in fields["embeddings"]
            )
        # user_path is the authoritative environment recording.  In
        # particular, real_overlap=true means it already contains both
        # speakers, so it must never receive an additional assistant echo.
        user_audio, user_seconds = encode_user_audio(
            model, fbank, Path(turn["user_path"]), delta, device
        )
        max_audio_seconds = max(max_audio_seconds, user_seconds)
        assistant_text_ids = (
            []
            if query_only
            else token_ids(tokenizer, str(turn.get("assistant") or ""))
        )
        assistant_path = (
            "" if query_only else str(turn.get("assistant_path") or "").strip()
        )
        if not query_only and assistant_path:
            # assistant_path is the following assistant-only playback span in
            # the conv_ttt schema.  Encode its deterministic echo into the
            # single simple-mode environment clock.  This is distinct from an
            # earlier real-overlap span already stored in user_path.
            assistant_audio, assistant_seconds = encode_user_audio(
                model,
                fbank,
                Path(assistant_path),
                delta,
                device,
                waveform_scale=simple_mode_echo_ratio,
            )
            max_audio_seconds = max(
                max_audio_seconds, user_seconds, assistant_seconds
            )
            # conv_ttt keeps the conv_v2 interleaving contract but does not
            # assume that a short/overlapped assistant waveform has enough
            # speech-clock positions for every known lexical token.  The
            # the assistant waveform is an echo-scaled clock, so right-pad
            # only that placeholder clock when text + EOS would
            # otherwise be truncated.  The real audio duration remains in
            # assistant_seconds/max_audio_seconds for chunk-limit auditing.
            required_assistant_blocks = max(2, len(assistant_text_ids) + 2)
            missing_blocks = required_assistant_blocks - assistant_audio.shape[0]
            if missing_blocks > 0:
                assistant_audio = torch.cat(
                    (
                        assistant_audio,
                        state_embedding.expand(missing_blocks, -1).clone(),
                    ),
                    dim=0,
                )
        elif not query_only:
            # LongMemEval provides TTS for user turns only. Its established
            # rollout represents known assistant history as lexical tokens on
            # a silence timeline of len(text + EOT) + 2 blocks. Setup 4 does
            # not write these placeholder embeddings into TTT, but retaining
            # the positions preserves causal raw-eviction timing.
            assistant_blocks = max(2, len(assistant_text_ids) + 2)
            assistant_audio = state_embedding.expand(
                assistant_blocks, -1
            ).clone()
            assistant_seconds = assistant_blocks * delta
            max_audio_seconds = max(max_audio_seconds, user_seconds)

        append_fields(
            fields,
            user_audio[:1],
            MemoryModality.AUDIO,
            MemoryRole.USER,
            turn_id,
            user_segment,
            oracle="user" in evidence_roles,
        )
        append_token_sequence(
            fields,
            embed_tokens,
            user_header_ids,
            MemoryModality.BOUNDARY,
            MemoryRole.USER,
            turn_id,
            user_segment,
            device,
        )
        for position in range(1, user_audio.shape[0]):
            append_fields(
                fields,
                user_audio[position : position + 1],
                MemoryModality.AUDIO,
                MemoryRole.USER,
                turn_id,
                user_segment,
                oracle="user" in evidence_roles,
            )
            append_fields(
                fields,
                state_embedding,
                MemoryModality.STATE,
                MemoryRole.ASSISTANT,
                turn_id,
                user_segment,
            )

        # The current query participates in RAW eviction and can itself reach
        # HANDOFF/TTT when long. Its assistant response is never materialized.
        if query_only:
            continue

        append_token_sequence(
            fields,
            embed_tokens,
            assistant_header_ids,
            MemoryModality.BOUNDARY,
            MemoryRole.ASSISTANT,
            turn_id,
            assistant_segment,
            device,
        )
        for position in range(assistant_audio.shape[0]):
            append_fields(
                fields,
                assistant_audio[position : position + 1],
                MemoryModality.AUDIO,
                MemoryRole.ASSISTANT,
                turn_id,
                assistant_segment,
            )
            if position < len(assistant_text_ids):
                append_token_sequence(
                    fields,
                    embed_tokens,
                    [assistant_text_ids[position]],
                    MemoryModality.TEXT,
                    MemoryRole.ASSISTANT,
                    turn_id,
                    assistant_segment,
                    device,
                    oracle="assistant" in evidence_roles,
                )
            elif position == assistant_audio.shape[0] - 1:
                append_token_sequence(
                    fields,
                    embed_tokens,
                    end_of_speech_ids,
                    MemoryModality.BOUNDARY,
                    MemoryRole.ASSISTANT,
                    turn_id,
                    assistant_segment,
                    device,
                )
                append_fields(
                    fields,
                    state_embedding,
                    MemoryModality.STATE,
                    MemoryRole.ASSISTANT,
                    turn_id,
                    assistant_segment,
                )
            elif position == len(assistant_text_ids):
                append_token_sequence(
                    fields,
                    embed_tokens,
                    [int(eot_id)],
                    MemoryModality.BOUNDARY,
                    MemoryRole.ASSISTANT,
                    turn_id,
                    assistant_segment,
                    device,
                )
            else:
                append_fields(
                    fields,
                    state_embedding,
                    MemoryModality.STATE,
                    MemoryRole.ASSISTANT,
                    turn_id,
                    assistant_segment,
                )

    if query_start_position is None:
        raise ValueError("A history_and_query timeline requires a current query")
    payload = {key: torch.cat(chunks, dim=0) for key, chunks in fields.items()}
    payload["valid_mask"] = torch.ones(payload["embeddings"].shape[0], dtype=torch.bool)
    payload["order_ids"] = torch.arange(payload["embeddings"].shape[0])
    payload["max_audio_chunk_seconds"] = max_audio_seconds
    payload["source_id"] = str(row["id"])
    payload["query_start_position"] = query_start_position
    payload["filter_policy"] = "conv_v2_history_and_query_causal_timeline"
    payload["assistant_audio_policy"] = (
        "simple_mode_echo_visible_nonwrite_or_text_length_state_placeholder"
    )
    payload["simple_mode_echo_ratio"] = float(simple_mode_echo_ratio)
    payload["assistant_echo_ttt_write"] = False
    payload["oracle_policy"] = (
        "explicit_evidence_annotations"
        if oracle_fallback == "none"
        else f"p0_fallback:{oracle_fallback}"
    )
    return payload


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    plan_path = args.plan.expanduser().resolve()
    output_manifest = (
        args.output_manifest.expanduser().resolve()
        if args.output_manifest
        else default_output_manifest(plan_path)
    )
    output_memory_dir = (
        args.output_timeline_dir.expanduser().resolve()
        if args.output_timeline_dir
        else output_manifest.parent / "memory"
    )
    config = load_experiment_config(str(config_path))
    if args.part_count <= 0 or not 0 <= args.part_index < args.part_count:
        raise ValueError("part-index must be in [0, part-count)")
    if args.samples_per_shard <= 0:
        raise ValueError("samples-per-shard must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA memory extraction requested but no GPU is visible")

    all_rows = read_jsonl(plan_path)
    if args.max_samples is not None:
        all_rows = all_rows[: args.max_samples]
    rows = [
        row
        for position, row in enumerate(all_rows)
        if position % args.part_count == args.part_index
    ]
    recent_rows = json.loads(
        args.query_json.expanduser().resolve().read_text(encoding="utf-8")
    )
    if not isinstance(recent_rows, list):
        raise TypeError("--query-json must contain a JSON array")
    tokenizer, model, embed_tokens, delta = load_frozen_model(config_path, device)
    fbank = Fbank(FbankConfig(num_mel_bins=128))
    manifest_rows = []
    safetensors_buffer: dict[str, torch.Tensor] = {}
    safetensors_sample_count = 0
    safetensors_shard_index = 0

    def current_safetensors_path() -> Path:
        return (
            output_memory_dir
            / f"part_{args.part_index:03d}"
            / f"memory_{safetensors_shard_index:05d}.safetensors"
        )

    def flush_safetensors() -> None:
        nonlocal safetensors_buffer
        nonlocal safetensors_sample_count
        nonlocal safetensors_shard_index
        if not safetensors_buffer:
            return
        save_safetensors_shard(
            current_safetensors_path(),
            safetensors_buffer,
            args.overwrite,
        )
        safetensors_buffer = {}
        safetensors_sample_count = 0
        safetensors_shard_index += 1

    for output_index, row in enumerate(rows):
        sample_index = int(row["index"])
        if args.storage_format == "safetensors":
            output_path = current_safetensors_path()
        else:
            output_path = (
                output_memory_dir / str(row["split"]) / f"{sample_index:06d}.pt"
            )
        try:
            relative_path = output_path.relative_to(output_manifest.parent)
        except ValueError:
            relative_path = output_path
        if (
            args.storage_format == "pt"
            and output_path.exists()
            and not args.overwrite
        ):
            raise FileExistsError(
                f"Refusing to overwrite {output_path}; pass --overwrite explicitly"
            )
        recent_row = recent_rows[sample_index]
        payload = materialize_conv_v2_timeline(
            row,
            recent_row,
            tokenizer,
            model,
            embed_tokens,
            fbank,
            delta,
            device,
            True,
            "none",
            config.data.simple_mode_echo_ratio,
        )
        if payload["max_audio_chunk_seconds"] > config.data.audio_chunk_seconds:
            raise ValueError(f"{row['id']}: audio chunk exceeds the configured limit")
        timeline_tokens = int(payload["embeddings"].shape[0])
        write_kinds = {
            int(TimelineTokenKind.USER_AUDIO),
            int(TimelineTokenKind.ASSISTANT_TEXT),
            int(TimelineTokenKind.TURN_BOUNDARY),
        }
        retain_state_tokens = config.memory.retain_state_tokens_override
        if retain_state_tokens is None:
            retain_state_tokens = config.setup.spec.retain_state_tokens
        if retain_state_tokens:
            write_kinds.add(int(TimelineTokenKind.DENSE_STATE))
        allocation = simulate_timeline_allocation(
            payload["token_kinds"].tolist(),
            raw_history_tokens=config.data.raw_history_tokens,
            handoff_history_tokens=config.data.handoff_history_tokens,
            minibatch_tokens=config.memory.ttt_minibatch_tokens,
            compression_step_tokens=config.memory.compression_step_tokens,
            commit_policy=config.memory.commit_policy,
            write_kind_ids=write_kinds,
        )
        evicted_write_tokens = allocation.moved_write_tokens
        committed_write_tokens = allocation.committed_write_tokens
        record = {
            "index": sample_index,
            "id": row["id"],
            "timeline_path": str(relative_path),
            "timeline_scope": "history_and_query",
            "upstream_sample_scope": "causal_answer_only",
            "timeline_tokens": timeline_tokens,
            "query_start_position": int(payload["query_start_position"]),
            "history_timeline_tokens": int(payload["query_start_position"]),
            "query_timeline_tokens": (
                timeline_tokens - int(payload["query_start_position"])
            ),
            "allocator_version": "fixed_windows_v4_commit_policy",
            "uncompressed_history_tokens": (
                config.data.uncompressed_history_tokens
            ),
            "raw_history_tokens": config.data.raw_history_tokens,
            "handoff_history_tokens": config.data.handoff_history_tokens,
            "compression_step_tokens": config.memory.compression_step_tokens,
            "ttt_minibatch_tokens": config.memory.ttt_minibatch_tokens,
            "commit_policy": config.memory.commit_policy,
            "final_handoff_positions": allocation.handoff_positions,
            "final_raw_positions": allocation.raw_positions,
            "peak_handoff_positions": allocation.peak_handoff_positions,
            "ttt_updates": allocation.ttt_updates,
            "handoff_boundary_commits": allocation.handoff_boundary_commits,
            "padded_ttt_minibatches": allocation.padded_ttt_minibatches,
            "padded_ttt_slots": allocation.padded_ttt_slots,
            "visibility_compactions": allocation.visibility_compactions,
            "evicted_write_tokens": evicted_write_tokens,
            "committed_write_tokens": committed_write_tokens,
            "user_audio_write_tokens": int(
                (payload["token_kinds"] == int(TimelineTokenKind.USER_AUDIO)).sum()
            ),
            "assistant_text_write_tokens": int(
                (
                    payload["token_kinds"]
                    == int(TimelineTokenKind.ASSISTANT_TEXT)
                ).sum()
            ),
            "boundary_write_tokens": int(
                (
                    payload["token_kinds"]
                    == int(TimelineTokenKind.TURN_BOUNDARY)
                ).sum()
            ),
            "dense_state_positions": int(
                (payload["token_kinds"] == int(TimelineTokenKind.DENSE_STATE)).sum()
            ),
            "retains_dense_state": bool(retain_state_tokens),
            "oracle_tokens": int(payload["oracle_mask"].sum()),
            "max_audio_chunk_seconds": float(
                payload["max_audio_chunk_seconds"]
            ),
            "sequence_layout": "conv_v2_history_and_query_causal_timeline",
            "filter_policy": str(payload["filter_policy"]),
            "simple_mode_echo_ratio": float(
                payload["simple_mode_echo_ratio"]
            ),
            "assistant_echo_ttt_write": bool(
                payload["assistant_echo_ttt_write"]
            ),
        }
        if args.storage_format == "safetensors":
            tensor_prefix = f"sample_{sample_index:06d}"
            for name, value in payload.items():
                if torch.is_tensor(value):
                    safetensors_buffer[f"{tensor_prefix}.{name}"] = value
            record["tensor_prefix"] = tensor_prefix
            safetensors_sample_count += 1
            manifest_rows.append(record)
            if safetensors_sample_count >= args.samples_per_shard:
                flush_safetensors()
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = output_path.with_suffix(".pt.tmp")
            torch.save(payload, temporary)
            temporary.replace(output_path)
            manifest_rows.append(record)
        print(
            json.dumps(
                {
                    "processed": output_index + 1,
                    "total": len(rows),
                    "id": row["id"],
                    "timeline_tokens": payload["embeddings"].shape[0],
                }
            ),
            flush=True,
        )
    flush_safetensors()
    write_jsonl(output_manifest, manifest_rows)
    print(f"Wrote sidecar manifest: {output_manifest}", flush=True)


if __name__ == "__main__":
    main()

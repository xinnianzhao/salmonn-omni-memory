"""Exact lexical-answer supervision for interleaved duplex sequences."""

from __future__ import annotations

from typing import Any, Sequence

import torch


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


def find_answer_token_mask(
    labels: torch.Tensor,
    target_token_ids: Sequence[int],
    ignored_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Locate the final exact answer token sequence in duplex labels."""

    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    target = [int(value) for value in target_token_ids]
    if not target:
        raise ValueError("The target answer token sequence is empty")
    ignored = {int(value) for value in ignored_token_ids}
    positions = [
        position
        for position, value in enumerate(labels.tolist())
        if value != -100 and value not in ignored
    ]
    filtered = [int(labels[position].item()) for position in positions]
    width = len(target)
    for start in range(len(filtered) - width, -1, -1):
        if filtered[start : start + width] == target:
            mask = torch.zeros_like(labels, dtype=torch.bool)
            mask[positions[start : start + width]] = True
            return mask

    # Duplex shift/state targets can appear between lexical targets. Recover
    # the final ordered answer subsequence while still rejecting reordering.
    for end in range(len(filtered) - 1, -1, -1):
        if filtered[end] != target[-1]:
            continue
        matched_positions = [positions[end]]
        cursor = end - 1
        for target_id in reversed(target[:-1]):
            while cursor >= 0 and filtered[cursor] != target_id:
                cursor -= 1
            if cursor < 0:
                break
            matched_positions.append(positions[cursor])
            cursor -= 1
        if len(matched_positions) == width:
            mask = torch.zeros_like(labels, dtype=torch.bool)
            mask[list(reversed(matched_positions))] = True
            return mask
    raise ValueError(
        "The target answer could not be aligned to the interleaved label sequence"
    )


def target_answer_token_mask(
    labels: torch.Tensor,
    target_answer: str,
    tokenizer: Any,
) -> torch.Tensor:
    """Select lexical answer tokens plus its terminal EOT target."""

    answer_ids = _tokenize(tokenizer, target_answer.strip() + "<|eot_id|>")
    retained_special = set(answer_ids)
    ignored_special = set(getattr(tokenizer, "all_special_ids", ()))
    control_tokens = (
        "<|listen|>",
        "<|speak|>",
        "<|think|>",
        "<|end_of_speech|>",
        "<|clause_sep|>",
        "<|end_of_clause|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
    )
    for token in control_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and int(token_id) >= 0:
            ignored_special.add(int(token_id))
    audio_pad_token = getattr(tokenizer, "audio_pad_token", None)
    if audio_pad_token:
        token_id = tokenizer.convert_tokens_to_ids(audio_pad_token)
        if token_id is not None and int(token_id) >= 0:
            ignored_special.add(int(token_id))
    ignored_special.difference_update(retained_special)
    return find_answer_token_mask(labels, answer_ids, sorted(ignored_special))


def assistant_suffix_start(
    input_ids: torch.Tensor,
    answer_mask: torch.Tensor,
    tokenizer: Any,
) -> int:
    """Find the assistant-header boundary preceding the supervised answer."""

    if input_ids.ndim != 1 or answer_mask.shape != input_ids.shape:
        raise ValueError("input_ids and answer_mask must be aligned 1-D tensors")
    answer_positions = torch.nonzero(answer_mask, as_tuple=False).flatten()
    if answer_positions.numel() == 0:
        raise ValueError("The supervised answer mask is empty")
    first_answer = int(answer_positions[0].item())
    header = _tokenize(
        tokenizer,
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    )
    if not header:
        raise ValueError("The assistant header token sequence is empty")
    values = [int(value) for value in input_ids.tolist()]
    candidates = [
        start
        for start in range(0, first_answer + 1)
        if values[start : start + len(header)] == header
        and start + len(header) <= first_answer
    ]
    if not candidates:
        raise ValueError(
            "Could not find the assistant header before the supervised answer"
        )
    return candidates[-1]

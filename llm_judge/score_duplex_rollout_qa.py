#!/usr/bin/env python3
"""Score duplex generative-QA rollouts with deterministic lexical metrics."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import string
from typing import Any, Iterable, Mapping
import unicodedata


ARTICLES = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    """Parse named prediction inputs and metric output destinations."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MODEL=JSONL",
        help="Repeat once per rollout model.",
    )
    parser.add_argument(
        "--judgment",
        action="append",
        default=[],
        metavar="MODEL=JSONL",
        help="Optional ContextDialog five-point judgments for each model.",
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--per-sample-jsonl")
    return parser.parse_args()


def parse_named_paths(values: Iterable[str]) -> list[tuple[str, Path]]:
    """Resolve unique MODEL=PATH command-line specifications."""

    result: list[tuple[str, Path]] = []
    names: set[str] = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected MODEL=PATH, received {value!r}")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        if not name or name in names:
            raise ValueError(f"Model names must be non-empty and unique: {name!r}")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        names.add(name)
        result.append((name, path))
    return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file and reject duplicate sample IDs."""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("id") or "").strip()
            if not sample_id or sample_id in seen:
                raise ValueError(f"Invalid or duplicate ID at {path}:{line_number}")
            seen.add(sample_id)
            rows.append(row)
    return rows


def normalize_answer(text: str) -> str:
    """Apply the standard SQuAD-style case, article, and punctuation folding."""

    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = "".join(" " if char in string.punctuation else char for char in value)
    value = ARTICLES.sub(" ", value)
    return " ".join(value.split())


def token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-token F1 after answer normalization."""

    prediction_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    if not prediction_tokens or not reference_tokens:
        return float(prediction_tokens == reference_tokens)
    common = Counter(prediction_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Compute token-level ROUGE-L F1 using longest common subsequence."""

    left = normalize_answer(prediction).split()
    right = normalize_answer(reference).split()
    if not left or not right:
        return float(left == right)
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0] * (len(right) + 1)
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current[index] = previous[index - 1] + 1
            else:
                current[index] = max(previous[index], current[index - 1])
        previous = current
    lcs = previous[-1]
    precision = lcs / len(left)
    recall = lcs / len(right)
    return 2 * precision * recall / (precision + recall) if lcs else 0.0


def ngrams(tokens: list[str], order: int) -> Counter[tuple[str, ...]]:
    """Count contiguous n-grams of one fixed order."""

    return Counter(
        tuple(tokens[index : index + order])
        for index in range(len(tokens) - order + 1)
    )


def sentence_bleu4(prediction: str, reference: str) -> float:
    """Compute smoothed sentence BLEU-4 for diagnostic per-sample use."""

    candidate = normalize_answer(prediction).split()
    target = normalize_answer(reference).split()
    if not candidate or not target:
        return 0.0
    precisions = []
    for order in range(1, 5):
        candidate_counts = ngrams(candidate, order)
        target_counts = ngrams(target, order)
        clipped = sum(
            min(count, target_counts[gram])
            for gram, count in candidate_counts.items()
        )
        total = sum(candidate_counts.values())
        precisions.append((clipped + 1.0) / (total + 1.0))
    brevity_penalty = (
        1.0
        if len(candidate) > len(target)
        else math.exp(1.0 - len(target) / len(candidate))
    )
    return brevity_penalty * math.exp(sum(math.log(p) for p in precisions) / 4)


def corpus_bleu4(rows: list[Mapping[str, Any]]) -> float:
    """Compute single-reference corpus BLEU-4 with clipped n-gram counts."""

    clipped = [0] * 4
    totals = [0] * 4
    candidate_length = 0
    reference_length = 0
    for row in rows:
        candidate = normalize_answer(str(row["prediction"])).split()
        reference = normalize_answer(str(row["reference_answer"])).split()
        candidate_length += len(candidate)
        reference_length += len(reference)
        for order in range(1, 5):
            candidate_counts = ngrams(candidate, order)
            reference_counts = ngrams(reference, order)
            clipped[order - 1] += sum(
                min(count, reference_counts[gram])
                for gram, count in candidate_counts.items()
            )
            totals[order - 1] += sum(candidate_counts.values())
    if candidate_length == 0:
        return 0.0
    precisions = [
        (match + 1.0) / (total + 1.0)
        for match, total in zip(clipped, totals)
    ]
    brevity_penalty = (
        1.0
        if candidate_length > reference_length
        else math.exp(1.0 - reference_length / candidate_length)
    )
    return brevity_penalty * math.exp(sum(math.log(p) for p in precisions) / 4)


def score_row(model_name: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Attach lexical and answer-span metrics to one rollout record."""

    prediction = str(row.get("prediction") or "")
    reference = str(row.get("reference_answer") or "")
    spans = [
        str(value)
        for value in row.get("answer_spans", [])
        if str(value).strip()
    ]
    normalized_prediction = normalize_answer(prediction)
    span_hits = [
        bool(normalize_answer(span))
        and normalize_answer(span) in normalized_prediction
        for span in spans
    ]
    return {
        "model_name": model_name,
        "id": row.get("id"),
        "taxonomy": row.get("taxonomy"),
        "status": row.get("status"),
        "responded": bool(prediction.strip()),
        "prediction": prediction,
        "reference_answer": reference,
        "exact_match": float(
            bool(normalized_prediction)
            and normalized_prediction == normalize_answer(reference)
        ),
        "token_f1": token_f1(prediction, reference),
        "rouge_l_f1": rouge_l_f1(prediction, reference),
        "sentence_bleu4": sentence_bleu4(prediction, reference),
        "all_answer_spans_recalled": float(bool(span_hits) and all(span_hits)),
        "any_answer_span_recalled": float(bool(span_hits) and any(span_hits)),
        "prediction_word_count": len(prediction.split()),
    }


def mean(values: list[float]) -> float:
    """Return a stable arithmetic mean for a possibly empty group."""

    return sum(values) / len(values) if values else 0.0


def mean_confidence_interval(values: list[float]) -> list[float] | None:
    """Return a normal-approximation 95% confidence interval for a mean."""

    if not values:
        return None
    average = sum(values) / len(values)
    if len(values) == 1:
        return [average, average]
    variance = sum((value - average) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance / len(values))
    return [average - margin, average + margin]


def aggregate(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate response and lexical QA metrics for one slice."""

    metric_names = (
        "exact_match",
        "token_f1",
        "rouge_l_f1",
        "sentence_bleu4",
        "all_answer_spans_recalled",
        "any_answer_span_recalled",
    )
    judge_scores = [
        float(row["judge_score"])
        for row in rows
        if row.get("judge_score") is not None
    ]
    judge_distribution = Counter(str(int(value)) for value in judge_scores)
    return {
        "samples": len(rows),
        "successful_rollouts": sum(row["status"] == "ok" for row in rows),
        "response_rate": mean([float(row["responded"]) for row in rows]),
        "judge_coverage": len(judge_scores) / len(rows) if rows else 0.0,
        "judge_mean_1_to_5": mean(judge_scores) if judge_scores else None,
        "judge_mean_95ci": mean_confidence_interval(judge_scores),
        "judge_score_distribution": dict(sorted(judge_distribution.items())),
        "judge_score_at_least_4_rate": (
            sum(value >= 4 for value in judge_scores) / len(rows)
            if rows
            else 0.0
        ),
        "judge_score_5_rate": (
            sum(value == 5 for value in judge_scores) / len(rows)
            if rows
            else 0.0
        ),
        **{
            name: mean([float(row[name]) for row in rows])
            for name in metric_names
        },
        "corpus_bleu4": corpus_bleu4(list(rows)),
        "mean_prediction_words": mean(
            [float(row["prediction_word_count"]) for row in rows]
        ),
    }


def main() -> None:
    """Score every model overall and by memory taxonomy."""

    args = parse_args()
    judgment_paths = dict(parse_named_paths(args.judgment))
    per_sample: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    expected_ids: set[str] | None = None
    input_paths = parse_named_paths(args.input)
    unknown_judgments = set(judgment_paths).difference(
        model_name for model_name, _ in input_paths
    )
    if unknown_judgments:
        raise ValueError(f"Judgments supplied for unknown models: {unknown_judgments}")
    for model_name, path in input_paths:
        raw_rows = read_jsonl(path)
        current_ids = {str(row["id"]) for row in raw_rows}
        if expected_ids is None:
            expected_ids = current_ids
        elif current_ids != expected_ids:
            missing = sorted(expected_ids - current_ids)[:5]
            extra = sorted(current_ids - expected_ids)[:5]
            raise ValueError(
                f"Model {model_name!r} is not evaluated on the same IDs: "
                f"missing={missing}, extra={extra}"
            )
        judgment_scores: dict[str, int] = {}
        if model_name in judgment_paths:
            judgment_rows = read_jsonl(judgment_paths[model_name])
            judgment_scores = {
                str(row["id"]): int(row["score"])
                for row in judgment_rows
                if row.get("status") == "ok"
            }
            if set(judgment_scores) != current_ids:
                raise ValueError(f"Judgments for {model_name!r} are incomplete")
        scored = [score_row(model_name, row) for row in raw_rows]
        for row in scored:
            row["judge_score"] = judgment_scores.get(str(row["id"]))
        per_sample.extend(scored)
        taxonomies = sorted({str(row.get("taxonomy")) for row in scored})
        summaries[model_name] = {
            "input": str(path),
            "overall": aggregate(scored),
            "by_taxonomy": {
                taxonomy: aggregate(
                    [row for row in scored if str(row.get("taxonomy")) == taxonomy]
                )
                for taxonomy in taxonomies
            },
        }
    payload = {
        "schema_version": "salmonn_omni_duplex_generative_qa_lexical_metrics_v1",
        "metric_notes": {
            "judge_score": (
                "ContextDialog five-point recall score; Qwen3-32B replaces "
                "the paper's gpt-4o-mini judge."
            ),
            "exact_match": "SQuAD-style normalized exact string match.",
            "token_f1": "Bag-of-token overlap; robust to limited reordering.",
            "rouge_l_f1": "Longest-common-subsequence F1.",
            "bleu4": "Smoothed lexical precision; diagnostic, not primary.",
            "answer_spans": "Exact normalized coverage of registered answer spans.",
        },
        "models": summaries,
    }
    output = Path(args.output_json).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    if args.per_sample_jsonl:
        sample_output = Path(args.per_sample_jsonl).expanduser().resolve()
        sample_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = sample_output.with_suffix(sample_output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in per_sample:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(sample_output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

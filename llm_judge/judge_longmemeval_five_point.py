#!/usr/bin/env python3
"""Judge LongMemEval speech rollouts with the shared ContextDialog 1--5 rubric."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping

from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--expected-count", type=int, default=64)
    parser.add_argument("--max-retries", type=int, default=2)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    by_id: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = str(row.get("question_id") or "")
            if not question_id:
                raise ValueError(f"Missing question_id at {path}:{line_number}")
            by_id[question_id] = row
    return list(by_id.values())


def parse_score(raw: str) -> int:
    value = raw.strip()
    if len(value) == 1 and value in "12345":
        return int(value)
    parsed = json.loads(value)
    score = parsed.get("score") if isinstance(parsed, dict) else parsed
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError(f"Expected an integer from 1 to 5, received {raw!r}")
    return score


def render_prompt(template: str, row: Mapping[str, Any]) -> str:
    data = (
        f"[User]: {row['question']}\n"
        f"[Generated]: {row['hypothesis']}\n"
        f"[Reference]: {row['reference_answer']}"
    )
    return template.replace("{data}", data)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def atomic_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    predictions = read_jsonl(args.input_jsonl.resolve())
    if len(predictions) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} predictions, found {len(predictions)}"
        )
    output = args.output_jsonl.resolve()
    prior = read_jsonl(output)
    completed = {
        str(row["question_id"])
        for row in prior
        if row.get("status") == "ok"
    }
    template = (ROOT / "llm_judge/prompts/contextdialog/judge_system.txt").read_text(
        encoding="utf-8"
    )
    thread_state = threading.local()

    def client() -> OpenAI:
        if not hasattr(thread_state, "client"):
            thread_state.client = OpenAI(
                base_url=args.base_url,
                api_key="EMPTY",
                timeout=300.0,
            )
        return thread_state.client

    def judge(item: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
        index, row = item
        question_id = str(row["question_id"])
        prompt = render_prompt(template, row)
        started = time.time()
        error = ""
        for attempt in range(args.max_retries + 1):
            repair = (
                f"\nPrevious output was invalid ({error}). Output one digit from 1 to 5 only."
                if error
                else ""
            )
            try:
                response = client().chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt + repair}],
                    temperature=0.0,
                    max_tokens=8,
                    seed=20260805 + index + attempt,
                    extra_body={
                        "chat_template_kwargs": {"enable_thinking": False}
                    },
                )
                raw = response.choices[0].message.content or ""
                return {
                    "schema_version": "longmemeval_contextdialog_five_point_qwen_v1",
                    "status": "ok",
                    "question_id": question_id,
                    "question_type": row["question_type"],
                    "score": parse_score(raw),
                    "raw_judgment": raw.strip(),
                    "judge_model": args.model,
                    "elapsed_seconds": time.time() - started,
                }
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        return {
            "schema_version": "longmemeval_contextdialog_five_point_qwen_v1",
            "status": "error",
            "question_id": question_id,
            "error": error,
            "elapsed_seconds": time.time() - started,
        }

    pending = [
        (index, row)
        for index, row in enumerate(predictions)
        if str(row["question_id"]) not in completed
    ]
    failures = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for position, result in enumerate(executor.map(judge, pending), start=1):
            append_jsonl(output, result)
            failures += result["status"] != "ok"
            print(
                f"[{position}/{len(pending)}] {result['question_id']} "
                f"status={result['status']} score={result.get('score')}",
                flush=True,
            )
    if failures:
        raise RuntimeError(f"{failures} five-point judgments failed")
    final = {str(row["question_id"]): row for row in read_jsonl(output)}
    if len(final) != args.expected_count or any(
        row.get("status") != "ok" for row in final.values()
    ):
        raise RuntimeError("Five-point judgment coverage is incomplete")
    atomic_jsonl(
        output,
        [final[str(row["question_id"])] for row in predictions],
    )


if __name__ == "__main__":
    main()

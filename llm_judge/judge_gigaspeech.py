#!/usr/bin/env python3
"""Score ContextDialog responses with the paper's model-judge rubric."""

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
SCHEMA_VERSION = "salmonn_omni_contextdialog_five_point_judgment_v2"


def parse_args() -> argparse.Namespace:
    """Parse one rollout stream and an OpenAI-compatible judge endpoint."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="qwen3-32b-contextdialog-judge")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--expected-count", type=int, default=497)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL stream while rejecting duplicate successful IDs."""

    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    successful: set[str] = set()
    with path.resolve().open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("id") or "")
            if row.get("status") == "ok":
                if sample_id in successful:
                    raise ValueError(
                        f"Duplicate successful ID at {path}:{line_number}"
                    )
                successful.add(sample_id)
            rows.append(row)
    return rows


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    """Append one durable judgment record."""

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()


def render_prompt(prompt_template: str, row: Mapping[str, Any]) -> str:
    """Insert one QA triple into the paper's shared evaluation template."""

    if prompt_template.count("{data}") != 1:
        raise ValueError("The ContextDialog judge template requires one {data}")
    data = (
        f"[User]: {row.get('question')}\n"
        f"[Generated]: {row.get('prediction')}\n"
        f"[Reference]: {row.get('reference_answer')}"
    )
    return prompt_template.replace("{data}", data)


def parse_score(raw: str) -> int:
    """Accept the requested single digit and a JSON fallback for robustness."""

    raw = raw.strip()
    if len(raw) == 1 and raw in "12345":
        return int(raw)
    value = json.loads(raw)
    score = value.get("score") if isinstance(value, dict) else value
    if isinstance(score, bool) or not isinstance(score, int):
        raise TypeError("score must be a single integer")
    if not 1 <= score <= 5:
        raise ValueError("score must be in [1, 5]")
    return score


def request_score(
    client: OpenAI,
    *,
    model: str,
    prompt_template: str,
    row: Mapping[str, Any],
    max_retries: int,
    max_tokens: int,
) -> int:
    """Request one deterministic score using the paper's prompt template."""

    prompt = render_prompt(prompt_template, row)
    prior_error = ""
    for attempt in range(max_retries + 1):
        repair = (
            f"\nYour previous output was invalid: {prior_error}. Output only one digit from 1 to 5."
            if prior_error
            else ""
        )
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt + repair}],
            temperature=0.0,
            max_tokens=max_tokens,
            seed=20260805 + int(row.get("index", 0)) + attempt,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = (response.choices[0].message.content or "").strip()
        try:
            return parse_score(raw)
        except Exception as exc:  # noqa: BLE001
            prior_error = f"{type(exc).__name__}: {exc}; raw={raw[:500]!r}"
    raise ValueError(f"Judge response remained invalid: {prior_error}")


def main() -> None:
    """Judge every missing response and leave a resumable output stream."""

    args = parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    rows = read_jsonl(args.input_jsonl.resolve())
    if args.expected_count < 1:
        raise ValueError("--expected-count must be positive")
    if len(rows) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} completed rollouts, found {len(rows)}"
        )
    prior = read_jsonl(args.output_jsonl.resolve())
    completed = {
        str(row["id"])
        for row in prior
        if row.get("status") == "ok"
    }
    prompt_template = (
        ROOT / "llm_judge/prompts/contextdialog/judge_system.txt"
    ).read_text(encoding="utf-8")
    thread_state = threading.local()

    def thread_client() -> OpenAI:
        """Create one persistent HTTP client per auditor worker thread."""

        if not hasattr(thread_state, "client"):
            thread_state.client = OpenAI(
                base_url=args.base_url,
                api_key="EMPTY",
                timeout=300.0,
            )
        return thread_state.client

    def judge_row(row: Mapping[str, Any]) -> dict[str, Any]:
        """Judge one row without writing from the worker thread."""

        sample_id = str(row["id"])
        started = time.time()
        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_name": row.get("model_name"),
            "id": sample_id,
            "index": row.get("index"),
            "status": "error",
        }
        try:
            score = request_score(
                thread_client(),
                model=args.model,
                prompt_template=prompt_template,
                row=row,
                max_retries=args.max_retries,
                max_tokens=args.max_tokens,
            )
            result.update(score=score, status="ok")
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["elapsed_seconds"] = round(time.time() - started, 3)
        return result

    pending = [row for row in rows if str(row["id"]) not in completed]
    failures = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for position, result in enumerate(executor.map(judge_row, pending), start=1):
            sample_id = str(result["id"])
            if result["status"] != "ok":
                failures += 1
            append_jsonl(args.output_jsonl, result)
            print(
                f"[{position}/{len(pending)}] {sample_id} "
                f"status={result['status']} score={result.get('score')}",
                flush=True,
            )
    if failures:
        raise RuntimeError(f"{failures} ContextDialog judgments failed")


if __name__ == "__main__":
    main()

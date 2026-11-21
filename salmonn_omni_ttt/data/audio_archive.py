"""Validated LongMemEval audio archive staging (no model or history splitting)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import tarfile
from typing import Any, Mapping


def safe_name(value: str) -> str:
    """Map a benchmark ID to the audio artifact basename."""

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "sample"


def extract_audio_archive(archive_path: Path, destination: Path) -> None:
    """Extract regular archive members after rejecting unsafe paths."""

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive_path, mode="r") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents or not member.isfile():
                raise ValueError(f"Unsafe LongMemEval archive member: {member.name}")
        # Every member above was checked; the data filter is an additional guard
        # on Python versions that support it (the release environment is 3.12).
        if hasattr(tarfile, "data_filter"):
            archive.extractall(destination, filter="data")
        else:
            archive.extractall(destination)


def stage_sample_audio(
    sample: Mapping[str, Any],
    audio_root: Path,
    work_root: Path,
) -> tuple[list[dict[str, Any]], Path, dict[str, Any]]:
    """Extract one archive and attach local user paths to every exchange."""

    question_id = str(sample["question_id"])
    basename = safe_name(question_id)
    manifest_path = audio_root / "audio_manifests" / f"{basename}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "complete"
        or manifest.get("question_id") != question_id
        or manifest.get("source_sha256") != sample.get("source_sha256")
    ):
        raise ValueError(f"{question_id}: audio manifest does not match source")
    # Relocated datasets use their own archive directory, not the producer's
    # absolute filesystem path. Keep the old path as a local compatibility fallback.
    archive_path = audio_root / "audio_archives" / f"{basename}.tar"
    if not archive_path.is_file():
        archive_path = Path(manifest["archive_path"]).resolve()
    sample_work = work_root / basename
    if sample_work.exists():
        shutil.rmtree(sample_work)
    extract_audio_archive(archive_path, sample_work)
    utterance_by_index = {
        int(row["exchange_index"]): row for row in manifest["utterances"]
    }
    exchanges: list[dict[str, Any]] = []
    for index, exchange in enumerate(sample["exchanges"]):
        audio = utterance_by_index[index]
        exchanges.append(
            {
                **dict(exchange),
                "turn_id": index + 1,
                "user_path": str(
                    (sample_work / str(audio["archive_member"])).resolve()
                ),
                "user_seconds": float(audio["duration_seconds"]),
                "assistant_path": "",
            }
        )
    query_audio = utterance_by_index[-1]
    query_path = (sample_work / str(query_audio["archive_member"])).resolve()
    return exchanges, query_path, manifest

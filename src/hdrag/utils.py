from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


def ensure_dir(path: str | Path) -> Path:
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(*parts: Any, length: int = 20) -> str:
    payload = "\x1f".join("" if value is None else str(value) for value in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.casefold().strip()
    return re.sub(r"\s+", " ", text)


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                result.append(json.loads(line))
    return result


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def git_commit(root: str | Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_metadata(root: str | Path) -> dict[str, Any]:
    return {
        "created_at_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": git_commit(root),
    }


def token_count(text: str, encoding_name: str = "o200k_base") -> int:
    try:
        import tiktoken
    except ImportError as exc:
        raise RuntimeError("tiktoken is required for exact context token accounting") from exc
    try:
        encoding = tiktoken.get_encoding(encoding_name)
    except KeyError as exc:
        raise ValueError(f"Unknown tiktoken encoding: {encoding_name}") from exc
    return len(encoding.encode(text))


def truncate_to_token_budget(text: str, budget: int, encoding_name: str = "o200k_base") -> str:
    """Return the longest prefix whose encoded token count does not exceed ``budget``."""
    if budget <= 0:
        return ""
    if token_count(text, encoding_name) <= budget:
        return text
    try:
        import tiktoken
    except ImportError as exc:
        raise RuntimeError("tiktoken is required for exact context token accounting") from exc
    try:
        encoding = tiktoken.get_encoding(encoding_name)
    except KeyError as exc:
        raise ValueError(f"Unknown tiktoken encoding: {encoding_name}") from exc
    return encoding.decode(encoding.encode(text)[:budget])


def env_required(name: str | None) -> str | None:
    if not name:
        return None
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Required environment variable is not set: {name}")
    return value

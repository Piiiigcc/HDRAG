from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


def recorded_usage_total(values: Iterable[Any], *, preserve_missing: bool = False,
                         integer: bool = True) -> int | float | None:
    """Sum measured usage without turning an unknown measurement into zero."""
    total = 0.0
    unknown = False
    for value in values:
        if value is None:
            unknown = True
            continue
        try:
            number = float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError("Resource measurements must be numeric") from exc
        if math.isnan(number):
            unknown = True
            continue
        if not math.isfinite(number) or number < 0 or (integer and not number.is_integer()):
            raise ValueError("Resource measurements must be finite, non-negative, and use the declared unit")
        total += number
    if unknown:
        if preserve_missing:
            return None
        raise ValueError("Resource aggregation requires complete recorded usage")
    return int(total) if integer else total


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
    from . import __version__, RELEASE_ID
    versions = {}
    for name in ["numpy", "pandas", "scikit-learn", "scipy", "umap-learn", "sentence-transformers",
                 "transformers", "torch", "openai", "PyYAML", "tiktoken"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    manifest = Path(root) / "RELEASE_MANIFEST.json"
    return {
        "code_release_id": RELEASE_ID,
        "package_version": __version__,
        "release_manifest_sha256": file_sha256(manifest) if manifest.exists() else None,
        "dependencies": versions,
        "created_at_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": git_commit(root),
    }


def token_estimate(text: str, encoding_name: str = "o200k_base") -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding(encoding_name).encode(text))
    except (ImportError, KeyError):
        return max(1, (len(text) + 3) // 4)


def truncate_to_token_budget(text: str, budget: int, encoding_name: str = "o200k_base") -> str:
    """Return the longest prefix whose token estimate does not exceed ``budget``."""
    if budget <= 0:
        return ""
    if token_estimate(text, encoding_name) <= budget:
        return text
    try:
        import tiktoken

        encoding = tiktoken.get_encoding(encoding_name)
        return encoding.decode(encoding.encode(text)[:budget])
    except (ImportError, KeyError):
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if token_estimate(text[:middle], encoding_name) <= budget:
                low = middle
            else:
                high = middle - 1
        return text[:low]


def env_required(name: str | None) -> str | None:
    if not name:
        return None
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Required environment variable is not set: {name}")
    return value

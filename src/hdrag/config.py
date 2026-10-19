from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterator

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    root: Path
    source: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def path(self, *keys: str) -> Path:
        value: Any = self.raw
        for key in keys:
            value = value[key]
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def iter_model_configs(self) -> Iterator[tuple[str, dict[str, Any]]]:
        models = self.raw["llm"]["models"]
        for name in self.raw["experiments"]["models"]:
            yield name, models[name]


def load_config(path: str | Path = "configs/default.yaml", root: str | Path | None = None) -> Config:
    project_root = Path(root).resolve() if root else Path.cwd().resolve()
    try:
        from dotenv import load_dotenv

        load_dotenv(project_root / ".env", override=False)
    except ImportError:
        # `python-dotenv` is included in the formal LLM dependencies. Base-only
        # smoke environments can still provide variables through the shell.
        pass
    default_path = project_root / "configs" / "default.yaml"
    requested = Path(path)
    if not requested.is_absolute():
        requested = project_root / requested
    private_path = os.getenv("HDRAG_PRIVATE_CONFIG", "").strip()
    source = Path(private_path).expanduser().resolve() if private_path and requested.resolve() == default_path.resolve() else requested.resolve()
    with default_path.open("r", encoding="utf-8") as handle:
        default = yaml.safe_load(handle) or {}
    if source == default_path.resolve():
        raw = default
    else:
        with source.open("r", encoding="utf-8") as handle:
            raw = _deep_merge(default, yaml.safe_load(handle) or {})
    return Config(raw=raw, root=project_root, source=source)

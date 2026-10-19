from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Entity:
    entity_id: str
    entity_type: str
    text: str
    date: str | None = None
    available_from_iteration: int = 0
    source_iteration: int = 0
    layer: int = 0
    parent_id: str | None = None
    child_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Entity":
        return cls(**value)


@dataclass
class Relation:
    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    text: str
    layer: int = 0
    child_relation_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Relation":
        return cls(**value)


@dataclass
class RetrievalItem:
    entity_id: str
    entity_type: str
    text: str
    similarity: float
    source: str
    gate_score: float | None = None
    layer: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMResult:
    content: str
    parsed: dict[str, Any] | None
    valid_json: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    elapsed_seconds: float
    cached: bool
    error: str | None = None
    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hdrag.config import Config
from hdrag.embeddings import HashingEmbedder
from hdrag.knowledge import KnowledgeBase
from hdrag.retrieval import HDRAGRetriever
from hdrag.types import Entity, LLMResult, Relation


class SummaryClient:
    def __init__(self) -> None:
        self.usage_records: list[dict[str, object]] = []

    def generate(self, system: str, user: str, purpose: str, cache_key: str | None = None) -> LLMResult:
        return LLMResult(
            content="cluster summary",
            parsed=None,
            valid_json=True,
            prompt_tokens=0,
            completion_tokens=0,
            elapsed_seconds=0.0,
            cached=False,
        )


@pytest.fixture(autouse=True)
def summary_client(monkeypatch):
    monkeypatch.setattr(
        "hdrag.retrieval.create_llm_client",
        lambda *args, **kwargs: SummaryClient(),
    )


def _test_config() -> Config:
    """A self-contained configuration for algorithmic retrieval tests only."""
    return Config(
        raw={
            "project": {"seed": 7, "cache_root": "cache"},
            "data": {
                "iterations": [
                    {"id": 1, "start": "2030-01-01", "end_exclusive": "2030-03-01"},
                    {"id": 2, "start": "2030-03-01", "end_exclusive": "2030-05-01"},
                ]
            },
            "hierarchy": {
                "max_static_layers": 3,
                "max_dynamic_layers": 2,
                "summary_backend": "test_summary",
            },
            "retrieval": {
                "static_similarity_threshold": 0.7,
                "dynamic_gate_threshold": 0.6,
                "static_top_k": 5,
                "dynamic_top_k": 5,
                "hierarchy_expansion_top_k": 5,
                "relation_context_top_k": 3,
                "final_context_items": 15,
                "context_token_budget": 1500,
                "dynamic_capacity_records": 100,
                "time_half_life_days": 90,
                "gate_weights": {"time": 0.3, "similarity": 0.5, "type": 0.2},
            },
        },
        root=Path.cwd(),
        source=Path("tests/test_retrieval.py"),
    )


def test_dynamic_feedback_is_unavailable_in_same_iteration() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["dynamic_gate_threshold"] = 0.0
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    entities = [Entity("hist_a", "review", "dark mode setting")]
    knowledge = KnowledgeBase(entities, [], embedder.encode([entities[0].text]), embedder.name, {})
    retriever = HDRAGRetriever(config, knowledge, embedder)
    configured_static_layers = config["hierarchy"]["max_static_layers"]
    feedback = pd.DataFrame(
        [
            {
                "review_id": "test_a",
                "date": pd.Timestamp("2030-02-01"),
                "comment": "please add dark mode",
                "final_label": "functional",
                "who": "user",
                "what": "use dark mode",
                "why": "reduce glare",
                "user_story": "As a user, I want dark mode, so that I reduce glare.",
            }
        ]
    )
    retriever.update_after_iteration(feedback, source_iteration=1, enabled=True)
    assert config["hierarchy"]["max_static_layers"] == configured_static_layers
    query = "please add dark mode"
    vector = embedder.encode([query])[0]
    same_iteration, _ = retriever.retrieve("dynamic_rag", query, pd.Timestamp("2030-02-02"), 1, vector)
    next_iteration, _ = retriever.retrieve("dynamic_rag", query, pd.Timestamp("2030-03-02"), 2, vector)
    assert all(item.source != "dynamic" for item in same_iteration)
    assert any(item.source == "dynamic" for item in next_iteration)
    assert all(item.metadata.get("source_iteration") == 1 for item in next_iteration if item.source == "dynamic")


def test_eight_iteration_fifo_and_post_evaluation_marker() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["data"]["iterations"] = [
        {"id": iteration, "start": f"2030-{iteration:02d}-01", "end_exclusive": f"2030-{iteration + 1:02d}-01"}
        for iteration in range(1, 9)
    ]
    raw["retrieval"]["dynamic_capacity_records"] = 3
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    static = Entity("hist", "review", "historical review")
    retriever = HDRAGRetriever(
        config,
        KnowledgeBase([static], [], embedder.encode([static.text]), embedder.name, {}),
        embedder,
    )
    updates = []
    for iteration in range(1, 9):
        frame = pd.DataFrame(
            [
                {
                    "review_id": f"test_{iteration}",
                    "date": pd.Timestamp(f"2030-{iteration:02d}-15"),
                    "comment": f"feedback {iteration}",
                    "final_label": "functional" if iteration % 2 else "none",
                    "who": "user",
                    "what": "use a feature",
                    "why": "finish a task",
                    "user_story": "As a user, I want a feature, so that I can finish a task.",
                }
            ]
        )
        updates.append(retriever.update_after_iteration(frame, iteration, enabled=True))
    assert [row["retained_records"] for row in updates] == [1, 2, 3, 3, 3, 3, 3, 3]
    assert updates[-1]["post_evaluation_maintenance"] is True
    assert all(row["post_evaluation_maintenance"] is False for row in updates[:-1])
    retained_record_ids = set(retriever.dynamic.record_order)
    assert retained_record_ids == {"feedback_test_6", "feedback_test_7", "feedback_test_8"}
    assert {entity.metadata["record_id"] for entity in retriever.dynamic.base_entities} == retained_record_ids


def test_dynamic_feedback_rejects_repeated_iteration() -> None:
    config = _test_config()
    embedder = HashingEmbedder(64)
    static = Entity("hist", "review", "historical review")
    retriever = HDRAGRetriever(
        config,
        KnowledgeBase([static], [], embedder.encode([static.text]), embedder.name, {}),
        embedder,
    )
    feedback = pd.DataFrame(
        [
            {
                "review_id": "test_1",
                "date": pd.Timestamp("2030-02-01"),
                "comment": "feedback",
                "final_label": "none",
                "who": "",
                "what": "",
                "why": "",
                "user_story": "",
            }
        ]
    )
    retriever.update_after_iteration(feedback, 1, enabled=True)
    with np.testing.assert_raises(ValueError):
        retriever.update_after_iteration(feedback, 1, enabled=True)


def test_type_compatibility_uses_foundation_schema_distance() -> None:
    assert HDRAGRetriever._type_compatibility(Entity("r", "review", ""), "q") == 1.0
    assert HDRAGRetriever._type_compatibility(Entity("s", "user_story", ""), "q") == 0.5
    assert HDRAGRetriever._type_compatibility(Entity("c", "category", ""), "q") == 1 / 3
    assert HDRAGRetriever._type_compatibility(Entity("u", "update_log", ""), "q") == 0.25


def test_static_seeds_trace_to_lca_and_relations() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["static_similarity_threshold"] = 0.0
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    first = Entity("r1", "review", "dark mode request", parent_id="p1")
    second = Entity("r2", "review", "night theme request", parent_id="p1")
    parent = Entity("p1", "cluster_summary", "dark appearance requirements", layer=1, child_ids=["r1", "r2"])
    entities = [first, second, parent]
    relation = Relation("rel1", "r1", "r2", "similar_to", "Both reviews request a dark appearance.")
    knowledge = KnowledgeBase(entities, [relation], embedder.encode([value.text for value in entities]), embedder.name, {})
    retriever = HDRAGRetriever(config, knowledge, embedder)
    items = retriever.hierarchical(embedder.encode(["dark theme"])[0])
    assert any(item.source == "static_direct" for item in items)
    assert any(item.metadata.get("context_category") == "lca" for item in items)
    assert any(item.source == "static_relation" for item in items)


def test_dynamic_rag_excludes_dynamic_cluster_summaries() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["static_similarity_threshold"] = 0.0
    raw["retrieval"]["dynamic_gate_threshold"] = 0.0
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    static = Entity("hist_a", "review", "dark mode")
    retriever = HDRAGRetriever(
        config,
        KnowledgeBase([static], [], embedder.encode([static.text]), embedder.name, {}),
        embedder,
    )
    base = Entity("dynamic_base", "review", "dark mode", layer=0, available_from_iteration=2, date="2030-03-01")
    summary = Entity("dynamic_summary", "cluster_summary", "dark mode summary", layer=1, available_from_iteration=2, date="2030-03-01")
    retriever.dynamic.entities = [base, summary]
    retriever.dynamic.embeddings = embedder.encode([base.text, summary.text])
    items, _ = retriever.retrieve("dynamic_rag", "dark mode", pd.Timestamp("2030-03-02"), 2)
    dynamic = [item for item in items if item.source == "dynamic"]
    assert dynamic
    assert all(item.layer == 0 for item in dynamic)


def test_dynamic_gate_does_not_apply_a_second_similarity_threshold() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["static_similarity_threshold"] = 1.0
    raw["retrieval"]["dynamic_gate_threshold"] = 0.0
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    static = Entity("hist_a", "review", "unrelated static text")
    retriever = HDRAGRetriever(
        config,
        KnowledgeBase([static], [], embedder.encode([static.text]), embedder.name, {}),
        embedder,
    )
    dynamic = Entity("dynamic_a", "review", "completely unrelated tokens", available_from_iteration=2, date="2030-03-01")
    retriever.dynamic.entities = [dynamic]
    retriever.dynamic.embeddings = embedder.encode([dynamic.text])
    items, stages = retriever.retrieve("dynamic_rag", "dark mode", pd.Timestamp("2030-03-02"), 2)
    assert any(item.entity_id == "dynamic_a" for item in items)
    assert stages["stages"]["dynamic"]["raw_dynamic_candidates"]["count"] == 1


def test_original_rag_returns_fixed_top_five_without_static_threshold() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"].update(
        {
            "static_similarity_threshold": 1.0,
            "original_top_k": 5,
            "original_similarity_threshold": None,
            "original_chunk_words": 200,
            "original_chunk_overlap_words": 20,
        }
    )
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    entities = [
        Entity(f"r{index}", "review", f"review {index}", metadata={"raw_text": f"review {index}"})
        for index in range(8)
    ]
    knowledge = KnowledgeBase(
        entities,
        [],
        embedder.encode([entity.text for entity in entities]),
        embedder.name,
        {},
    )
    retriever = HDRAGRetriever(config, knowledge, embedder)
    items = retriever.original(embedder.encode(["unrelated query"])[0])
    assert len(items) == 5
    assert all(item.metadata["context_category"] == "direct_historical" for item in items)


def test_relation_text_is_only_in_explicit_relation_item() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["static_similarity_threshold"] = 0.0
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    first = Entity("r1", "review", "dark mode")
    second = Entity("r2", "review", "night theme")
    relation = Relation("rel1", "r1", "r2", "related", "RELATION_SENTINEL")
    knowledge = KnowledgeBase(
        [first, second],
        [relation],
        embedder.encode([first.text, second.text]),
        embedder.name,
        {},
    )
    retriever = HDRAGRetriever(config, knowledge, embedder)
    items, _ = retriever.retrieve("hierarchical_rag", "dark mode", pd.Timestamp("2030-02-01"), 1)
    entity_items = [item for item in items if item.entity_type != "relation"]
    relation_items = [item for item in items if item.entity_type == "relation"]
    assert all("RELATION_SENTINEL" not in item.text for item in entity_items)
    assert len(relation_items) == 1
    assert relation_items[0].metadata["context_category"] == "relation"


def test_no_feedback_path_matches_hierarchical_path_when_dynamic_store_is_empty() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["static_similarity_threshold"] = 0.0
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    first = Entity("r1", "review", "dark mode", parent_id="p")
    second = Entity("r2", "review", "night theme", parent_id="p")
    parent = Entity("p", "cluster_summary", "dark themes", layer=1, child_ids=["r1", "r2"])
    knowledge = KnowledgeBase(
        [first, second, parent],
        [],
        embedder.encode([first.text, second.text, parent.text]),
        embedder.name,
        {},
    )
    retriever = HDRAGRetriever(config, knowledge, embedder)
    query = "dark theme"
    vector = embedder.encode([query])[0]
    hierarchical, _ = retriever.retrieve("hierarchical_rag", query, pd.Timestamp("2030-02-01"), 1, vector)
    no_feedback, _ = retriever.retrieve("hdrag_no_human_feedback", query, pd.Timestamp("2030-02-01"), 1, vector)
    assert [item.to_dict() for item in hierarchical] == [item.to_dict() for item in no_feedback]


def test_context_budget_is_strict_and_records_decisions() -> None:
    original = _test_config()
    raw = deepcopy(original.raw)
    raw["retrieval"]["static_similarity_threshold"] = 0.0
    raw["retrieval"]["context_token_budget"] = 5
    config = Config(raw=raw, root=original.root, source=original.source)
    embedder = HashingEmbedder(64)
    entity = Entity("r1", "review", "very long context " * 100)
    knowledge = KnowledgeBase([entity], [], embedder.encode([entity.text]), embedder.name, {})
    retriever = HDRAGRetriever(config, knowledge, embedder)
    _, trace = retriever.retrieve("hierarchical_rag", "context", pd.Timestamp("2030-02-01"), 1)
    assert trace["context_tokens"] <= 5
    assert trace["budget_decisions"]

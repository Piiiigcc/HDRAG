from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hdrag.config import Config
from hdrag.embeddings import HashingEmbedder
from hdrag.knowledge import _aggregate_relations, _base_graph, _build_hierarchy
from hdrag.types import Entity, Relation


def _config() -> Config:
    return Config(
        raw={
            "project": {"seed": 42, "cache_root": "cache"},
            "hierarchy": {
                "max_static_layers": 3,
                "min_cluster_size": 10,
            },
            "llm": {"concurrency": 1},
        },
        root=Path.cwd(),
        source=Path("tests/test_knowledge_alignment.py"),
    )


def test_foundation_graph_uses_manuscript_attributes_and_relation_directions() -> None:
    history = pd.DataFrame(
        [
            {
                "review_id": "r1",
                "date": "2030-01-01",
                "author": "anonymous-1",
                "star": 4,
                "title": "Dark mode",
                "comment": "Please add dark mode",
                "final_label": "functional",
                "source_row": 2,
                "who": "user",
                "what": "use dark mode",
                "why": "reduce glare",
                "user_story": "As a user, I want dark mode, so that I reduce glare.",
            }
        ]
    )
    logs = pd.DataFrame(
        [
            {
                "log_id": "u1",
                "code": "v1",
                "date": "2030-01-02",
                "logs": "Added dark mode",
                "requirement_category": "functional",
                "source_row": 2,
            }
        ]
    )
    entities, relations = _base_graph(history, logs)
    review = next(entity for entity in entities if entity.entity_id == "r1")
    story = next(entity for entity in entities if entity.entity_type == "user_story")
    extracted = next(relation for relation in relations if relation.relation_type == "extracted_from")
    correspondence = next(relation for relation in relations if relation.relation_type == "correspondence_with")
    assert review.metadata["title"] == "Dark mode"
    assert review.metadata["author_id"] == "anonymous-1"
    assert review.metadata["star"] == 4.0
    assert story.metadata["what"] == "use dark mode"
    assert (extracted.source_id, extracted.target_id) == (story.entity_id, review.entity_id)
    assert correspondence.source_id == "u1"


def test_single_component_is_aggregated_once(monkeypatch) -> None:
    config = _config()
    embedder = HashingEmbedder(32)
    entities = [Entity(f"r{index}", "review", f"review {index}") for index in range(10)]
    vectors = embedder.encode([entity.text for entity in entities])

    monkeypatch.setattr(
        "hdrag.knowledge._reduce_embeddings",
        lambda matrix, config, seed: (matrix[:, :2], "test"),
    )
    monkeypatch.setattr(
        "hdrag.knowledge._gmm_labels",
        lambda reduced, config, seed: (
            np.zeros(reduced.shape[0], dtype=int),
            {"components": 1, "bic": 0.0, "candidates": 1},
        ),
    )
    monkeypatch.setattr(
        "hdrag.knowledge._summarize_cluster",
        lambda texts, vectors, config, summary_client, cache_key: "cluster summary",
    )
    all_entities, _, stats = _build_hierarchy(entities, vectors, embedder, config, None)
    summaries = [entity for entity in all_entities if entity.entity_type == "cluster_summary"]
    assert len(summaries) == 1
    assert len(summaries[0].child_ids) == 10
    assert len(stats) == 1


def test_relation_aggregation_does_not_copy_unchanged_endpoints() -> None:
    config = _config()
    child = Entity("child", "user_story", "story", parent_id="parent")
    parent = Entity("parent", "cluster_summary", "summary", layer=1, child_ids=["child"])
    category = Entity("category_functional", "category", "functional")
    relation = Relation("r", "child", "category_functional", "classified_as", "classified")
    relations, stats = _aggregate_relations([relation], [child, parent, category], config, None)
    assert len(relations) == 2
    assert len(stats) == 1
    assert relations[-1].source_id == "parent"

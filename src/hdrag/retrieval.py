from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import Config
from .embeddings import TextEmbedder, cosine_scores
from .knowledge import KnowledgeBase, _build_hierarchy, fixed_original_chunks, review_knowledge_text
from .llm import create_llm_client
from .prompts import _context_block
from .types import Entity, RetrievalItem
from .utils import stable_hash, token_estimate, truncate_to_token_budget, recorded_usage_total


def _top_indices(scores: np.ndarray, top_k: int, threshold: float | None = None) -> list[int]:
    if scores.size == 0 or top_k <= 0:
        return []
    order = np.argsort(-scores)
    result: list[int] = []
    for index in order:
        if threshold is not None and float(scores[index]) < threshold:
            break
        result.append(int(index))
        if len(result) >= top_k:
            break
    return result


def _deduplicate_and_budget(
    items: Iterable[RetrievalItem], limit: int, token_budget: int,
    encoding_name: str = "o200k_base",
) -> tuple[list[RetrievalItem], list[dict[str, Any]]]:
    result: list[RetrievalItem] = []
    decisions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if item.entity_id in seen:
            decisions.append({"entity_id": item.entity_id, "decision": "dropped_duplicate"})
            continue
        if len(result) >= limit:
            decisions.append({"entity_id": item.entity_id, "decision": "dropped_item_limit"})
            continue
        cost = token_estimate(_context_block([*result, item]), encoding_name)
        if cost > token_budget:
            if result:
                decisions.append({"entity_id": item.entity_id, "decision": "dropped_token_budget"})
                continue
            # Count the actual rendered JSON context, including item metadata.
            empty_item = RetrievalItem(**{**item.to_dict(), "text": ""})
            overhead = token_estimate(_context_block([empty_item]), encoding_name)
            allowance = max(0, token_budget - overhead)
            while allowance > 0:
                clipped = truncate_to_token_budget(item.text, allowance, encoding_name)
                candidate = RetrievalItem(**{**item.to_dict(), "text": clipped})
                if token_estimate(_context_block([candidate]), encoding_name) <= token_budget:
                    item = candidate
                    break
                allowance -= 1
            else:
                decisions.append({"entity_id": item.entity_id, "decision": "dropped_token_budget"})
                continue
            decisions.append({"entity_id": item.entity_id, "decision": "selected_truncated"})
        else:
            decisions.append({"entity_id": item.entity_id, "decision": "selected"})
        result.append(item); seen.add(item.entity_id)
    # An empty context is serialized as []; budgets below its size are invalid.
    if token_estimate(_context_block(result), encoding_name) > token_budget:
        raise ValueError("Context budget is smaller than the rendered empty context")
    return result, decisions


def _stage_summary(similarities: Iterable[float]) -> dict[str, float | int | None]:
    values = [float(value) for value in similarities]
    return {
        "count": len(values),
        "top1_similarity": max(values) if values else None,
        "mean_similarity": float(np.mean(values)) if values else None,
    }


@dataclass
class DynamicStore:
    config: Config
    embedder: TextEmbedder
    request_semaphore: threading.BoundedSemaphore | None = None
    base_entities: list[Entity] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    embeddings: np.ndarray | None = None
    record_order: list[str] = field(default_factory=list)
    seen_record_ids: set[str] = field(default_factory=set)
    rebuild_stats: list[dict[str, Any]] = field(default_factory=list)
    last_usage: list[dict[str, Any]] = field(default_factory=list)
    last_source_iteration: int = 0

    def __post_init__(self) -> None:
        self.embeddings = np.empty((0, 0), dtype=np.float32) if self.embeddings is None else self.embeddings

    def add_verified_iteration(self, frame: pd.DataFrame, source_iteration: int) -> dict[str, Any]:
        configured_iterations = [int(item["id"]) for item in self.config["data"]["iterations"]]
        if source_iteration not in configured_iterations:
            raise ValueError(f"Unknown source iteration {source_iteration}; configured={configured_iterations}")
        if source_iteration <= self.last_source_iteration:
            raise ValueError(
                "Dynamic feedback iterations must be applied exactly once in increasing order; "
                f"last={self.last_source_iteration}, received={source_iteration}"
            )
        review_ids = frame["review_id"].astype(str)
        if review_ids.duplicated().any():
            duplicates = review_ids[review_ids.duplicated(keep=False)].unique().tolist()
            raise ValueError(f"Duplicate review IDs in feedback batch: {duplicates[:10]}")
        incoming_record_ids = {f"feedback_{review_id}" for review_id in review_ids}
        repeated = sorted(incoming_record_ids & self.seen_record_ids)
        if repeated:
            raise ValueError(f"Feedback records were already processed by the dynamic store: {repeated[:10]}")
        available = source_iteration + 1
        boundary = next(
            item for item in self.config["data"]["iterations"] if int(item["id"]) == source_iteration
        )
        available_date = pd.Timestamp(boundary["end_exclusive"]).isoformat()
        added_records = 0
        added_entities = 0
        for _, row in frame.iterrows():
            record_id = f"feedback_{row['review_id']}"
            common_metadata = {
                "record_id": record_id,
                "review_id": row["review_id"],
                "final_label": row["final_label"],
                "human_verified": True,
                "source_date": pd.Timestamp(row["date"]).isoformat(),
                "available_date": available_date,
            }
            review_entity = Entity(
                entity_id=f"{record_id}_review",
                entity_type="review",
                text=review_knowledge_text(row),
                date=available_date,
                available_from_iteration=available,
                source_iteration=source_iteration,
                metadata={**common_metadata, "base_type": "review"},
            )
            self.base_entities.append(review_entity)
            added_entities += 1
            if row["final_label"] != "none":
                story_entity = Entity(
                    entity_id=f"{record_id}_story",
                    entity_type="user_story",
                    text=(
                        f"{row['final_label']} requirement. Actor: {row['who']}. "
                        f"Requested outcome: {row['what']}. Rationale: {row['why']}. "
                        f"User story: {row['user_story']}"
                    ),
                    date=available_date,
                    available_from_iteration=available,
                    source_iteration=source_iteration,
                    metadata={**common_metadata, "base_type": "user_story"},
                )
                self.base_entities.append(story_entity)
                added_entities += 1
            self.record_order.append(record_id)
            self.seen_record_ids.add(record_id)
            added_records += 1
        capacity = int(self.config["retrieval"].get("dynamic_capacity_records", 1000))
        evicted = max(0, len(self.record_order) - capacity)
        if evicted:
            evicted_ids = set(self.record_order[:evicted])
            self.base_entities = [
                entity for entity in self.base_entities if entity.metadata.get("record_id") not in evicted_ids
            ]
            self.record_order = self.record_order[evicted:]
        self.last_source_iteration = source_iteration
        self.rebuild()
        executed_usage = [row for row in self.last_usage if not bool(row.get("cached", False))]
        return {
            "added_records": added_records,
            "new_dynamic_entities": added_entities,
            "evicted_records": evicted,
            "retained_records": len(self.record_order),
            "retained_base_entities": len(self.base_entities),
            "available_from_iteration": available,
            "post_evaluation_maintenance": source_iteration == max(configured_iterations),
            "aggregation_logical_calls": len(self.last_usage),
            "aggregation_api_calls": len(executed_usage),
            "aggregation_cached_calls": len(self.last_usage) - len(executed_usage),
            "prompt_tokens": recorded_usage_total((row.get("prompt_tokens") for row in executed_usage), preserve_missing=True),
            "completion_tokens": recorded_usage_total((row.get("completion_tokens") for row in executed_usage), preserve_missing=True),
            "aggregation_elapsed_seconds": sum(float(row.get("elapsed_seconds") or 0.0) for row in executed_usage),
        }

    def rebuild(self) -> None:
        if not self.base_entities:
            self.entities = []
            self.embeddings = np.empty((0, 0), dtype=np.float32)
            return
        base_vectors = self.embedder.encode([entity.text for entity in self.base_entities])
        summary_client = None
        if not self.config["hierarchy"].get("allow_extractive_fallback", False):
            summary_client = create_llm_client(
                self.config,
                self.config["hierarchy"]["summary_backend"],
                request_semaphore=self.request_semaphore,
            )
        entities, vectors, stats = _build_hierarchy(
            self.base_entities,
            base_vectors,
            self.embedder,
            self.config,
            summary_client,
            maximum_layers_override=int(self.config["hierarchy"].get("max_dynamic_layers", 2)),
        )
        # A summary is only available when all its children are available.
        by_id = {entity.entity_id: entity for entity in entities}
        for entity in entities:
            if entity.child_ids:
                children = [by_id[child] for child in entity.child_ids]
                entity.available_from_iteration = max(child.available_from_iteration for child in children)
                entity.source_iteration = max(child.source_iteration for child in children)
                dates = [child.date for child in children if child.date]
                entity.date = max(dates) if dates else None
                base_types = sorted(
                    {
                        str(base_type)
                        for child in children
                        for base_type in (child.metadata.get("base_types") or [child.metadata.get("base_type", child.entity_type)])
                    }
                )
                entity.metadata["base_types"] = base_types
                entity.metadata["available_date"] = entity.date
        self.entities = entities
        self.embeddings = vectors
        self.rebuild_stats = stats
        self.last_usage = summary_client.usage_records if summary_client else []


class HDRAGRetriever:
    def __init__(
        self,
        config: Config,
        knowledge: KnowledgeBase,
        embedder: TextEmbedder,
        request_semaphore: threading.BoundedSemaphore | None = None,
    ) -> None:
        self.config = config
        self.knowledge = knowledge
        self.embedder = embedder
        self.dynamic = DynamicStore(config, embedder, request_semaphore=request_semaphore)
        self._base_indices = knowledge.indices(lambda entity: entity.layer == 0)
        self._summary_indices = knowledge.indices(lambda entity: entity.entity_type == "cluster_summary")
        self._index_by_id = {entity.entity_id: index for index, entity in enumerate(knowledge.entities)}
        self._original_entities: list[Entity] | None = None
        self._original_embeddings: np.ndarray | None = None
        self._adjacency: dict[str, set[str]] = {}
        self._relations_by_entity: dict[str, list[Any]] = {}
        for relation in knowledge.relations:
            if relation.source_id in self._index_by_id and relation.target_id in self._index_by_id:
                self._adjacency.setdefault(relation.source_id, set()).add(relation.target_id)
                self._adjacency.setdefault(relation.target_id, set()).add(relation.source_id)
                self._relations_by_entity.setdefault(relation.source_id, []).append(relation)
                self._relations_by_entity.setdefault(relation.target_id, []).append(relation)

    def _item(self, index: int, similarity: float, source: str, gate_score: float | None = None) -> RetrievalItem:
        entity = self.knowledge.entities[index]
        category = {
            "static_direct": "direct_historical",
            "dynamic_static_anchor": "anchor",
            "joint_lca": "lca",
            "joint_lca_intermediate": "intermediate",
            "lca_parent_fallback": "parent_fallback",
        }.get(source, "hierarchy")
        return RetrievalItem(
            entity_id=entity.entity_id,
            entity_type=entity.entity_type,
            text=entity.text,
            similarity=float(similarity),
            source=source,
            gate_score=gate_score,
            layer=entity.layer,
            metadata={**entity.metadata, "context_category": category},
        )

    def _ensure_original_index(self) -> None:
        if self._original_entities is not None:
            return
        chunks: list[Entity] = []
        for chunk in fixed_original_chunks(self.knowledge.entities, self.config):
            chunks.append(
                Entity(
                    entity_id=chunk["chunk_id"],
                    entity_type="text_chunk",
                    text=chunk["text"],
                    date=chunk["date"],
                    metadata={"source_entity_id": chunk["source_entity_id"], "chunk_index": chunk["chunk_index"]},
                )
            )
        self._original_entities = chunks
        self._original_embeddings = self.embedder.encode([entity.text for entity in chunks])

    def original_score_matrix(self, query_vectors: np.ndarray) -> np.ndarray:
        self._ensure_original_index()
        assert self._original_embeddings is not None
        query_norms = np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
        chunk_norms = np.maximum(np.linalg.norm(self._original_embeddings, axis=1, keepdims=True), 1e-12)
        return (query_vectors / query_norms) @ (self._original_embeddings / chunk_norms).T

    def original(self, query_vector: np.ndarray, chunk_scores: np.ndarray | None = None) -> list[RetrievalItem]:
        self._ensure_original_index()
        assert self._original_embeddings is not None and self._original_entities is not None
        config = self.config["retrieval"]
        scores = (
            cosine_scores(query_vector, self._original_embeddings)
            if chunk_scores is None
            else chunk_scores
        )
        positions = _top_indices(
            scores,
            int(config.get("original_top_k", 5)),
            (
                None
                if config.get("original_similarity_threshold") is None
                else float(config["original_similarity_threshold"])
            ),
        )
        return [
            RetrievalItem(
                entity_id=self._original_entities[pos].entity_id,
                entity_type="text_chunk",
                text=self._original_entities[pos].text,
                similarity=float(scores[pos]),
                source="original_rag",
                metadata={**self._original_entities[pos].metadata, "context_category": "direct_historical"},
            )
            for pos in positions
        ]

    def static_direct(self, query_vector: np.ndarray, all_scores: np.ndarray | None = None) -> list[RetrievalItem]:
        config = self.config["retrieval"]
        scores = cosine_scores(query_vector, self.knowledge.embeddings[self._base_indices]) if all_scores is None else all_scores[self._base_indices]
        return [
            self._item(int(self._base_indices[position]), float(scores[position]), "static_direct")
            for position in _top_indices(
                scores,
                int(config.get("static_top_k", 5)),
                float(config.get("static_similarity_threshold", 0.70)),
            )
        ]

    def _static_stage(
        self, query_vector: np.ndarray, all_scores: np.ndarray | None, original: bool = False
    ) -> dict[str, dict[str, float | int | None]]:
        section = self.config["retrieval"]
        if original:
            self._ensure_original_index()
            assert self._original_embeddings is not None
            scores = cosine_scores(query_vector, self._original_embeddings) if all_scores is None else all_scores
            top_k = int(section.get("original_top_k", 5))
        else:
            scores = (
                cosine_scores(query_vector, self.knowledge.embeddings[self._base_indices])
                if all_scores is None
                else all_scores[self._base_indices]
            )
            top_k = int(section.get("static_top_k", 5))
        threshold_value = (
            section.get("original_similarity_threshold")
            if original
            else section.get("static_similarity_threshold", 0.70)
        )
        threshold = None if threshold_value is None else float(threshold_value)
        raw = _top_indices(scores, top_k)
        accepted = _top_indices(scores, top_k, threshold)
        return {
            "raw_top_k": _stage_summary(scores[index] for index in raw),
            "thresholded_top_k": _stage_summary(scores[index] for index in accepted),
        }

    def _entity_score(self, entity_id: str, query_vector: np.ndarray, all_scores: np.ndarray | None) -> float:
        index = self._index_by_id[entity_id]
        return (
            float(cosine_scores(query_vector, self.knowledge.embeddings[index : index + 1])[0])
            if all_scores is None
            else float(all_scores[index])
        )

    def _relation_context(
        self, entity_ids: list[str], query_vector: np.ndarray, all_scores: np.ndarray | None
    ) -> list[RetrievalItem]:
        seen: set[str] = set()
        candidates: list[RetrievalItem] = []
        for entity_id in entity_ids:
            for relation in self._relations_by_entity.get(entity_id, []):
                if relation.relation_id in seen:
                    continue
                endpoints = [value for value in [relation.source_id, relation.target_id] if value in self._index_by_id]
                score = max((self._entity_score(value, query_vector, all_scores) for value in endpoints), default=0.0)
                candidates.append(
                    RetrievalItem(
                        entity_id=relation.relation_id,
                        entity_type="relation",
                        text=relation.text,
                        similarity=score,
                        source="static_relation",
                        layer=relation.layer,
                        metadata={
                            "source_id": relation.source_id,
                            "target_id": relation.target_id,
                            "relation_type": relation.relation_type,
                            "context_category": "relation",
                            **relation.metadata,
                        },
                    )
                )
                seen.add(relation.relation_id)
        maximum = int(self.config["retrieval"].get("relation_context_top_k", 3))
        return sorted(candidates, key=lambda item: item.similarity, reverse=True)[:maximum]

    def hierarchical(self, query_vector: np.ndarray, all_scores: np.ndarray | None = None) -> list[RetrievalItem]:
        seeds = self.static_direct(query_vector, all_scores)
        expansions = self._anchor_and_lca_expansion([], seeds, query_vector, all_scores)
        relations = self._relation_context(
            [item.entity_id for item in seeds + expansions], query_vector, all_scores
        )
        return seeds + expansions + relations

    @staticmethod
    def _type_compatibility(entity: Entity, query_type: str = "review") -> float:
        """Compute the declared foundation-schema shortest-path score."""
        graph = {
            "review": {"user_story"},
            "user_story": {"review", "category"},
            "category": {"user_story", "update_log", "version_update"},
            "update_log": {"category"},
            "version_update": {"category"},
        }
        if query_type not in graph:
            query_type = "review"
        distances = {query_type: 0}
        frontier = [query_type]
        while frontier:
            current = frontier.pop(0)
            for neighbour in graph.get(current, set()):
                if neighbour not in distances:
                    distances[neighbour] = distances[current] + 1
                    frontier.append(neighbour)
        base_types = entity.metadata.get("base_types") or [entity.metadata.get("base_type", entity.entity_type)]
        compatible = [1.0 / (1.0 + distances[value]) for value in base_types if value in distances]
        return max(compatible) if compatible else 0.0

    def dynamic_items(
        self,
        query: str,
        query_vector: np.ndarray,
        query_date: pd.Timestamp,
        iteration: int,
        foundation_only: bool = False,
        with_stage: bool = False,
    ) -> list[RetrievalItem] | tuple[list[RetrievalItem], dict[str, dict[str, float | int | None]]]:
        empty_stage = {
            "raw_dynamic_candidates": _stage_summary([]),
            "gated_dynamic_candidates": _stage_summary([]),
        }
        if not self.dynamic.entities or self.dynamic.embeddings is None or self.dynamic.embeddings.size == 0:
            return ([], empty_stage) if with_stage else []
        available = [
            index for index, entity in enumerate(self.dynamic.entities)
            if entity.available_from_iteration <= iteration and (not foundation_only or entity.layer == 0)
        ]
        if not available:
            return ([], empty_stage) if with_stage else []
        matrix = self.dynamic.embeddings[np.asarray(available, dtype=int)]
        similarities = cosine_scores(query_vector, matrix)
        section = self.config["retrieval"]
        weights = section["gate_weights"]
        half_life = float(section.get("time_half_life_days", 90))
        items: list[RetrievalItem] = []
        raw_similarities = [float(value) for value in similarities]
        # Queries in this study are app-review entities.  Keep the text
        # parameter for the public API, but do not infer types from wording.
        del query
        for position, entity_index in enumerate(available):
            similarity = float(similarities[position])
            entity = self.dynamic.entities[entity_index]
            if entity.date:
                age_days = max(0.0, (query_date - pd.Timestamp(entity.date)).total_seconds() / 86400.0)
                recency = math.exp(-math.log(2.0) * age_days / half_life)
            else:
                recency = 0.5
            type_score = self._type_compatibility(entity, "review")
            gate = (
                float(weights["time"]) * recency
                + float(weights["similarity"]) * ((similarity + 1.0) / 2.0)
                + float(weights["type"]) * type_score
            )
            if gate < float(section.get("dynamic_gate_threshold", 0.60)):
                continue
            items.append(
                RetrievalItem(
                    entity_id=entity.entity_id,
                    entity_type=entity.entity_type,
                    text=entity.text,
                    similarity=similarity,
                    source="dynamic",
                    gate_score=float(gate),
                    layer=entity.layer,
                    metadata={
                        **entity.metadata,
                        "recency_score": recency,
                        "type_score": type_score,
                        "mapped_similarity_score": (similarity + 1.0) / 2.0,
                        "available_from_iteration": entity.available_from_iteration,
                        "source_iteration": entity.source_iteration,
                        "context_category": "direct_dynamic",
                    },
                )
            )
        selected = sorted(items, key=lambda item: item.gate_score or 0.0, reverse=True)[: int(section.get("dynamic_top_k", 5))]
        stage = {
            "raw_dynamic_candidates": _stage_summary(raw_similarities),
            "gated_dynamic_candidates": _stage_summary(item.similarity for item in selected),
        }
        return (selected, stage) if with_stage else selected

    def _ancestors(self, entity_id: str) -> list[str]:
        result = [entity_id]
        entity = self.knowledge.entity(entity_id)
        while entity.parent_id:
            result.append(entity.parent_id)
            entity = self.knowledge.entity(entity.parent_id)
        return result

    def _anchor_and_lca_expansion(
        self,
        dynamic: list[RetrievalItem],
        static: list[RetrievalItem],
        query_vector: np.ndarray,
        all_scores: np.ndarray | None,
    ) -> list[RetrievalItem]:
        additions: list[RetrievalItem] = []
        dynamic_lookup = {entity.entity_id: index for index, entity in enumerate(self.dynamic.entities)}
        anchor_ids: list[str] = []
        for item in dynamic:
            dynamic_index = dynamic_lookup.get(item.entity_id)
            if dynamic_index is None or self.dynamic.embeddings is None:
                continue
            dynamic_entity = self.dynamic.entities[dynamic_index]
            base_types = set(
                dynamic_entity.metadata.get("base_types")
                or [dynamic_entity.metadata.get("base_type", dynamic_entity.entity_type)]
            )
            compatible_indices = np.asarray(
                [
                    index
                    for index in self._base_indices
                    if self.knowledge.entities[int(index)].entity_type in base_types
                ],
                dtype=int,
            )
            if compatible_indices.size == 0:
                continue
            anchor_scores = cosine_scores(
                self.dynamic.embeddings[dynamic_index], self.knowledge.embeddings[compatible_indices]
            )
            position = int(np.argmax(anchor_scores))
            if float(anchor_scores[position]) < float(self.config["retrieval"].get("static_similarity_threshold", 0.70)):
                continue
            anchor_index = int(compatible_indices[position])
            anchor = self.knowledge.entities[anchor_index]
            anchor_ids.append(anchor.entity_id)
            query_similarity = (
                float(cosine_scores(query_vector, self.knowledge.embeddings[anchor_index : anchor_index + 1])[0])
                if all_scores is None
                else float(all_scores[anchor_index])
            )
            anchored = self._item(anchor_index, query_similarity, "dynamic_static_anchor")
            anchored.metadata = {**anchored.metadata, "anchor_similarity": float(anchor_scores[position]), "dynamic_entity_id": item.entity_id}
            additions.append(anchored)
        # Compute an n-ary LCA, grouped by base type.  The previous pairwise
        # approximation could return incompatible ancestors for different seed
        # pairs and did not implement the manuscript's joint tracing rule.
        grouped_ids: dict[str, list[str]] = {}
        for item in static:
            if item.entity_id in self._index_by_id:
                entity = self.knowledge.entity(item.entity_id)
                base_type = str(entity.metadata.get("base_type", entity.entity_type))
                grouped_ids.setdefault(base_type, []).append(item.entity_id)
        for anchor_id in anchor_ids:
            anchor = self.knowledge.entity(anchor_id)
            base_type = str(anchor.metadata.get("base_type", anchor.entity_type))
            grouped_ids.setdefault(base_type, []).append(anchor_id)

        for entity_ids in grouped_ids.values():
            entity_ids = list(dict.fromkeys(entity_ids))
            if len(entity_ids) < 2:
                continue
            chains = [self._ancestors(entity_id) for entity_id in entity_ids]
            common = set(chains[0]).intersection(*(set(chain) for chain in chains[1:]))
            if common:
                lca_id = min(common, key=lambda candidate: sum(chain.index(candidate) for chain in chains))
                lca_index = self._index_by_id[lca_id]
                lca_similarity = self._entity_score(lca_id, query_vector, all_scores)
                additions.append(self._item(lca_index, lca_similarity, "joint_lca"))
                for chain in chains:
                    for intermediate_id in chain[1 : chain.index(lca_id)]:
                        intermediate_similarity = self._entity_score(intermediate_id, query_vector, all_scores)
                        additions.append(
                            self._item(
                                self._index_by_id[intermediate_id],
                                intermediate_similarity,
                                "joint_lca_intermediate",
                            )
                        )
            else:
                for chain in chains:
                    if len(chain) > 1:
                        fallback_id = chain[1]
                        additions.append(
                            self._item(
                                self._index_by_id[fallback_id],
                                self._entity_score(fallback_id, query_vector, all_scores),
                                "lca_parent_fallback",
                            )
                        )
        static_ids = {item.entity_id for item in static}
        priority = {
            "joint_lca": 0,
            "joint_lca_intermediate": 1,
            "dynamic_static_anchor": 2,
            "lca_parent_fallback": 3,
        }
        unique_items: list[RetrievalItem] = []
        seen: set[str] = set()
        ordered = sorted(
            additions,
            key=lambda item: (priority.get(item.source, 9), -float(item.similarity), item.entity_id),
        )
        for item in ordered:
            if item.source == "dynamic_static_anchor" and item.entity_id in static_ids:
                continue
            if item.entity_id not in seen:
                unique_items.append(item)
                seen.add(item.entity_id)
        maximum = int(self.config["retrieval"].get("hierarchy_expansion_top_k", 5))
        return unique_items[:maximum]

    def retrieve(
        self,
        method: str,
        query: str,
        query_date: pd.Timestamp,
        iteration: int,
        query_vector: np.ndarray | None = None,
        static_scores: np.ndarray | None = None,
    ) -> tuple[list[RetrievalItem], dict[str, Any]]:
        vector = self.embedder.encode([query])[0] if query_vector is None else query_vector
        stages: dict[str, dict[str, dict[str, float | int | None]]] = {}
        if method == "structured_prompt":
            candidates: list[RetrievalItem] = []
        elif method == "original_rag":
            candidates = self.original(vector, static_scores)
            stages["static"] = self._static_stage(vector, static_scores, original=True)
        elif method == "static_rag":
            candidates = self.static_direct(vector, static_scores)
            stages["static"] = self._static_stage(vector, static_scores)
        elif method == "raptor":
            scores = cosine_scores(vector, self.knowledge.embeddings) if static_scores is None else static_scores
            candidates = [self._item(i, float(scores[i]), "raptor")
                          for i in _top_indices(scores, int(self.config["raptor"].get("top_k", 5)))]
            for item in candidates:
                item.metadata["context_category"] = "raptor_tree"
            stages["static"] = {"collapsed_tree_top_k": _stage_summary(item.similarity for item in candidates)}
        elif method == "hierarchical_rag":
            static_seeds = self.static_direct(vector, static_scores)
            hierarchy_context = self._anchor_and_lca_expansion(
                [], static_seeds, vector, static_scores
            )
            relation_context = self._relation_context(
                [item.entity_id for item in static_seeds + hierarchy_context], vector, static_scores
            )
            candidates = static_seeds + hierarchy_context + relation_context
            stages["static"] = self._static_stage(vector, static_scores)
        elif method == "dynamic_rag":
            # This ablation intentionally exposes only dynamic foundation
            # objects; dynamic summaries are reserved for full HDRAG.
            static = self.static_direct(vector, static_scores)
            dynamic, dynamic_stage = self.dynamic_items(
                query, vector, query_date, iteration, foundation_only=True, with_stage=True
            )
            candidates = static + dynamic
            stages["static"] = self._static_stage(vector, static_scores)
            stages["dynamic"] = dynamic_stage
        elif method in {"hdrag", "hdrag_no_human_feedback"}:
            static_seeds = self.static_direct(vector, static_scores)
            dynamic, dynamic_stage = self.dynamic_items(query, vector, query_date, iteration, with_stage=True)
            hierarchy_context = self._anchor_and_lca_expansion(
                dynamic, static_seeds, vector, static_scores
            )
            relation_context = self._relation_context(
                [
                    item.entity_id
                    for item in static_seeds + hierarchy_context
                    if item.entity_id in self._index_by_id
                ],
                vector,
                static_scores,
            )
            # Direct evidence is followed by the declared combined anchor/LCA
            # expansion. Relations are explicit items and are never hidden inside
            # entity text.
            candidates = static_seeds + dynamic + hierarchy_context + relation_context
            stages["static"] = self._static_stage(vector, static_scores)
            stages["dynamic"] = dynamic_stage
        else:
            raise ValueError(f"Unsupported retrieval method: {method}")
        section = self.config["retrieval"]
        encoding_name = str(section.get("context_tokenizer", "o200k_base"))
        selected, budget_decisions = _deduplicate_and_budget(
            candidates,
            int(section.get("final_context_items", 15)),
            int(section.get("context_token_budget", 1500)),
            encoding_name,
        )
        final_composition: dict[str, dict[str, float | int | None]] = {}
        categories = {
            str(item.metadata.get("context_category", "other")) for item in selected
        }
        for category in sorted(categories):
            final_composition[category] = _stage_summary(
                item.similarity
                for item in selected
                if item.metadata.get("context_category", "other") == category
            )
        trace = {
            "method": method,
            "iteration": iteration,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "context_tokenizer": encoding_name,
            "context_tokens_estimated": token_estimate(_context_block(selected), encoding_name),
            "max_similarity": max((item.similarity for item in selected), default=None),
            "max_gate_score": max((item.gate_score for item in selected if item.gate_score is not None), default=None),
            "selected": [item.to_dict() for item in selected],
            "stages": stages,
            "final_composition": final_composition,
            "budget_decisions": budget_decisions,
        }
        return selected, trace

    def update_after_iteration(self, verified: pd.DataFrame, source_iteration: int, enabled: bool) -> dict[str, Any]:
        if not enabled:
            return {
                "added_records": 0,
                "new_dynamic_entities": 0,
                "evicted_records": 0,
                "retained_records": len(self.dynamic.record_order),
                "retained_base_entities": len(self.dynamic.base_entities),
            }
        return self.dynamic.add_verified_iteration(verified, source_iteration)

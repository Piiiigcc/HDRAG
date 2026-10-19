from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from .config import Config
from .embeddings import TextEmbedder, create_embedder
from .llm import LLMClient, create_llm_client, resolve_base_url, resolve_model_id
from .prompts import summary_prompt
from .provenance import normalize_evidence_status
from .types import Entity, Relation
from .utils import ensure_dir, file_sha256, read_jsonl, stable_hash, token_estimate, write_json, append_jsonl, truncate_to_token_budget


def review_knowledge_text(row: pd.Series | Any) -> str:
    label = getattr(row, "final_label", None) if not isinstance(row, pd.Series) else row.get("final_label")
    comment = getattr(row, "comment", "") if not isinstance(row, pd.Series) else row.get("comment", "")
    if label == "none":
        return f"App review: {comment}\nVerified label: no latent requirement."
    getter = (lambda key: row.get(key, "")) if isinstance(row, pd.Series) else (lambda key: getattr(row, key, ""))
    return (
        f"App review: {comment}\n"
        f"Verified label: latent requirement present.\n"
        f"Requirement category: {label}.\n"
        f"Annotated what component: {getter('what')}"
    )


@dataclass
class KnowledgeBase:
    entities: list[Entity]
    relations: list[Relation]
    embeddings: np.ndarray
    embedding_model: str
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if len(self.entities) != self.embeddings.shape[0]:
            raise ValueError("Entity and embedding counts differ")
        self._index = {entity.entity_id: index for index, entity in enumerate(self.entities)}

    def entity(self, entity_id: str) -> Entity:
        return self.entities[self._index[entity_id]]

    def vector(self, entity_id: str) -> np.ndarray:
        return self.embeddings[self._index[entity_id]]

    def indices(self, predicate: Any) -> np.ndarray:
        return np.asarray([index for index, entity in enumerate(self.entities) if predicate(entity)], dtype=int)

    def save(self, directory: str | Path, config: Config | None = None) -> Path:
        target = ensure_dir(directory)
        entity_path = target / "entities.jsonl"
        relation_path = target / "relations.jsonl"
        entity_path.unlink(missing_ok=True)
        relation_path.unlink(missing_ok=True)
        append_jsonl(entity_path, (entity.to_dict() for entity in self.entities))
        append_jsonl(relation_path, (relation.to_dict() for relation in self.relations))
        np.save(target / "embeddings.npy", self.embeddings.astype(np.float32, copy=False))
        write_json(
            target / "metadata.json",
            {**self.metadata, "embedding_model": self.embedding_model, "entities": len(self.entities), "relations": len(self.relations)},
        )
        usage = self.metadata.get("knowledge_construction_usage", [])
        pd.DataFrame(usage).to_csv(target / "knowledge_construction_usage.csv", index=False)
        if config is not None:
            write_json(target / "hierarchical_kb.json", [entity.to_dict() for entity in self.entities])
            write_json(target / "relations.json", [relation.to_dict() for relation in self.relations])
            write_json(target / "fixed_chunks.json", fixed_original_chunks(self.entities, config))
            write_json(
                target / "config_manifest.json",
                {
                    "config_file": config.source.name,
                    "config_sha256": file_sha256(config.source),
                    "knowledge_signature": self.metadata.get("knowledge_signature"),
                    "credential_values_recorded": False,
                    "endpoint_values_recorded": False,
                },
            )
        return target

    @classmethod
    def load(cls, directory: str | Path) -> "KnowledgeBase":
        target = Path(directory)
        entities = [Entity.from_dict(value) for value in read_jsonl(target / "entities.jsonl")]
        relations = [Relation.from_dict(value) for value in read_jsonl(target / "relations.jsonl")]
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        embeddings = np.load(target / "embeddings.npy")
        return cls(entities, relations, embeddings, metadata["embedding_model"], metadata)


def _base_graph(history: pd.DataFrame, logs: pd.DataFrame) -> tuple[list[Entity], list[Relation]]:
    entities: list[Entity] = []
    relations: list[Relation] = []
    for _, row in history.iterrows():
        review_id = str(row["review_id"])
        entities.append(
            Entity(
                entity_id=review_id,
                entity_type="review",
                text=review_knowledge_text(row),
                date=pd.Timestamp(row["date"]).isoformat(),
                metadata={
                    "final_label": row["final_label"],
                    "source_row": int(row["source_row"]),
                    "raw_text": str(row["comment"]),
                    "title": str(row.get("title", "")),
                    "author_id": str(row.get("author", "")),
                    "star": float(row["star"]) if str(row.get("star", "")).strip() else None,
                    "release_time": pd.Timestamp(row["date"]).isoformat(),
                },
            )
        )
        if row["final_label"] != "none":
            story_id = f"story_{stable_hash(review_id, row['user_story'])}"
            entities.append(
                Entity(
                    entity_id=story_id,
                    entity_type="user_story",
                    text=(
                        f"{row['final_label']} requirement. Actor: {row['who']}. "
                        f"Requested outcome: {row['what']}. Rationale: {row['why']}. User story: {row['user_story']}"
                    ),
                    date=pd.Timestamp(row["date"]).isoformat(),
                    metadata={
                        "review_id": review_id,
                        "final_label": row["final_label"],
                        "who": str(row["who"]),
                        "what": str(row["what"]),
                        "why": str(row["why"]),
                        "full_story": str(row["user_story"]),
                    },
                )
            )
            relations.append(
                Relation(
                    relation_id=f"rel_{stable_hash(story_id, review_id, 'extracted_from')}",
                    source_id=story_id,
                    target_id=review_id,
                    relation_type="extracted_from",
                    text="User story is extracted from its source review.",
                )
            )
            category_id = f"category_{row['final_label']}"
            relations.append(
                Relation(
                    relation_id=f"rel_{stable_hash(story_id, category_id, 'classified_as')}",
                    source_id=story_id,
                    target_id=category_id,
                    relation_type="classified_as",
                    text=f"User story is classified as {row['final_label']}.",
                )
            )
    for category in ["functional", "non-functional"]:
        entities.append(
            Entity(
                entity_id=f"category_{category}",
                entity_type="category",
                text=f"Requirements category: {category}.",
                metadata={"final_label": category},
            )
        )
    for row in logs.itertuples(index=False, name="UpdateLog"):
        entities.append(
            Entity(
                entity_id=row.log_id,
                entity_type="update_log",
                text=f"Product update ({row.requirement_category}): {row.logs}",
                date=pd.Timestamp(row.date).isoformat(),
                metadata={
                    "code": row.code,
                    "final_label": row.requirement_category,
                    "source_row": int(row.source_row),
                    "raw_text": str(row.logs),
                    "update_date": pd.Timestamp(row.date).isoformat(),
                },
            )
        )
        category_id = f"category_{row.requirement_category}"
        relations.append(
            Relation(
                relation_id=f"rel_{stable_hash(row.log_id, category_id, 'correspondence_with')}",
                source_id=row.log_id,
                target_id=category_id,
                relation_type="correspondence_with",
                text=f"Version-update entry corresponds with the {row.requirement_category} category.",
            )
        )
    return entities, relations


def fixed_original_chunks(entities: list[Entity], config: Config) -> list[dict[str, Any]]:
    size = int(config["retrieval"].get("original_chunk_words", 200))
    overlap = int(config["retrieval"].get("original_chunk_overlap_words", 20))
    step = max(1, size - overlap)
    chunks: list[dict[str, Any]] = []
    for entity in entities:
        if entity.layer != 0 or entity.entity_type not in {"review", "update_log"}:
            continue
        # Original RAG is a raw-text baseline: labels, annotations and graph
        # relation descriptions are deliberately excluded from its chunks.
        raw_text = str(entity.metadata.get("raw_text", entity.text))
        words = raw_text.split()
        texts = [raw_text] if len(words) <= size else [
            " ".join(words[start : start + size])
            for start in range(0, len(words), step)
            if words[start : start + size]
        ]
        for position, text in enumerate(texts):
            chunks.append(
                {
                    "chunk_id": f"chunk_{stable_hash(entity.entity_id, position, text)}",
                    "text": text,
                    "source_entity_id": entity.entity_id,
                    "chunk_index": position,
                    "date": entity.date,
                }
            )
    return chunks


def _reduce_embeddings(matrix: np.ndarray, config: Config, seed: int) -> tuple[np.ndarray, str]:
    if matrix.shape[0] <= 2:
        return matrix[:, : min(2, matrix.shape[1])], "identity"
    hierarchy = config["hierarchy"]
    try:
        import umap

        reducer = umap.UMAP(
            n_components=min(int(hierarchy.get("umap_n_components", 2)), matrix.shape[0] - 1),
            n_neighbors=min(int(hierarchy.get("umap_n_neighbors_max", 15)), matrix.shape[0] - 1),
            min_dist=float(hierarchy.get("umap_min_dist", 0.1)),
            metric=hierarchy.get("umap_metric", "cosine"),
            random_state=seed,
            transform_seed=seed,
        )
        return np.asarray(reducer.fit_transform(matrix), dtype=np.float32), "umap"
    except ImportError as exc:
        if not hierarchy.get("allow_extractive_fallback", False):
            raise RuntimeError("umap-learn is required by the formal hierarchy; install `.[embeddings]`.") from exc
        dimensions = min(2, matrix.shape[0] - 1, matrix.shape[1])
        return PCA(n_components=dimensions, random_state=seed).fit_transform(matrix).astype(np.float32), "pca-smoke-fallback"


def _gmm_labels(reduced: np.ndarray, config: Config, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    hierarchy = config["hierarchy"]
    minimum = int(hierarchy.get("min_cluster_size", 10))
    maximum = min(int(hierarchy.get("max_components", 50)), max(1, reduced.shape[0] // minimum))
    if maximum <= 1:
        return np.zeros(reduced.shape[0], dtype=int), {"components": 1, "bic": None, "candidates": 1}
    valid: list[tuple[float, GaussianMixture, np.ndarray]] = []
    for components in range(1, maximum + 1):
        model = GaussianMixture(
            n_components=components,
            covariance_type=hierarchy.get("gmm_covariance_type", "full"),
            n_init=int(hierarchy.get("gmm_n_init", 5)),
            reg_covar=float(hierarchy.get("gmm_reg_covar", 1e-6)),
            random_state=seed,
        )
        try:
            model.fit(reduced)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not model.converged_:
            continue
        # Hard assignment is required by the single-parent HDRAG hierarchy.
        labels = model.predict_proba(reduced).argmax(axis=1)
        counts = np.bincount(labels, minlength=components)
        bic_value = float(model.bic(reduced))
        if not np.isfinite(bic_value):
            continue
        if components == 1 or int(counts.min()) >= minimum:
            valid.append((bic_value, model, labels))
    if not valid:
        return np.zeros(reduced.shape[0], dtype=int), {"components": 1, "bic": None, "candidates": maximum}
    bic, model, labels = min(valid, key=lambda value: value[0])
    return labels.astype(int), {"components": int(model.n_components), "bic": bic, "candidates": maximum}


def _extractive_summary(texts: list[str], vectors: np.ndarray, max_members: int = 5) -> str:
    centroid = vectors.mean(axis=0)
    denominator = np.maximum(np.linalg.norm(vectors, axis=1) * max(float(np.linalg.norm(centroid)), 1e-12), 1e-12)
    scores = vectors @ centroid / denominator
    selected = np.argsort(-scores)[:max_members]
    joined = " ".join(texts[index].replace("\n", " ") for index in selected)
    return joined[:1400]


def _summarize_cluster(
    texts: list[str], vectors: np.ndarray, config: Config, summary_client: LLMClient | None, cache_key: str
) -> str:
    if summary_client is None:
        if not config["hierarchy"].get("allow_extractive_fallback", False):
            raise RuntimeError("Formal hierarchy summaries require the configured aggregation LLM")
        return _extractive_summary(texts, vectors)
    return _llm_reduce_summaries(texts, config, summary_client, cache_key)


def _llm_reduce_summaries(
    texts: list[str], config: Config, summary_client: LLMClient, cache_key: str
) -> str:
    budget = int(config["hierarchy"].get("summary_input_token_budget", 12000))
    maximum_items = int(config["hierarchy"].get("summary_batch_max_items", 80))
    current = [text.strip() for text in texts if text.strip()]
    if not current:
        return "Empty knowledge cluster."
    level = 0
    while len(current) > 1 or level == 0:
        batches: list[list[str]] = []
        batch: list[str] = []
        used = 128
        for text in current:
            clipped = truncate_to_token_budget(text, max(1, budget - 136))
            cost = token_estimate(clipped) + 8
            if batch and (used + cost > budget or len(batch) >= maximum_items):
                batches.append(batch)
                batch = []
                used = 128
            batch.append(clipped)
            used += cost
        if batch:
            batches.append(batch)
        next_level: list[str] = []
        for position, values in enumerate(batches):
            system, user = summary_prompt(values)
            result = summary_client.generate(
                system,
                user,
                "summary",
                cache_key=f"{cache_key}:level{level}:batch{position}:{stable_hash(*values)}",
            )
            if result.valid_json and result.content.strip():
                next_level.append(result.content.strip())
            elif config["hierarchy"].get("allow_extractive_fallback", False):
                next_level.append(" ".join(values)[:1400])
            else:
                raise RuntimeError(f"Hierarchy summary generation failed: {result.error or 'empty response'}")
        if len(next_level) == 1:
            return next_level[0]
        if len(next_level) >= len(current):
            # Guarantees progress even if each input nearly fills the budget.
            current = [" ".join(next_level[index : index + 2]) for index in range(0, len(next_level), 2)]
        else:
            current = next_level
        level += 1
    return current[0]


def _build_hierarchy(
    entities: list[Entity],
    embeddings: np.ndarray,
    embedder: TextEmbedder,
    config: Config,
    summary_client: LLMClient | None,
    maximum_layers_override: int | None = None,
) -> tuple[list[Entity], np.ndarray, list[dict[str, Any]]]:
    all_entities = list(entities)
    all_embeddings = [row for row in embeddings]
    current_entities = list(entities)
    current_vectors = embeddings
    layer_stats: list[dict[str, Any]] = []
    seed = int(config["project"].get("seed", 42))
    maximum_layers = int(
        maximum_layers_override
        if maximum_layers_override is not None
        else config["hierarchy"].get("max_static_layers", 3)
    )
    minimum = int(config["hierarchy"].get("min_cluster_size", 10))
    for layer in range(1, maximum_layers + 1):
        if len(current_entities) < 2 * minimum:
            break
        parents: list[Entity] = []
        group_stats: list[dict[str, Any]] = []
        type_groups: dict[tuple[str, ...], list[int]] = {}
        for position, entity in enumerate(current_entities):
            base_types = entity.metadata.get("base_types") or [entity.metadata.get("base_type", entity.entity_type)]
            key = tuple(sorted(str(value) for value in base_types))
            type_groups.setdefault(key, []).append(position)
        for group_number, (base_types, positions) in enumerate(sorted(type_groups.items())):
            if len(positions) < 2 * minimum:
                group_stats.append(
                    {"base_types": list(base_types), "input_nodes": len(positions), "summary_nodes": 0, "stopped": "too_small"}
                )
                continue
            group_vectors = current_vectors[np.asarray(positions, dtype=int)]
            reduced, reduction = _reduce_embeddings(group_vectors, config, seed + layer * 100 + group_number)
            labels, model_stats = _gmm_labels(reduced, config, seed + layer * 100 + group_number)
            unique_labels = sorted(np.unique(labels).tolist())
            if len(unique_labels) <= 1:
                group_stats.append({"base_types": list(base_types), "input_nodes": len(positions),
                                    "summary_nodes": 0, "stopped": "single_component", **model_stats})
                continue
            cluster_payloads: list[tuple[int, list[Entity], np.ndarray, str]] = []
            for label in unique_labels:
                local_positions = np.flatnonzero(labels == label)
                global_positions = [positions[int(local)] for local in local_positions]
                members = [current_entities[position] for position in global_positions]
                member_vectors = current_vectors[np.asarray(global_positions, dtype=int)]
                parent_id = f"summary_l{layer}_{stable_hash(*base_types, *(member.entity_id for member in members))}"
                cluster_payloads.append((int(label), members, member_vectors, parent_id))
            if summary_client is not None and len(cluster_payloads) > 1:
                with ThreadPoolExecutor(max_workers=min(int(config["llm"].get("concurrency", 1)), len(cluster_payloads))) as pool:
                    summaries = list(
                        pool.map(
                            lambda payload: _summarize_cluster(
                                [member.text for member in payload[1]],
                                payload[2],
                                config,
                                summary_client,
                                payload[3],
                            ),
                            cluster_payloads,
                        )
                    )
            else:
                summaries = [
                    _summarize_cluster(
                        [member.text for member in members], member_vectors, config, summary_client, parent_id
                    )
                    for _, members, member_vectors, parent_id in cluster_payloads
                ]
            for (label, members, _, parent_id), summary in zip(cluster_payloads, summaries, strict=True):
                parent = Entity(
                    entity_id=parent_id,
                    entity_type="cluster_summary",
                    text=summary,
                    layer=layer,
                    child_ids=[member.entity_id for member in members],
                    metadata={
                        "cluster": label,
                        "member_count": len(members),
                        "base_types": list(base_types),
                        "foundation_entity_type": base_types[0] if len(base_types) == 1 else "mixed",
                    },
                )
                for member in members:
                    member.parent_id = parent_id
                parents.append(parent)
            group_stats.append(
                {
                    "base_types": list(base_types),
                    "input_nodes": len(positions),
                    "summary_nodes": len(unique_labels),
                    "reduction": reduction,
                    **model_stats,
                }
            )
        if not parents:
            break
        parent_vectors = embedder.encode([parent.text for parent in parents])
        all_entities.extend(parents)
        all_embeddings.extend(row for row in parent_vectors)
        layer_stats.append(
            {"layer": layer, "input_nodes": len(current_entities), "summary_nodes": len(parents), "groups": group_stats}
        )
        current_entities = parents
        current_vectors = parent_vectors
    return all_entities, np.asarray(all_embeddings, dtype=np.float32), layer_stats


def _aggregate_relations(
    base_relations: list[Relation],
    entities: list[Entity],
    config: Config,
    summary_client: LLMClient | None,
) -> tuple[list[Relation], list[dict[str, int]]]:
    by_id = {entity.entity_id: entity for entity in entities}
    all_relations = list(base_relations)
    current = list(base_relations)
    stats: list[dict[str, int]] = []
    maximum_layers = int(config["hierarchy"].get("max_static_layers", 3))

    def parent(value: str) -> str:
        entity = by_id.get(value)
        return entity.parent_id if entity is not None and entity.parent_id else value

    for layer in range(1, maximum_layers + 1):
        groups: dict[tuple[str, str, str], list[Relation]] = {}
        for relation in current:
            source = parent(relation.source_id)
            target = parent(relation.target_id)
            if source == relation.source_id and target == relation.target_id:
                continue
            groups.setdefault((source, target, relation.relation_type), []).append(relation)
        if not groups:
            break
        aggregated: list[Relation] = []
        for (source, target, relation_type), children in sorted(groups.items()):
            relation_id = f"aggregate_rel_l{layer}_{stable_hash(source, target, relation_type, *(child.relation_id for child in children))}"
            texts = list(dict.fromkeys(child.text for child in children))
            if summary_client is not None and len(children) >= 3:
                text = _llm_reduce_summaries(texts, config, summary_client, relation_id)
            else:
                text = " ".join(texts)[:1400]
            aggregated.append(
                Relation(
                    relation_id=relation_id,
                    source_id=source,
                    target_id=target,
                    relation_type=relation_type,
                    text=text,
                    layer=layer,
                    child_relation_ids=[child.relation_id for child in children],
                    metadata={"child_count": len(children)},
                )
            )
        all_relations.extend(aggregated)
        stats.append({"layer": layer, "input_relations": len(current), "aggregated_relations": len(aggregated)})
        current = aggregated
    return all_relations, stats


def build_static_knowledge(
    config: Config,
    history: pd.DataFrame,
    logs: pd.DataFrame,
    embedder: TextEmbedder | None = None,
) -> KnowledgeBase:
    construction_started = time.perf_counter()
    embedder = embedder or create_embedder(config, "retrieval")
    entities, relations = _base_graph(history, logs)
    embedding_started = time.perf_counter()
    base_embeddings = embedder.encode([entity.text for entity in entities])
    embedding_seconds = time.perf_counter() - embedding_started
    summary_backend = config["hierarchy"].get("summary_backend")
    summary_client: LLMClient | None = None
    if not config["hierarchy"].get("allow_extractive_fallback", False):
        if not summary_backend:
            raise RuntimeError("hierarchy.summary_backend is required for formal hierarchy construction")
        summary_client = create_llm_client(config, summary_backend)
    hierarchy_started = time.perf_counter()
    all_entities, all_embeddings, layer_stats = _build_hierarchy(
        entities, base_embeddings, embedder, config, summary_client
    )
    hierarchy_seconds = time.perf_counter() - hierarchy_started
    relation_started = time.perf_counter()
    all_relations, relation_layer_stats = _aggregate_relations(
        relations, all_entities, config, summary_client
    )
    relation_seconds = time.perf_counter() - relation_started
    metadata = {
        "base_entities": len(entities),
        "summary_entities": len(all_entities) - len(entities),
        "total_entities": len(all_entities),
        "entity_type_counts": pd.Series([entity.entity_type for entity in all_entities]).value_counts().to_dict(),
        "entity_layer_counts": pd.Series([entity.layer for entity in all_entities]).value_counts().sort_index().to_dict(),
        "base_relations": len(relations),
        "aggregated_relations": len(all_relations) - len(relations),
        "total_relations": len(all_relations),
        "relation_type_counts": pd.Series([relation.relation_type for relation in all_relations]).value_counts().to_dict(),
        "relation_layer_counts": pd.Series([relation.layer for relation in all_relations]).value_counts().sort_index().to_dict(),
        "layer_stats": layer_stats,
        "relation_layer_stats": relation_layer_stats,
        "summary_backend": summary_backend if summary_client else "extractive-smoke-fallback",
        "resolved_summary_model_id": (
            resolve_model_id(config["llm"]["models"][summary_backend]) if summary_client else None
        ),
        "summary_endpoint_fingerprint": (
            stable_hash(
                resolve_base_url(config["llm"]["models"][summary_backend]) or "openai-sdk-default",
                length=24,
            )
            if summary_client
            else None
        ),
        "knowledge_construction_usage": summary_client.usage_records if summary_client else [],
        "knowledge_signature": knowledge_signature(config),
        "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
        "construction_timing": {
            "embedding_seconds": embedding_seconds,
            "hierarchy_seconds": hierarchy_seconds,
            "relation_aggregation_seconds": relation_seconds,
            "total_seconds": time.perf_counter() - construction_started,
        },
    }
    return KnowledgeBase(all_entities, all_relations, all_embeddings, embedder.name, metadata)


def knowledge_directory(config: Config) -> Path:
    return config.path("project", "output_root") / "knowledge_base"


def knowledge_signature(config: Config) -> str:
    frozen = config.path("project", "frozen_data_dir")
    summary_model = config["llm"]["models"].get(config["hierarchy"].get("summary_backend"), {})
    relevant = {
        "embeddings": config["embeddings"],
        "hierarchy": config["hierarchy"],
        "summary_model": config["llm"]["models"].get(config["hierarchy"].get("summary_backend"), {}),
        "resolved_summary_model_id": resolve_model_id(summary_model) if summary_model else None,
        "summary_endpoint_fingerprint": stable_hash(
            resolve_base_url(summary_model) or "openai-sdk-default", length=24
        ) if summary_model else None,
        "aggregation_temperature": config["llm"].get("aggregation_temperature"),
        "aggregation_max_output_tokens": config["llm"].get("aggregation_max_output_tokens"),
        "history_sha256": file_sha256(frozen / "historical_reviews.csv"),
        "logs_sha256": file_sha256(frozen / "historical_update_logs.csv"),
    }
    return stable_hash(json.dumps(relevant, ensure_ascii=False, sort_keys=True, default=str), length=40)


def load_or_build_static_knowledge(
    config: Config, history: pd.DataFrame, logs: pd.DataFrame, force: bool = False
) -> KnowledgeBase:
    directory = knowledge_directory(config)
    if not force and (directory / "metadata.json").exists():
        knowledge = KnowledgeBase.load(directory)
        if knowledge.metadata.get("knowledge_signature") == knowledge_signature(config):
            return knowledge
    knowledge = build_static_knowledge(config, history, logs)
    knowledge.save(directory, config=config)
    return knowledge

"""RAPTOR baseline with global/local soft clustering and collapsed-tree retrieval."""
from __future__ import annotations

import json
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .config import Config
from .embeddings import TextEmbedder
from .knowledge import KnowledgeBase, _base_graph, _summarize_cluster
from .llm import create_llm_client, resolve_model_id
from .provenance import normalize_evidence_status
from .types import Entity
from .utils import ensure_dir, file_sha256, stable_hash, token_estimate


_BUILD_LOCK = threading.Lock()

def _reduce(matrix: np.ndarray, dim: int, neighbors: int, seed: int, min_dist: float) -> np.ndarray:
    try:
        import umap
    except ImportError as exc:
        raise RuntimeError("Formal RAPTOR requires umap-learn; install .[embeddings]") from exc
    dimensions = min(dim, len(matrix) - 2, matrix.shape[1])
    if dimensions < 1:
        return matrix
    return np.asarray(umap.UMAP(n_components=dimensions, n_neighbors=max(2, min(neighbors, len(matrix)-1)),
                               metric="cosine", min_dist=min_dist, random_state=seed, transform_seed=seed,
                               init="random").fit_transform(matrix), dtype=np.float32)


def _soft_gmm(matrix: np.ndarray, settings: dict[str, Any], seed: int) -> list[np.ndarray]:
    if len(matrix) < 3:
        return [np.asarray([0], dtype=int) for _ in matrix]
    candidates = []
    # RAPTOR's upstream BIC search uses an exclusive upper bound.
    for k in range(1, min(int(settings.get("max_components", 50)), len(matrix))):
        model = GaussianMixture(n_components=k, covariance_type=settings.get("gmm_covariance_type", "full"),
                                n_init=int(settings.get("gmm_n_init", 1)),
                                reg_covar=float(settings.get("gmm_reg_covar", 1e-6)), random_state=seed)
        try:
            model.fit(matrix)
            if model.converged_ and np.isfinite(model.bic(matrix)):
                candidates.append((float(model.bic(matrix)), k, model))
        except (ValueError, np.linalg.LinAlgError):
            continue
    if not candidates:
        raise RuntimeError("No finite converged RAPTOR GMM candidate")
    _, _, best = min(candidates, key=lambda item: (item[0], item[1]))
    probabilities = best.predict_proba(matrix)
    threshold = float(settings.get("soft_membership_threshold", 0.1))
    memberships = []
    for row in probabilities:
        selected = np.flatnonzero(row > threshold)
        # A numerical guard prevents an unassigned leaf.
        memberships.append(selected if selected.size else np.asarray([int(row.argmax())]))
    return memberships


def raptor_clusters(matrix: np.ndarray, settings: dict[str, Any], seed: int) -> list[list[int]]:
    """Global followed by local clustering; an input can occur in several groups."""
    n = len(matrix)
    dimension = int(settings.get("reduction_dimension", 10))
    if n <= dimension + 1:
        return [list(range(n))] if n else []
    minimum_distance = float(settings.get("umap_min_dist", 0.1))
    global_neighbors = max(2, int(np.sqrt(n - 1))) if settings.get("global_neighbors", "sqrt") == "sqrt" else int(settings["global_neighbors"])
    reduced = _reduce(matrix, dimension, global_neighbors, seed, minimum_distance)
    global_memberships = _soft_gmm(reduced, settings, seed)
    result: list[list[int]] = []
    for global_label in sorted({int(k) for values in global_memberships for k in values}):
        indices = np.asarray([i for i, values in enumerate(global_memberships) if global_label in values], dtype=int)
        if len(indices) <= dimension + 1:
            result.append(indices.tolist())
            continue
        local_seed = seed + 1000 + global_label
        local = _reduce(matrix[indices], dimension, int(settings.get("local_neighbors", 10)), local_seed, minimum_distance)
        memberships = _soft_gmm(local, settings, local_seed)
        for local_label in sorted({int(k) for values in memberships for k in values}):
            members = indices[[i for i, values in enumerate(memberships) if local_label in values]].tolist()
            if members:
                result.append(members)
    # Identical posterior memberships can produce duplicate cluster sets.
    return [list(key) for key in dict.fromkeys(tuple(sorted(values)) for values in result)]


def _bounded_clusters(entities: list[Entity], matrix: np.ndarray, settings: dict[str, Any], seed: int,
                      depth: int = 0) -> list[list[int]]:
    clusters = raptor_clusters(matrix, settings, seed)
    result: list[list[int]] = []
    for cluster in clusters:
        tokens = sum(token_estimate(entities[i].text, str(settings.get("tokenizer", "cl100k_base"))) for i in cluster)
        if len(cluster) <= 1 or tokens <= int(settings.get("max_cluster_tokens", 3500)):
            result.append(cluster)
            continue
        if len(cluster) < len(entities) and depth < int(settings.get("max_recluster_depth", 8)):
            subgroups = _bounded_clusters([entities[i] for i in cluster], matrix[cluster], settings, seed+10000+depth, depth+1)
            result.extend([[cluster[i] for i in subgroup] for subgroup in subgroups])
        else:
            # A no-progress clustering is summarized in bounded batches by
            # _summarize_cluster; this guard prevents infinite recursion.
            result.append(cluster)
    return result


def build_raptor_knowledge(config: Config, history: pd.DataFrame, logs: pd.DataFrame,
                           embedder: TextEmbedder, summary_client=None) -> KnowledgeBase:
    settings = config["raptor"]
    leaves, _ = _base_graph(history, logs)
    # RAPTOR has no typed graph relations. All annotation-bearing historical
    # foundation entities share one clustering pool.
    leaves = deepcopy(leaves)
    for entity in leaves:
        entity.entity_id = "raptor_" + entity.entity_id
        entity.parent_id = None
    vectors = embedder.encode([entity.text for entity in leaves])
    all_entities, all_vectors = list(leaves), [row for row in vectors]
    current, current_vectors = leaves, vectors
    if summary_client is None:
        summary_client = create_llm_client(config, config["hierarchy"]["summary_backend"])
    stats = []
    seed = int(settings.get("seed", 42))
    for layer in range(1, int(settings.get("max_layers", 5))+1):
        if len(current) <= int(settings.get("reduction_dimension", 10))+1:
            break
        clusters = _bounded_clusters(current, current_vectors, settings, seed + layer*100)
        # Stop when summaries would not reduce the number of frontier nodes.
        if not clusters or len(clusters) >= len(current):
            break
        parents = []
        for indices in clusters:
            members = [current[i] for i in indices]
            parent_id = f"raptor_l{layer}_{stable_hash(*(member.entity_id for member in members))}"
            text = _summarize_cluster([member.text for member in members], current_vectors[indices], config, summary_client, parent_id)
            parents.append(Entity(parent_id, "raptor_summary", text, layer=layer,
                                  child_ids=[member.entity_id for member in members],
                                  metadata={"member_count": len(members), "membership": "soft_posterior_gt_0.1"}))
        parent_vectors = embedder.encode([parent.text for parent in parents])
        all_entities.extend(parents); all_vectors.extend(parent_vectors)
        stats.append({"layer": layer, "input_nodes": len(current), "summary_nodes": len(parents)})
        current, current_vectors = parents, parent_vectors
    return KnowledgeBase(all_entities, [], np.asarray(all_vectors, dtype=np.float32), embedder.name,
                         {"method": "raptor_study_adaptation", "frozen": True, "layer_stats": stats,
                          "source_rows": len(history), "evidence_status": normalize_evidence_status(config["project"].get("evidence_status")),
                          "construction_usage": getattr(summary_client, "usage_records", [])})


def load_or_build_raptor_knowledge(config: Config, history: pd.DataFrame, logs: pd.DataFrame,
                                  embedder: TextEmbedder) -> KnowledgeBase:
    frozen = config.path("project", "frozen_data_dir")
    signature = stable_hash(json.dumps(config["raptor"], sort_keys=True), embedder.name,
                            json.dumps(config["hierarchy"], sort_keys=True),
                            resolve_model_id(config["llm"]["models"][config["hierarchy"]["summary_backend"]]),
                            file_sha256(frozen / "historical_reviews.csv"), file_sha256(frozen / "historical_update_logs.csv"),
                            file_sha256(Path(__file__)), file_sha256(Path(__file__).with_name("knowledge.py")), length=40)
    directory = ensure_dir(config.path("project", "output_root") / "knowledge" / "raptor" / signature)
    with _BUILD_LOCK:
        if (directory / "metadata.json").exists():
            return KnowledgeBase.load(directory)
        knowledge = build_raptor_knowledge(config, history, logs, embedder)
        knowledge.metadata["knowledge_signature"] = signature
        knowledge.save(directory)
        return knowledge

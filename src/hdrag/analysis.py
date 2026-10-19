from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import Config
from .provenance import assert_observed_artifacts
from .data import load_frozen_data
from .embeddings import TextEmbedder, create_embedder
from .metrics import metric_row
from .utils import append_jsonl, ensure_dir, file_sha256, write_json
from .provenance import normalize_evidence_status


def _cosine_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right_norm = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    # Float32 round-off can otherwise yield values such as 1.000001 for
    # identical vectors, which is outside the mathematical cosine range.
    return np.clip(left_norm @ right_norm.T, -1.0, 1.0)


def compute_similarity_audit(config: Config, embedder: TextEmbedder | None = None) -> Path:
    history, test, _ = load_frozen_data(config)
    embedder = embedder or create_embedder(config, "evaluation")
    history_vectors = embedder.encode(history["comment"].astype(str).tolist())
    test_vectors = embedder.encode(test["comment"].astype(str).tolist())
    fixed_scores = _cosine_matrix(test_vectors, history_vectors)
    fixed_argmax = np.argmax(fixed_scores, axis=1)
    audit = test[["review_id", "date", "iteration", "has_requirement", "final_label", "exact_overlap_with_history"]].copy()
    audit["fixed_historical_max_similarity"] = fixed_scores[np.arange(len(test)), fixed_argmax]
    audit["fixed_historical_neighbor_id"] = history.iloc[fixed_argmax]["review_id"].to_numpy()
    audit["fixed_historical_exact_match"] = audit["exact_overlap_with_history"].astype(bool)

    # At contains frozen history plus feedback from completed earlier iterations only.
    test_to_test = _cosine_matrix(test_vectors, test_vectors)
    adaptive_scores: list[float] = []
    adaptive_ids: list[str] = []
    for index, row in test.reset_index(drop=True).iterrows():
        best_score = float(audit.iloc[index]["fixed_historical_max_similarity"])
        best_id = str(audit.iloc[index]["fixed_historical_neighbor_id"])
        prior = np.flatnonzero(test["iteration"].to_numpy() < int(row["iteration"]))
        if prior.size:
            local = int(prior[np.argmax(test_to_test[index, prior])])
            score = float(test_to_test[index, local])
            if score > best_score:
                best_score = score
                best_id = str(test.iloc[local]["review_id"])
        adaptive_scores.append(best_score)
        adaptive_ids.append(best_id)
    audit["adaptive_available_max_similarity"] = adaptive_scores
    audit["adaptive_available_neighbor_id"] = adaptive_ids
    audit["adaptive_neighbor_is_prior_test"] = audit["adaptive_available_neighbor_id"].str.startswith("test_")
    output = ensure_dir(config.path("project", "output_root") / "analysis") / "similarity_audit.csv"
    audit.to_csv(output, index=False)
    jsonl_output = output.parent / "historical_similarity_audit.jsonl"
    jsonl_output.unlink(missing_ok=True)
    append_jsonl(jsonl_output, audit.to_dict(orient="records"))
    write_json(
        output.with_suffix(".metadata.json"),
        {
            "embedding_model": embedder.name,
            "embedding_artifact": embedder.metadata(),
            "input_field": "comment (raw review content only)",
            "normalization": "L2; cosine clipped to [-1,1]",
            "fifo_applies_to_analysis_pool": False,
            "same_pool_for_all_methods_and_runs": True,
            "excluded_objects": ["current/future iteration", "user stories", "summaries", "categories", "version logs"],
            "fixed_scope": "all frozen historical reviews only",
            "adaptive_scope": "frozen history plus verified reviews from completed prior iterations",
            "rows": len(audit),
            "artifact_sha256": {output.name: file_sha256(output)},
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
        },
    )
    return output


def summarize_retrieval(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouping = ["model", "method", "run"]
    for keys, group in predictions.groupby(grouping, dropna=False, sort=True):
        selected = group["retrieval_selected_count"].fillna(0)
        base = {
            **dict(zip(grouping, keys, strict=True)),
            "reviews": len(group),
            "mean_selected_items": float(selected.mean()),
            "empty_retrieval_rate": float(selected.eq(0).mean()),
            "mean_max_similarity": float(group["retrieval_max_similarity"].dropna().mean())
            if group["retrieval_max_similarity"].notna().any()
            else np.nan,
            "mean_max_gate_score": float(group["retrieval_max_gate_score"].dropna().mean())
            if "retrieval_max_gate_score" in group and group["retrieval_max_gate_score"].notna().any()
            else np.nan,
        }
        source_values: dict[str, list[list[float]]] = {"static": [], "dynamic": [], "original": []}
        for trace_text in group["retrieval_trace"]:
            trace = json.loads(trace_text)
            buckets: dict[str, list[float]] = {"static": [], "dynamic": [], "original": []}
            for item in trace["selected"]:
                source = str(item["source"])
                bucket = "dynamic" if source == "dynamic" else "original" if source == "original_rag" else "static"
                buckets[bucket].append(float(item["similarity"]))
            for bucket, values in buckets.items():
                source_values[bucket].append(values)
        for bucket, review_values in source_values.items():
            nonempty = [values for values in review_values if values]
            base[f"{bucket}_empty_rate"] = 1.0 - len(nonempty) / len(review_values) if review_values else np.nan
            base[f"{bucket}_top1_mean"] = float(np.mean([max(values) for values in nonempty])) if nonempty else np.nan
            base[f"{bucket}_topk_mean"] = float(np.mean([np.mean(values) for values in nonempty])) if nonempty else np.nan
        rows.append(base)
    return pd.DataFrame(rows)


def summarize_retrieval_stages(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize raw, thresholded, gated and final retrieval stages separately.

    This produces the non-interchangeable stages required for Tables 10 and
    11, instead of deriving raw-candidate claims from final prompt contexts.
    """
    rows: list[dict[str, Any]] = []
    grouping = ["model", "method", "run"]
    for keys, group in predictions.groupby(grouping, dropna=False, sort=True):
        buckets: dict[tuple[str, str], list[dict[str, float | int | None]]] = {}
        for trace_text in group["retrieval_trace"]:
            trace = json.loads(trace_text)
            for source, stages in trace.get("stages", {}).items():
                for stage, values in stages.items():
                    buckets.setdefault((source, stage), []).append(values)
            selected = trace.get("selected", [])
            buckets.setdefault(("mixed", "final_context_items"), []).append(
                _stage_summary(float(item["similarity"]) for item in selected)
            )
        for (source, stage), values in buckets.items():
            nonempty = [value for value in values if int(value["count"]) > 0]
            rows.append(
                {
                    **dict(zip(grouping, keys, strict=True)),
                    "source": source,
                    "stage": stage,
                    "queries": len(values),
                    "coverage": len(nonempty) / len(values) if values else np.nan,
                    "top1_similarity_mean": float(np.mean([value["top1_similarity"] for value in nonempty])) if nonempty else np.nan,
                    "mean_top_k_similarity": float(np.mean([value["mean_similarity"] for value in nonempty])) if nonempty else np.nan,
                    "retrieved_items_mean": float(np.mean([value["count"] for value in values])) if values else np.nan,
                    "empty_retrieval_rate": 1.0 - len(nonempty) / len(values) if values else np.nan,
                }
            )
    return pd.DataFrame(rows)


def manuscript_retrieval_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the mutually traceable stage and final-composition tables.

    Table 11 uses only direct retrieval stages. Table 12 uses only final
    selected items, with mutually exclusive context categories.
    """
    table11_rows: list[dict[str, Any]] = []
    table12_rows: list[dict[str, Any]] = []
    grouping = ["model", "method", "run"]
    additional_categories = {"anchor", "lca", "intermediate", "parent_fallback", "relation", "hierarchy"}
    for keys, group in predictions.groupby(grouping, dropna=False, sort=True):
        identifiers = dict(zip(grouping, keys, strict=True))
        traces = [json.loads(value) for value in group["retrieval_trace"]]
        stage_specs: list[tuple[str, str, str]] = []
        method = str(identifiers["method"])
        if method not in {"original_rag", "static_rag", "hierarchical_rag", "dynamic_rag", "hdrag"}:
            continue
        if method == "original_rag":
            stage_specs.append(("historical_chunks", "direct_retrieval", "thresholded_top_k"))
        elif method in {"static_rag", "hierarchical_rag", "dynamic_rag", "hdrag"}:
            stage_specs.append(("static_foundation", "foundation_layer_seeds", "thresholded_top_k"))
        if method in {"dynamic_rag", "hdrag"}:
            stage_specs.append(("dynamic", "gated_dynamic_candidates", "gated_dynamic_candidates"))
        for source, display_stage, trace_stage in stage_specs:
            trace_source = "dynamic" if source == "dynamic" else "static"
            empty_stage = {"count": 0, "top1_similarity": None, "mean_similarity": None}
            values = [trace.get("stages", {}).get(trace_source, {}).get(trace_stage, empty_stage) for trace in traces]
            nonempty = [value for value in values if int(value.get("count") or 0) > 0]
            table11_rows.append(
                {
                    **identifiers,
                    "retrieval_source": source,
                    "retrieval_stage": display_stage,
                    "queries": len(values),
                    "coverage": len(nonempty) / len(values) if values else np.nan,
                    "mean_top1_similarity": float(np.mean([value["top1_similarity"] for value in nonempty])) if nonempty else np.nan,
                    "mean_similarity_retained_items": float(np.mean([value["mean_similarity"] for value in nonempty])) if nonempty else np.nan,
                    "mean_items": float(np.mean([value["count"] for value in values])) if values else np.nan,
                }
            )

        per_query: list[dict[str, int]] = []
        for trace in traces:
            counts = {"direct_historical": 0, "direct_dynamic": 0, "additional": 0, "final": 0}
            for item in trace.get("selected", []):
                category = str(item.get("metadata", {}).get("context_category", "other"))
                counts["final"] += 1
                if category == "direct_historical":
                    counts["direct_historical"] += 1
                elif category == "direct_dynamic":
                    counts["direct_dynamic"] += 1
                elif category in additional_categories:
                    counts["additional"] += 1
                else:
                    raise ValueError(f"Unclassified final context category {category!r} in {method}")
            if counts["direct_historical"] + counts["direct_dynamic"] + counts["additional"] != counts["final"]:
                raise AssertionError("Final context categories are not mutually exhaustive")
            per_query.append(counts)
        table12_rows.append(
            {
                **identifiers,
                "queries": len(per_query),
                "selected_historical_items_mean": float(np.mean([row["direct_historical"] for row in per_query])),
                "selected_dynamic_items_mean": float(np.mean([row["direct_dynamic"] for row in per_query])),
                "additional_anchor_hierarchy_relation_items_mean": float(np.mean([row["additional"] for row in per_query])),
                "final_context_items_mean": float(np.mean([row["final"] for row in per_query])),
            }
        )
    return pd.DataFrame(table11_rows), pd.DataFrame(table12_rows)


def evaluate_low_similarity_subsets(
    config: Config,
    predictions_paths: Iterable[str | Path],
    audit_path: str | Path | None = None,
) -> tuple[Path, Path]:
    audit_path = Path(audit_path) if audit_path else compute_similarity_audit(config)
    audit = pd.read_csv(audit_path)
    paths = [Path(path) for path in predictions_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    scope_map = {
        "fixed_historical": "fixed_historical_max_similarity",
        "adaptive_available": "adaptive_available_max_similarity",
        "actual_retrieval": "retrieval_max_similarity",
    }
    thresholds = [float(value) for value in config["analysis"]["similarity_thresholds"]]
    rows: list[dict[str, Any]] = []
    ids: dict[str, list[str]] = {}
    for scope, column in scope_map.items():
        merged = predictions.merge(
            audit[["review_id", "fixed_historical_max_similarity", "adaptive_available_max_similarity"]],
            on="review_id",
            how="left",
            validate="many_to_one",
        )
        if column not in merged:
            continue
        for threshold in thresholds:
            subset = merged[merged[column].fillna(-1.0) < threshold]
            key = f"{scope}_lt_{threshold:.2f}"
            ids[key] = sorted(subset["review_id"].unique().tolist())
            for keys, group in subset.groupby(["model", "method", "run"], dropna=False, sort=True):
                row = metric_row(group, scope=f"{scope}<{threshold:.2f}")
                row.update({"model": keys[0], "method": keys[1], "run": keys[2], "similarity_scope": scope, "threshold": threshold})
                rows.append(row)
    output_dir = ensure_dir(config.path("project", "output_root") / "analysis")
    metrics_path = output_dir / "low_similarity_subset_metrics.csv"
    ids_path = output_dir / "low_similarity_subset_ids.json"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    write_json(ids_path, ids)
    write_json(
        output_dir / "low_similarity_subset.metadata.json",
        {
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            "artifact_sha256": {
                metrics_path.name: file_sha256(metrics_path),
                ids_path.name: file_sha256(ids_path),
            },
            "source_artifacts": [
                *[{"file_name": path.name, "sha256": file_sha256(path)} for path in paths],
                {"file_name": Path(audit_path).name, "sha256": file_sha256(audit_path)},
            ],
            "primary_scope": config["analysis"].get("low_similarity_primary_scope", "adaptive_available"),
        },
    )
    return metrics_path, ids_path


def exact_duplicate_sensitivity(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for exclusion, mask in {
        "all": pd.Series(True, index=predictions.index),
        "exclude_history_exact_overlap": ~predictions["exact_overlap_with_history"].astype(bool),
        "exclude_all_exact_duplicates": ~(
            predictions["exact_overlap_with_history"].astype(bool)
            | predictions["exact_duplicate_within_split"].astype(bool)
        ),
    }.items():
        for keys, group in predictions[mask].groupby(["model", "method", "run"], sort=True):
            row = metric_row(group, scope=exclusion)
            row.update({"model": keys[0], "method": keys[1], "run": keys[2]})
            rows.append(row)
    return pd.DataFrame(rows)

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import Config
from .knowledge import knowledge_signature
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json


def summarize_cost_efficiency(config: Config, prediction_paths: Iterable[str | Path]) -> tuple[Path, Path, Path, Path]:
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    for keys, group in predictions.groupby(["model", "method", "run"], sort=True):
        model, method, run = keys
        input_tokens = int(group["prompt_tokens"].fillna(0).sum())
        output_tokens = int(group["completion_tokens"].fillna(0).sum())
        rows.append(
            {
                "model": model,
                "method": method,
                "run": run,
                "reviews": len(group),
                "total_inference_seconds": float(group["total_elapsed_seconds"].sum()),
                "latency_mean_seconds": float(group["total_elapsed_seconds"].mean()),
                "latency_p50_seconds": float(group["total_elapsed_seconds"].quantile(0.50)),
                "latency_p95_seconds": float(group["total_elapsed_seconds"].quantile(0.95)),
                "mean_prompt_tokens": float(group["prompt_tokens"].mean()),
                "mean_completion_tokens": float(group["completion_tokens"].mean()),
                "total_prompt_tokens": input_tokens,
                "total_completion_tokens": output_tokens,
                "mean_retrieved_items": float(group.get("retrieval_selected_count", pd.Series(0, index=group.index)).mean()),
            }
        )
        identification_corrections = int((group["pred_has_requirement"] != group["gt_has_requirement"]).sum())
        classification_corrections = int(
            (
                group["pred_has_requirement"].eq("yes")
                & group["gt_has_requirement"].eq("yes")
                & group["pred_label"].ne(group["gt_label"])
            ).sum()
        )
        errors.append(
            {
                "model": model,
                "method": method,
                "run": run,
                "predictions": len(group),
                "identification_errors": identification_corrections,
                "classification_errors": classification_corrections,
                "positive_story_predictions": int(group["gt_has_requirement"].eq("yes").sum()),
            }
        )
    output_dir = ensure_dir(config.path("project", "output_root") / "analysis")
    cost_path = output_dir / "cost_efficiency.csv"
    error_path = output_dir / "prediction_error_counts.csv"
    kb_path = output_dir / "knowledge_construction_cost.csv"
    dynamic_path = output_dir / "dynamic_update_cost.csv"
    pd.DataFrame(rows).to_csv(cost_path, index=False)
    pd.DataFrame(errors).to_csv(error_path, index=False)

    kb_directory = config.path("project", "output_root") / "knowledge_base"
    metadata_path = kb_directory / "metadata.json"
    usage_path = kb_directory / "knowledge_construction_usage.csv"
    kb_rows: list[dict[str, object]] = []
    formal_evidence = normalize_evidence_status(config.get("project", {}).get("evidence_status")) == "OBSERVED_FORMAL"
    if formal_evidence and not metadata_path.exists():
        raise FileNotFoundError("Formal cost reporting requires a rebuilt knowledge-base metadata.json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if formal_evidence and metadata.get("evidence_status") != "OBSERVED_FORMAL":
            raise ValueError("Formal cost reporting requires an OBSERVED_FORMAL knowledge base")
        if formal_evidence and metadata.get("knowledge_signature") != knowledge_signature(config):
            raise ValueError("Knowledge-base signature does not match the active formal configuration and frozen data")
        usage = pd.read_csv(usage_path) if usage_path.exists() and usage_path.stat().st_size > 1 else pd.DataFrame()
        if not usage.empty and "cached" in usage:
            cached_mask = usage["cached"].astype(str).str.casefold().isin({"true", "1"})
            executed_usage = usage[~cached_mask]
        else:
            executed_usage = usage
        summary_model_name = config["hierarchy"].get("summary_backend")
        prompt_tokens = int(executed_usage.get("prompt_tokens", pd.Series(dtype=float)).fillna(0).sum())
        completion_tokens = int(executed_usage.get("completion_tokens", pd.Series(dtype=float)).fillna(0).sum())
        timing = metadata.get("construction_timing", {})
        kb_rows.append(
            {
                "summary_model": summary_model_name,
                "aggregation_logical_calls": len(usage),
                "aggregation_api_calls": len(executed_usage),
                "aggregation_cached_calls": len(usage) - len(executed_usage),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "aggregation_elapsed_seconds": float(executed_usage.get("elapsed_seconds", pd.Series(dtype=float)).fillna(0).sum()),
                "embedding_seconds": timing.get("embedding_seconds"),
                "hierarchy_seconds": timing.get("hierarchy_seconds"),
                "relation_aggregation_seconds": timing.get("relation_aggregation_seconds"),
                "total_construction_seconds": timing.get("total_seconds"),
                "base_entities": metadata.get("base_entities"),
                "summary_entities": metadata.get("summary_entities"),
                "total_entities": metadata.get("total_entities", metadata.get("entities")),
                "base_relations": metadata.get("base_relations"),
                "aggregated_relations": metadata.get("aggregated_relations"),
                "total_relations": metadata.get("total_relations", metadata.get("relations")),
                "resolved_summary_model_id": metadata.get("resolved_summary_model_id"),
            }
        )
    pd.DataFrame(kb_rows).to_csv(kb_path, index=False)

    dynamic_rows: list[dict[str, object]] = []
    for prediction_path in paths:
        update_path = prediction_path.parent / "dynamic_updates.json"
        if not update_path.exists():
            continue
        first_row = pd.read_csv(prediction_path, nrows=1)
        identifiers = {column: first_row.iloc[0][column] for column in ["model", "method", "run"]}
        for update in json.loads(update_path.read_text(encoding="utf-8")):
            dynamic_rows.append({**identifiers, **update})
    dynamic_frame = pd.DataFrame(dynamic_rows)
    dynamic_frame.to_csv(dynamic_path, index=False)
    write_json(
        output_dir / "cost_efficiency.metadata.json",
        {
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            "artifact_sha256": {
                path.name: file_sha256(path) for path in (cost_path, error_path, kb_path, dynamic_path)
            },
            "source_artifacts": [
                {"file_name": path.name, "sha256": file_sha256(path)} for path in paths
            ],
            "timing_scope": {
                "knowledge_construction": "wall-clock components from knowledge-base metadata",
                "dynamic_updates": "executed aggregation call elapsed time by post-iteration update",
                "inference": "per-review observed inference timing",
            },
        },
    )
    return cost_path, error_path, kb_path, dynamic_path

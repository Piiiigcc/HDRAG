from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import Config
from .knowledge import knowledge_signature
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json, recorded_usage_total


def summarize_cost_efficiency(config: Config, prediction_paths: Iterable[str | Path]) -> tuple[Path, Path, Path, Path]:
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rows: list[dict[str, object]] = []
    workloads: list[dict[str, object]] = []
    for keys, group in predictions.groupby(["model", "method", "run"], sort=True):
        model, method, run = keys
        model_config = config["llm"]["models"].get(model, {})
        input_price = model_config.get("input_price_per_million")
        output_price = model_config.get("output_price_per_million")
        input_tokens = recorded_usage_total(group["prompt_tokens"])
        output_tokens = recorded_usage_total(group["completion_tokens"])
        cost = np.nan
        if input_price is not None and output_price is not None:
            cost = input_tokens / 1_000_000 * float(input_price) + output_tokens / 1_000_000 * float(output_price)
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
                "api_cost_configured_currency": cost,
                "cost_per_1000_reviews": cost / len(group) * 1000 if not np.isnan(cost) else np.nan,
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
        positives = group["gt_has_requirement"].eq("yes")
        proxy = int((group.loc[positives, "what_similarity_e2e"].fillna(0.0) < float(config["analysis"]["what_proxy_review_threshold"])).sum())
        workloads.append(
            {
                "model": model,
                "method": method,
                "run": run,
                "outputs_reviewed_if_full_oracle_protocol": len(group),
                "identification_correction_samples": identification_corrections,
                "classification_correction_samples": classification_corrections,
                "positive_story_outputs_reviewed": int(positives.sum()),
                "low_what_similarity_proxy_count": proxy,
                "proxy_is_not_observed_human_correction": True,
            }
        )
    output_dir = ensure_dir(config.path("project", "output_root") / "analysis")
    cost_path = output_dir / "cost_efficiency.csv"
    workload_path = output_dir / "human_workload.csv"
    kb_path = output_dir / "knowledge_construction_cost.csv"
    dynamic_path = output_dir / "dynamic_update_cost.csv"
    pd.DataFrame(rows).to_csv(cost_path, index=False)
    pd.DataFrame(workloads).to_csv(workload_path, index=False)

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
        summary_model = config["llm"]["models"].get(summary_model_name, {})
        prompt_tokens = recorded_usage_total(executed_usage["prompt_tokens"] if not executed_usage.empty else [])
        completion_tokens = recorded_usage_total(executed_usage["completion_tokens"] if not executed_usage.empty else [])
        price = np.nan
        if summary_model.get("input_price_per_million") is not None and summary_model.get("output_price_per_million") is not None:
            price = (
                prompt_tokens / 1_000_000 * float(summary_model["input_price_per_million"])
                + completion_tokens / 1_000_000 * float(summary_model["output_price_per_million"])
            )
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
                "api_cost_configured_currency": price,
            }
        )
    pd.DataFrame(kb_rows).to_csv(kb_path, index=False)

    dynamic_rows: list[dict[str, object]] = []
    for prediction_path in paths:
        update_path = prediction_path.parent / "dynamic_updates.json"
        if not update_path.exists():
            continue
        sample = pd.read_csv(prediction_path, nrows=1)
        identifiers = {column: sample.iloc[0][column] for column in ["model", "method", "run"]}
        for update in json.loads(update_path.read_text(encoding="utf-8")):
            dynamic_rows.append({**identifiers, **update})
    dynamic_frame = pd.DataFrame(dynamic_rows)
    if not dynamic_frame.empty:
        for column in ["prompt_tokens", "completion_tokens"]:
            recorded_usage_total(dynamic_frame[column])
        summary_model = config["llm"]["models"].get(config["hierarchy"].get("summary_backend"), {})
        if summary_model.get("input_price_per_million") is not None and summary_model.get("output_price_per_million") is not None:
            prompt_series = pd.to_numeric(dynamic_frame["prompt_tokens"], errors="raise")
            completion_series = pd.to_numeric(dynamic_frame["completion_tokens"], errors="raise")
            dynamic_frame["aggregation_cost_configured_currency"] = (
                prompt_series / 1_000_000 * float(summary_model["input_price_per_million"])
                + completion_series / 1_000_000 * float(summary_model["output_price_per_million"])
            )
        else:
            dynamic_frame["aggregation_cost_configured_currency"] = np.nan
    dynamic_frame.to_csv(dynamic_path, index=False)
    write_json(
        output_dir / "cost_efficiency.metadata.json",
        {
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            "artifact_sha256": {
                path.name: file_sha256(path) for path in (cost_path, workload_path, kb_path, dynamic_path)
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
    return cost_path, workload_path, kb_path, dynamic_path

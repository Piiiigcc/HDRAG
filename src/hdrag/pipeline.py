from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import numpy as np

from .config import Config
from .data import load_frozen_data
from .embeddings import TextEmbedder, create_embedder
from .knowledge import KnowledgeBase, load_or_build_static_knowledge
from .llm import LLMClient, create_llm_client, resolve_base_url, resolve_model_id
from .metrics import attach_what_scores, normalize_prediction, summarize_predictions
from .prompts import classification_prompt, forced_generation_prompt
from .provenance import normalize_evidence_status
from .retrieval import HDRAGRetriever
from .raptor import load_or_build_raptor_knowledge
from .types import RetrievalItem
from .utils import append_jsonl, ensure_dir, environment_metadata, file_sha256, read_json, stable_hash, write_json


def experiment_directory(config: Config, model: str, method: str, run: int) -> Path:
    return config.path("project", "output_root") / "experiments" / model / method / f"run_{run}"


def experiment_signature(config: Config, model: str, method: str, run: int) -> str:
    source_hashes = {
        path.name: file_sha256(path)
        for path in sorted((config.root / "src" / "hdrag").glob("*.py"))
    }
    frozen = config.path("project", "frozen_data_dir")
    model_config = config["llm"]["models"][model]
    payload = {
        "config": config.raw,
        "model": model,
        "method": method,
        "run": run,
        "resolved_model_id": resolve_model_id(model_config),
        "endpoint_fingerprint": stable_hash(resolve_base_url(model_config) or "openai-sdk-default", length=24),
        "frozen_test_sha256": file_sha256(frozen / "test_reviews.csv"),
        "source_hashes": source_hashes,
    }
    return stable_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str), length=40)


def _call_pair(
    client: LLMClient,
    review_id: str,
    review: str,
    contexts: list[RetrievalItem],
    force_generation: bool,
    cache_namespace: str,
    application_name: str | None = None,
) -> dict[str, Any]:
    system, user = classification_prompt(review, contexts, application_name=application_name)
    prediction = client.generate(system, user, "classification", cache_key=f"{cache_namespace}:{review_id}:classification")
    normalized = normalize_prediction(prediction.parsed)
    forced_result = None
    forced_normalized = normalize_prediction(None, forced=True)
    if force_generation:
        forced_system, forced_user = forced_generation_prompt(review, contexts)
        forced_result = client.generate(
            forced_system,
            forced_user,
            "forced_generation",
            cache_key=f"{cache_namespace}:{review_id}:forced",
        )
        forced_normalized = normalize_prediction(forced_result.parsed, forced=True)
    return {
        "prediction": prediction,
        "normalized": normalized,
        "forced_result": forced_result,
        "forced_normalized": forced_normalized,
    }


def _prediction_row(
    source: pd.Series,
    call: dict[str, Any],
    trace: dict[str, Any],
    model: str,
    method: str,
    run: int,
) -> dict[str, Any]:
    prediction = call["prediction"]
    pred = call["normalized"]
    forced_result = call["forced_result"]
    forced = call["forced_normalized"]
    pred_label = (
        pred["category"]
        if pred["has_requirement"] == "yes"
        else "none" if pred["has_requirement"] == "no" else "invalid"
    )
    selected = trace["selected"]
    calls = [prediction] + ([forced_result] if forced_result else [])
    def recorded_total(field: str) -> int | None:
        values = [getattr(result, field) for result in calls]
        return None if any(value is None for value in values) else sum(values)
    prompt_tokens = recorded_total("prompt_tokens")
    completion_tokens = recorded_total("completion_tokens")
    total_elapsed = prediction.elapsed_seconds + (forced_result.elapsed_seconds if forced_result else 0.0)
    return {
        "review_id": source["review_id"],
        "date": source["date"],
        "iteration": int(source["iteration"]),
        "comment": source["comment"],
        "model": model,
        "method": method,
        "run": int(run),
        "gt_has_requirement": source["has_requirement"],
        "gt_label": source["final_label"],
        "gt_who": source["who"],
        "gt_what": source["what"],
        "gt_why": source["why"],
        "gt_user_story": source["user_story"],
        "pred_has_requirement": pred["has_requirement"],
        "pred_label": pred_label,
        "pred_who": pred["who"],
        "pred_what": pred["what"],
        "pred_why": pred["why"],
        "pred_user_story": pred["user_story"],
        "pred_confidence": pred["confidence"],
        "pred_schema_valid": pred["schema_valid"],
        "pred_raw": prediction.content,
        "pred_error": prediction.error or "",
        "forced_label": forced["category"] if forced["schema_valid"] else "none",
        "forced_who": forced["who"],
        "forced_what": forced["what"],
        "forced_why": forced["why"],
        "forced_user_story": forced["user_story"],
        "forced_confidence": forced["confidence"],
        "forced_schema_valid": forced["schema_valid"] if forced_result else False,
        "forced_raw": forced_result.content if forced_result else "",
        "forced_error": (forced_result.error or "") if forced_result else "",
        "retrieval_selected_count": int(trace["selected_count"]),
        "retrieval_max_similarity": trace["max_similarity"],
        "retrieval_max_gate_score": trace["max_gate_score"],
        "retrieval_context_ids": json.dumps([item["entity_id"] for item in selected], ensure_ascii=False),
        "retrieval_context_sources": json.dumps([item["source"] for item in selected], ensure_ascii=False),
        "retrieval_context_similarities": json.dumps([item["similarity"] for item in selected]),
        "retrieval_trace": json.dumps(trace, ensure_ascii=False),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "classification_elapsed_seconds": prediction.elapsed_seconds,
        "forced_elapsed_seconds": forced_result.elapsed_seconds if forced_result else 0.0,
        "total_elapsed_seconds": total_elapsed,
        "response_cached": prediction.cached and (forced_result.cached if forced_result else True),
        "exact_overlap_with_history": bool(source.get("exact_overlap_with_history", False)),
        "exact_duplicate_within_split": bool(source.get("exact_duplicate_within_split", False)),
    }


def run_experiment(
    config: Config,
    model: str,
    method: str,
    run: int,
    force: bool = False,
    knowledge: KnowledgeBase | None = None,
    retrieval_embedder: TextEmbedder | None = None,
    evaluation_embedder: TextEmbedder | None = None,
    request_semaphore: threading.BoundedSemaphore | None = None,
) -> Path:
    output = ensure_dir(experiment_directory(config, model, method, run))
    predictions_path = output / "predictions.csv"
    signature = experiment_signature(config, model, method, run)
    metadata_path = output / "run_metadata.json"
    if predictions_path.exists() and metadata_path.exists() and not force:
        metadata = read_json(metadata_path)
        if metadata.get("experiment_signature") == signature:
            return output
    history, test, logs = load_frozen_data(config)
    retrieval_embedder = retrieval_embedder or create_embedder(config, "retrieval")
    evaluation_embedder = evaluation_embedder or create_embedder(config, "evaluation")
    if method == "raptor":
        knowledge = load_or_build_raptor_knowledge(config, history, logs, retrieval_embedder)
    else:
        knowledge = knowledge or load_or_build_static_knowledge(config, history, logs)
    if knowledge.embedding_model != retrieval_embedder.name:
        raise RuntimeError(
            f"Knowledge base uses {knowledge.embedding_model}, but retrieval uses {retrieval_embedder.name}; rebuild the knowledge base."
        )
    client = create_llm_client(config, model, request_semaphore=request_semaphore)
    retriever = HDRAGRetriever(
        config,
        knowledge,
        retrieval_embedder,
        request_semaphore=request_semaphore,
    )
    rows: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    leakage_rows: list[dict[str, Any]] = []
    correction_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    max_workers = int(config["llm"].get("concurrency", 1))
    cache_namespace = f"{model}:{method}:run{run}:{signature[:16]}"
    for iteration, group in test.groupby("iteration", sort=True):
        group = group.sort_values(["date", "review_id"], kind="stable")
        query_vectors = retrieval_embedder.encode(group["comment"].astype(str).tolist())
        static_score_matrix = None
        if method == "original_rag":
            static_score_matrix = retriever.original_score_matrix(query_vectors)
        elif method in {"static_rag", "raptor", "hierarchical_rag", "dynamic_rag", "hdrag", "hdrag_no_human_feedback"}:
            query_norms = np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
            knowledge_norms = np.maximum(np.linalg.norm(knowledge.embeddings, axis=1, keepdims=True), 1e-12)
            static_score_matrix = (query_vectors / query_norms) @ (knowledge.embeddings / knowledge_norms).T
        prepared: list[tuple[pd.Series, list[RetrievalItem], dict[str, Any]]] = []
        for position, (_, source) in enumerate(group.iterrows()):
            contexts, trace = retriever.retrieve(
                method,
                str(source["comment"]),
                pd.Timestamp(source["date"]),
                int(iteration),
                query_vector=query_vectors[position],
                static_scores=None if static_score_matrix is None else static_score_matrix[position],
            )
            prepared.append((source, contexts, trace))
        completed: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_id = {
                pool.submit(
                    _call_pair,
                    client,
                    str(source["review_id"]),
                    str(source["comment"]),
                    contexts,
                    bool(config["experiments"].get("force_generation_on_ground_truth_positive", True))
                    and source["has_requirement"] == "yes",
                    cache_namespace,
                    config.get("prompts", {}).get("application_name"),
                ): str(source["review_id"])
                for source, contexts, _ in prepared
            }
            for future in as_completed(future_to_id):
                review_id = future_to_id[future]
                completed[review_id] = future.result()
        for source, _, trace in prepared:
            prediction_row = _prediction_row(source, completed[str(source["review_id"])], trace, model, method, run)
            prediction_row["identification_correction"] = prediction_row["pred_has_requirement"] != prediction_row["gt_has_requirement"]
            prediction_row["classification_correction"] = (
                prediction_row["pred_has_requirement"] == "yes"
                and prediction_row["gt_has_requirement"] == "yes"
                and prediction_row["pred_label"] != prediction_row["gt_label"]
            )
            prediction_row["unique_corrected_sample"] = bool(
                prediction_row["identification_correction"] or prediction_row["classification_correction"]
            )
            rows.append(prediction_row)
            trace_rows.append({"review_id": source["review_id"], **trace})
            dynamic_items = [item for item in trace["selected"] if item["source"] == "dynamic"]
            leakage_rows.append(
                {
                    "review_id": source["review_id"],
                    "query_iteration": int(iteration),
                    "dynamic_items": len(dynamic_items),
                    "is_available_before_query": all(
                        int(item.get("metadata", {}).get("available_from_iteration", 0)) <= int(iteration)
                        and int(item.get("metadata", {}).get("source_iteration", -1)) < int(iteration)
                        for item in dynamic_items
                    ),
                    "source_iterations": [item.get("metadata", {}).get("source_iteration") for item in dynamic_items],
                }
            )
        feedback_enabled = method in {"dynamic_rag", "hdrag"}
        update = retriever.update_after_iteration(group, int(iteration), feedback_enabled)
        updates.append({"iteration": int(iteration), "feedback_enabled": feedback_enabled, **update})
        iteration_rows = pd.DataFrame([row for row in rows if row["iteration"] == int(iteration)])
        iteration_rows[iteration_rows["unique_corrected_sample"]].to_csv(
            output / f"corrected_samples_iteration_{int(iteration)}.csv", index=False
        )
        correction_rows.append(
            {
                "iteration": int(iteration),
                "reviewed_outputs": len(iteration_rows),
                "identification_correction_samples": int(iteration_rows["identification_correction"].sum()),
                "classification_correction_samples": int(iteration_rows["classification_correction"].sum()),
                "total_unique_corrected_samples": int(iteration_rows["unique_corrected_sample"].sum()),
                "correction_rate": float(iteration_rows["unique_corrected_sample"].mean()),
                "feedback_written_to_dynamic_store": feedback_enabled,
            }
        )
        pd.DataFrame(rows).to_csv(output / "predictions.partial.csv", index=False)
    predictions = pd.DataFrame(rows).sort_values(["iteration", "date", "review_id"], kind="stable")
    predictions = attach_what_scores(predictions, evaluation_embedder)
    predictions.to_csv(predictions_path, index=False)
    predictions.to_json(
        output / "predictions.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
        date_format="iso",
    )
    (output / "predictions.partial.csv").unlink(missing_ok=True)
    metrics = summarize_predictions(predictions)
    metrics.to_csv(output / "metrics.csv", index=False)
    metrics.to_csv(output / "metrics_by_iteration.csv", index=False)
    overall = metrics.loc[metrics["scope"].eq("overall")].iloc[0]
    write_json(output / "overall_metrics.json", json.loads(overall.to_json()))
    pd.DataFrame(client.usage_records).to_csv(output / "llm_usage.csv", index=False)
    write_json(output / "dynamic_updates.json", updates)
    trace_path = output / "retrieval_trace.jsonl"
    leakage_path = output / "leakage_audit.jsonl"
    trace_path.unlink(missing_ok=True)
    leakage_path.unlink(missing_ok=True)
    append_jsonl(trace_path, trace_rows)
    append_jsonl(leakage_path, leakage_rows)
    pd.DataFrame(correction_rows).to_csv(output / "post_iteration_correction_summary.csv", index=False)
    write_json(
        output / "run_metadata.json",
        {
            "model": model,
            "method": method,
            "run": run,
            "rows": len(predictions),
            "wall_seconds": time.perf_counter() - started,
            "environment": environment_metadata(config.root),
            "retrieval_embedding_model": retrieval_embedder.name,
            "retrieval_embedding_artifact": retrieval_embedder.metadata(),
            "evaluation_embedding_artifact": evaluation_embedder.metadata(),
            "evaluation_embedding_model": evaluation_embedder.name,
            "model_configuration": {
                key: config["llm"]["models"][model].get(key)
                for key in (
                    "backend",
                    "model_id",
                    "model_id_env",
                    "api_style",
                    "api_key_env",
                    "base_url_env",
                    "access_date",
                    "structured_output",
                    "send_sampling_parameters",
                )
            },
            "resolved_model_id": client.model_id,
            "endpoint_fingerprint": client.endpoint_id,
            "generation_configuration": {
                "temperature": config["llm"].get("temperature"),
                "top_p": config["llm"].get("top_p"),
                "max_output_tokens": config["llm"].get("max_output_tokens"),
                "per_experiment_concurrency": int(config["llm"].get("concurrency", 1)),
                "global_concurrency": int(
                    config["llm"].get("global_concurrency", config["llm"].get("concurrency", 1))
                ),
                "parallel_experiments": int(config["experiments"].get("parallel_jobs", 1)),
            },
            "config_file": config.source.name,
            "experiment_signature": signature,
            "artifact_sha256": {
                "predictions.csv": file_sha256(predictions_path),
                "metrics.csv": file_sha256(output / "metrics.csv"),
            },
            "input_sha256": {
                name: file_sha256(config.path("project", "frozen_data_dir") / name)
                for name in ("manifest.json", "historical_reviews.csv", "test_reviews.csv", "historical_update_logs.csv")
            },
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
        },
    )
    return output


def _execute_experiment_jobs(
    jobs: list[tuple[str, str, int]],
    parallel_jobs: int,
    worker: Callable[[tuple[str, str, int]], Path],
) -> list[Path]:
    """Execute independent experiment jobs concurrently while preserving output order."""
    if parallel_jobs <= 1 or len(jobs) <= 1:
        return [worker(job) for job in jobs]
    results: list[Path | None] = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=min(parallel_jobs, len(jobs))) as pool:
        future_to_index = {pool.submit(worker, job): index for index, job in enumerate(jobs)}
        for future in as_completed(future_to_index):
            results[future_to_index[future]] = future.result()
    if any(path is None for path in results):
        raise RuntimeError("One or more parallel experiment jobs did not return an output path")
    return [path for path in results if path is not None]


def run_matrix(config: Config, force: bool = False) -> list[Path]:
    history, test, logs = load_frozen_data(config)
    retrieval_embedder = create_embedder(config, "retrieval")
    evaluation_embedder = create_embedder(config, "evaluation")
    knowledge = load_or_build_static_knowledge(config, history, logs, force=False)
    # Prewarm the shared query-embedding cache before method-level parallelism.
    # This prevents duplicate model inference and concurrent writes for the same
    # iteration batch while leaving each method's retrieval state independent.
    for _, group in test.groupby("iteration", sort=True):
        ordered = group.sort_values(["date", "review_id"], kind="stable")
        retrieval_embedder.encode(ordered["comment"].astype(str).tolist())
    jobs = [
        (model, method, int(run))
        for model in config["experiments"]["models"]
        for method in config["experiments"]["methods"]
        for run in config["experiments"]["runs"]
    ]
    parallel_jobs = max(1, int(config["experiments"].get("parallel_jobs", 1)))
    global_concurrency = max(
        1,
        int(config["llm"].get("global_concurrency", config["llm"].get("concurrency", 1))),
    )
    request_semaphore = threading.BoundedSemaphore(global_concurrency)

    def worker(job: tuple[str, str, int]) -> Path:
        model, method, run = job
        return run_experiment(
            config,
            model,
            method,
            run,
            force=force,
            knowledge=knowledge,
            retrieval_embedder=retrieval_embedder,
            evaluation_embedder=evaluation_embedder,
            request_semaphore=request_semaphore,
        )

    return _execute_experiment_jobs(jobs, parallel_jobs, worker)


def run_human_loop_off_matrix(config: Config, force: bool = False) -> list[Path]:
    history, _, logs = load_frozen_data(config)
    retrieval_embedder = create_embedder(config, "retrieval")
    evaluation_embedder = create_embedder(config, "evaluation")
    knowledge = load_or_build_static_knowledge(config, history, logs, force=False)
    method = config["experiments"].get("human_loop_off_method", "hdrag_no_human_feedback")
    jobs = [
        (model, method, int(run))
        for model in config["experiments"]["models"]
        for run in config["experiments"]["runs"]
    ]
    parallel_jobs = max(1, int(config["experiments"].get("parallel_jobs", 1)))
    global_concurrency = max(
        1,
        int(config["llm"].get("global_concurrency", config["llm"].get("concurrency", 1))),
    )
    request_semaphore = threading.BoundedSemaphore(global_concurrency)

    def worker(job: tuple[str, str, int]) -> Path:
        model, selected_method, run = job
        return run_experiment(
            config,
            model,
            selected_method,
            run,
            force=force,
            knowledge=knowledge,
            retrieval_embedder=retrieval_embedder,
            evaluation_embedder=evaluation_embedder,
            request_semaphore=request_semaphore,
        )

    return _execute_experiment_jobs(jobs, parallel_jobs, worker)

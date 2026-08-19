from __future__ import annotations

import importlib.util
import os
import platform
from pathlib import Path
from typing import Any

from .config import Config
from .data import freeze_data
from .llm import create_llm_client, resolve_base_url, resolve_model_id
from .metrics import normalize_prediction
from .prompts import classification_prompt
from .provenance import normalize_evidence_status
from .utils import write_json


def validate_project(config: Config, formal: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    try:
        evidence_status = normalize_evidence_status(config.get("project", {}).get("evidence_status"))
        checks["project.evidence_status"] = evidence_status
        if formal and evidence_status != "OBSERVED_FORMAL":
            errors.append("Formal manuscript runs require project.evidence_status=OBSERVED_FORMAL.")
    except ValueError as exc:
        errors.append(str(exc))
    data_config = config.get("data")
    if not isinstance(data_config, dict):
        errors.append("A private configuration overlay must define the data section.")
    else:
        for key in ["historical_reviews", "historical_update_logs", "test_reviews"]:
            if not data_config.get(key):
                errors.append(f"Private configuration is missing data.{key}.")
                continue
            path = config.path("data", key)
            checks[f"data.{key}"] = {"file_name": path.name, "exists": path.exists()}
            if not path.exists():
                errors.append(f"Missing data file: {path}")
    if not errors and isinstance(data_config, dict):
        try:
            frozen = freeze_data(config)
            checks["data_freeze"] = {"ok": True, "manifest": str(frozen.manifest)}
        except Exception as exc:
            errors.append(f"Data freeze validation failed: {type(exc).__name__}: {exc}")
    backend = config["embeddings"].get("backend")
    if formal and backend == "sentence_transformers":
        package_extras = {
            "sentence_transformers": "embeddings",
            "umap": "embeddings",
            "openai": "llm",
            "torch": "bert",
            "transformers": "bert",
            "accelerate": "bert",
        }
        for package, extra in package_extras.items():
            available = importlib.util.find_spec(package) is not None
            checks[f"dependency.{package}"] = available
            if not available:
                errors.append(f"Formal mode requires Python package `{package}`; install `pip install -e '.[{extra}]'`.")
    for model_name in config["experiments"]["models"]:
        model = config["llm"]["models"][model_name]
        api_key_env = model.get("api_key_env")
        if api_key_env and not os.getenv(api_key_env):
            errors.append(f"Environment variable {api_key_env} is not set for {model_name}.")
        base_url = resolve_base_url(model)
        base_url_env = model.get("base_url_env")
        if model["backend"] == "openai_compatible" and not base_url:
            errors.append(
                f"Base URL is unset for {model_name}; set environment variable {base_url_env}."
                if base_url_env
                else f"llm.models.{model_name}.base_url is unset."
            )
        try:
            resolved_model_id = resolve_model_id(model)
        except RuntimeError as exc:
            errors.append(f"Invalid model ID for {model_name}: {exc}")
            resolved_model_id = None
        checks[f"api.{model_name}"] = {
            "api_key_env": api_key_env,
            "api_key_set": bool(os.getenv(api_key_env)) if api_key_env else False,
            "base_url_env": base_url_env,
            "base_url_set": bool(base_url) or model["backend"] == "openai",
            "model_id": resolved_model_id,
            "api_style": model.get("api_style", "chat"),
        }
    checks["hardware"] = {"machine": platform.machine(), "platform": platform.platform()}
    summary_backend = config["hierarchy"].get("summary_backend")
    if formal and summary_backend not in config["llm"]["models"]:
        errors.append(f"Hierarchy summary model `{summary_backend}` is not configured.")
    if formal:
        required_values = {
            "project.seed": (config["project"].get("seed"), 42),
            "embeddings.backend": (config["embeddings"].get("backend"), "sentence_transformers"),
            "embeddings.retrieval_model": (str(config["embeddings"].get("retrieval_model", "")).casefold(), "baai/bge-m3"),
            "embeddings.evaluation_model": (
                str(config["embeddings"].get("evaluation_model", "")).casefold(),
                "sentence-transformers/all-mpnet-base-v2",
            ),
            "embeddings.normalize": (config["embeddings"].get("normalize"), True),
            "hierarchy.max_static_layers": (config["hierarchy"].get("max_static_layers"), 3),
            "hierarchy.max_dynamic_layers": (config["hierarchy"].get("max_dynamic_layers"), 2),
            "hierarchy.min_cluster_size": (config["hierarchy"].get("min_cluster_size"), 10),
            "hierarchy.max_components": (config["hierarchy"].get("max_components"), 50),
            "hierarchy.umap_n_components": (config["hierarchy"].get("umap_n_components"), 2),
            "hierarchy.umap_n_neighbors_max": (config["hierarchy"].get("umap_n_neighbors_max"), 15),
            "hierarchy.umap_metric": (config["hierarchy"].get("umap_metric"), "cosine"),
            "hierarchy.gmm_covariance_type": (config["hierarchy"].get("gmm_covariance_type"), "full"),
            "hierarchy.gmm_n_init": (config["hierarchy"].get("gmm_n_init"), 5),
            "retrieval.static_similarity_threshold": (config["retrieval"].get("static_similarity_threshold"), 0.70),
            "retrieval.dynamic_gate_threshold": (config["retrieval"].get("dynamic_gate_threshold"), 0.60),
            "retrieval.static_top_k": (config["retrieval"].get("static_top_k"), 5),
            "retrieval.dynamic_top_k": (config["retrieval"].get("dynamic_top_k"), 5),
            "retrieval.hierarchy_expansion_top_k": (config["retrieval"].get("hierarchy_expansion_top_k"), 5),
            "retrieval.relation_context_top_k": (config["retrieval"].get("relation_context_top_k"), 3),
            "retrieval.final_context_items": (config["retrieval"].get("final_context_items"), 15),
            "retrieval.context_token_budget": (config["retrieval"].get("context_token_budget"), 1500),
            "retrieval.original_chunk_words": (config["retrieval"].get("original_chunk_words"), 200),
            "retrieval.original_chunk_overlap_words": (config["retrieval"].get("original_chunk_overlap_words"), 20),
            "retrieval.original_top_k": (config["retrieval"].get("original_top_k"), 5),
            "retrieval.original_similarity_threshold": (config["retrieval"].get("original_similarity_threshold"), None),
            "retrieval.dynamic_capacity_records": (config["retrieval"].get("dynamic_capacity_records"), 1000),
            "retrieval.time_half_life_days": (config["retrieval"].get("time_half_life_days"), 90),
            "llm.temperature": (config["llm"].get("temperature"), 0.2),
            "llm.top_p": (config["llm"].get("top_p"), 1.0),
            "llm.max_output_tokens": (config["llm"].get("max_output_tokens"), 4096),
            "llm.aggregation_temperature": (config["llm"].get("aggregation_temperature"), 0.1),
            "llm.aggregation_max_output_tokens": (config["llm"].get("aggregation_max_output_tokens"), 4096),
            "analysis.low_similarity_primary_scope": (
                config["analysis"].get("low_similarity_primary_scope"),
                "adaptive_available",
            ),
            "analysis.bootstrap_repetitions": (config["analysis"].get("bootstrap_repetitions"), 10000),
            "analysis.multiple_testing": (config["analysis"].get("multiple_testing"), "none"),
            "experiments.force_generation_on_ground_truth_positive": (
                config["experiments"].get("force_generation_on_ground_truth_positive"),
                False,
            ),
        }
        for name, (actual, required_value) in required_values.items():
            if actual != required_value:
                errors.append(f"Formal manuscript profile requires {name}={required_value!r}; found {actual!r}.")
        try:
            weights = {key: float(value) for key, value in config["retrieval"].get("gate_weights", {}).items()}
        except (TypeError, ValueError):
            weights = {}
        if weights != {"time": 0.3, "similarity": 0.5, "type": 0.2}:
            errors.append(f"Formal manuscript profile requires gate weights 0.3/0.5/0.2; found {weights}.")
        if len(config["experiments"].get("runs", [])) != 3:
            errors.append("Formal manuscript profile requires exactly three independent LLM runs.")
        if list(config["supervised"].get("seeds", [])) != [42, 43, 44]:
            errors.append("Formal manuscript profile requires supervised seeds [42, 43, 44].")
        iteration_ids = [
            int(item.get("id", -1))
            for item in (data_config or {}).get("iterations", [])
        ]
        if iteration_ids != list(range(1, 9)):
            errors.append(f"Formal manuscript profile requires iteration IDs 1..8; found {iteration_ids}.")
        configured_model_ids: set[str] = set()
        for model_name in config["experiments"].get("models", []):
            try:
                configured_model_ids.add(resolve_model_id(config["llm"]["models"][model_name]))
            except (KeyError, RuntimeError):
                pass
        required_model_ids = {
            "gpt-5-2025-08-07",
            "gpt-5-mini-2025-08-07",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen3-14B",
        }
        if configured_model_ids != required_model_ids:
            errors.append(
                "Formal manuscript profile requires exactly the four declared inference model IDs; "
                f"found {sorted(configured_model_ids)}."
            )
        for purpose, model_name in {
            "hierarchy.summary_backend": summary_backend,
            "annotation.semantic_consistency_model": config.get("annotation", {}).get("semantic_consistency_model"),
        }.items():
            try:
                model_id = resolve_model_id(config["llm"]["models"][str(model_name)])
            except (KeyError, RuntimeError):
                model_id = None
            if model_id != "Qwen/Qwen3-32B":
                errors.append(f"Formal manuscript profile requires {purpose} to resolve to Qwen/Qwen3-32B.")
    report = {"ok": not errors, "formal": formal, "errors": errors, "warnings": warnings, "checks": checks}
    write_json(config.path("project", "output_root") / "validation_report.json", report)
    return report


def check_api_endpoints(config: Config) -> dict[str, Any]:
    results: dict[str, Any] = {}
    review = str(config.get("validation", {}).get("api_check_review", "")).strip()
    if not review:
        raise ValueError("Private configuration must define validation.api_check_review")
    system, user = classification_prompt(
        review,
        [],
    )
    for model_name in config["experiments"]["models"]:
        model = config["llm"]["models"][model_name]
        try:
            client = create_llm_client(config, model_name)
            client.cache_enabled = False
            client.retries = 0
            response = client.generate(
                system,
                user,
                "classification",
                cache_key="external-api-connectivity-check",
            )
            normalized = normalize_prediction(response.parsed)
            ok = response.error is None and response.valid_json and normalized["schema_valid"]
            results[model_name] = {
                "ok": bool(ok),
                "model_id": client.model_id,
                "api_style": model.get("api_style", "chat"),
                "base_url_env": model.get("base_url_env"),
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "elapsed_seconds": response.elapsed_seconds,
                "valid_json": response.valid_json,
                "schema_valid": normalized["schema_valid"],
                "error": response.error,
            }
        except Exception as exc:
            results[model_name] = {
                "ok": False,
                "model_id": None,
                "api_style": model.get("api_style", "chat"),
                "base_url_env": model.get("base_url_env"),
                "error": f"{type(exc).__name__}: {exc}",
            }
    report = {"ok": bool(results) and all(row["ok"] for row in results.values()), "models": results}
    write_json(config.path("project", "output_root") / "api_check_report.json", report)
    return report

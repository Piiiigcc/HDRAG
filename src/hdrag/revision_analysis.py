"""Interval, human-output, correction and inference-resource analyses."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .bootstrap import _metric, _validate_pair
from .config import Config
from .data import load_frozen_data
from .provenance import assert_observed_artifacts
from .utils import ensure_dir, file_sha256, read_json, write_json

INTERVALS = ["<0.80", "[0.80,0.85)", "[0.85,0.90)", "[0.90,0.95)", ">=0.95"]
DIMENSIONS = ["correctness_faithfulness", "coverage", "actionability"]
HUMAN_METHODS = ["structured_prompt", "original_rag", "raptor", "hdrag"]


def interval_labels(values: pd.Series) -> pd.Series:
    scores = pd.to_numeric(values, errors="raise")
    if scores.isna().any() or ((scores < -1) | (scores > 1)).any():
        raise ValueError("Prior-review cosine scores must be finite values in [-1,1]")
    return pd.cut(scores, bins=[-np.inf, .80, .85, .90, .95, np.inf],
                  labels=INTERVALS, right=False).astype(str)


def interval_tables(audit: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if audit["review_id"].duplicated().any():
        raise ValueError("Similarity audit must have exactly one row per review_id")
    if not audit["final_label"].isin(["none", "functional", "non-functional"]).all():
        raise ValueError("Similarity audit has unknown ground-truth labels")
    if "has_requirement" in audit and (not audit["has_requirement"].isin(["yes", "no"]).all() or
        not audit["has_requirement"].eq("yes").eq(audit["final_label"].ne("none")).all()):
        raise ValueError("Similarity audit requirement flags and labels disagree")
    audit = audit.copy()
    audit["interval"] = interval_labels(audit["adaptive_available_max_similarity"])
    composition = pd.crosstab(audit["interval"], audit["final_label"]).reindex(index=INTERVALS, columns=["none", "functional", "non-functional"], fill_value=0)
    composition["N"] = composition.sum(axis=1)
    composition["requirement_positive"] = composition["functional"] + composition["non-functional"]
    composition = composition.reset_index()
    rows = []
    for (model, method), group in predictions.groupby(["model", "method"], sort=True):
        _validate_pair(group, group)
        expected_ids = set(audit["review_id"])
        if set(group["review_id"]) != expected_ids:
            raise ValueError(f"Audit and prediction review sets differ for {model}/{method}")
        merged = group.merge(audit[["review_id", "interval", "final_label", "iteration"]], on="review_id", validate="many_to_one", suffixes=("", "_audit"))
        if not merged["gt_label"].eq(merged["final_label"]).all() or not merged["iteration"].eq(merged["iteration_audit"]).all():
            raise ValueError("Prediction ground truth or iteration does not match similarity audit")
        for interval in INTERVALS:
            for run in [1, 2, 3]:
                subset = merged.loc[merged["interval"].eq(interval) & merged["run"].eq(run)]
                if subset.empty:
                    raise ValueError(f"Empty similarity interval: {interval}")
                rows.append({"model": model, "method": method, "interval": interval, "run": run,
                             "n": len(subset), "positive_n": int(subset["gt_has_requirement"].eq("yes").sum()),
                             **{metric: _metric(subset, metric) for metric in ["identification_f1", "classification_macro_f1", "what_similarity"]}})
    by_run = pd.DataFrame(rows)
    summary = by_run.groupby(["model", "method", "interval"], sort=False).agg(
        n=("n", "first"), positive_n=("positive_n", "first"), runs=("run", "nunique"),
        identification_f1_mean=("identification_f1", "mean"), identification_f1_sd=("identification_f1", "std"),
        classification_macro_f1_mean=("classification_macro_f1", "mean"), classification_macro_f1_sd=("classification_macro_f1", "std"),
        what_similarity_mean=("what_similarity", "mean"), what_similarity_sd=("what_similarity", "std")).reset_index()
    return composition, by_run, summary


def run_interval_analysis(config: Config, prediction_paths: Iterable[str | Path]) -> list[Path]:
    if config["analysis"].get("similarity_intervals", [.80,.85,.90,.95]) != [.80,.85,.90,.95]:
        raise ValueError("configured study requires the canonical mutually exclusive similarity intervals")
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    output = ensure_dir(config.path("project", "output_root") / "analysis")
    audit_path = output / "similarity_audit.csv"
    metadata = read_json(audit_path.with_suffix(".metadata.json"))
    if metadata.get("embedding_model") != "sentence-transformers/all-mpnet-base-v2":
        raise ValueError("configured study prior-review intervals require the all-mpnet-base-v2 comment audit")
    if metadata.get("artifact_sha256", {}).get(audit_path.name) != file_sha256(audit_path):
        raise ValueError("Similarity audit SHA-256 binding is absent or invalid; rerun similarity")
    if metadata.get("evidence_status") != "OBSERVED_FORMAL":
        raise ValueError("Observed interval reporting requires OBSERVED_FORMAL audit metadata")
    frames = interval_tables(pd.read_csv(audit_path), pd.concat([pd.read_csv(path) for path in paths], ignore_index=True))
    outputs = []
    for name, frame in zip(["prior_similarity_label_composition", "interval_performance_by_run", "interval_performance_mean_sd"], frames):
        target = output / f"{name}.csv"; frame.to_csv(target, index=False); outputs.append(target)
    write_json(output / "interval_analysis.metadata.json", {
        "evidence_status": "OBSERVED_FORMAL", "encoder": metadata["embedding_model"],
        "scope": "historical raw comments plus all completed prior iterations, independent of FIFO",
        "intervals": INTERVALS, "run_aggregation": "metric per run, mean and sample SD ddof=1 over runs1,2,3",
        "source_artifacts": [{"file_name": path.name, "sha256": file_sha256(path)} for path in [audit_path, *paths]],
        "artifact_sha256": {path.name: file_sha256(path) for path in outputs}})
    return outputs


def human_sample_ids(test: pd.DataFrame, sample_size: int = 100, seed: int = 42) -> list[str]:
    positive = test.loc[test["has_requirement"].eq("yes")].sort_values("review_id")
    if sample_size < 1 or sample_size > len(positive):
        raise ValueError("Human sample size must be between 1 and the positive review count")
    strata = list(positive.groupby(["iteration", "final_label"], sort=True))
    quotas = np.array([len(group) for _, group in strata], dtype=float) * sample_size / len(positive)
    counts = np.floor(quotas).astype(int)
    for i in np.argsort(-(quotas-counts), kind="stable")[:sample_size-int(counts.sum())]:
        counts[i] += 1
    rng = np.random.default_rng(seed)
    selected = []
    for (_, group), n in zip(strata, counts):
        selected.extend(rng.choice(group["review_id"].to_numpy(), int(n), replace=False).tolist())
    return sorted(selected)


def prepare_human_assessment(config: Config, prediction_paths: Iterable[str | Path], run: int = 1) -> list[Path]:
    paths = [Path(path) for path in prediction_paths]; assert_observed_artifacts(paths)
    _, test, _ = load_frozen_data(config)
    ids = human_sample_ids(test)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    predictions = predictions.loc[predictions["model"].eq("qwen3_32b") & predictions["method"].isin(HUMAN_METHODS) & predictions["run"].eq(run) & predictions["review_id"].isin(ids)].copy()
    if len(predictions) != 400 or predictions.duplicated(["review_id", "method"]).any():
        raise ValueError("Human study requires 100 complete outputs for each of four methods in the fixed run")
    rng = np.random.default_rng(42)
    predictions = predictions.iloc[rng.permutation(len(predictions))].reset_index(drop=True)
    predictions["output_id"] = [f"O{i:04d}" for i in range(1, len(predictions)+1)]
    output = ensure_dir(config.path("project", "output_root") / "human_assessment")
    blind = output / "blinded_outputs.csv"
    predictions[["output_id", "comment", "gt_what", "pred_what"]].to_csv(blind, index=False)
    key = output / "private_blinding_key.csv"
    predictions[["output_id", "review_id", "method", "model", "run"]].to_csv(key, index=False)
    template = output / "ratings_template.csv"
    pd.DataFrame([{"output_id": row.output_id, "evaluator": evaluator, "dimension": dim, "score": ""}
                  for row in predictions.itertuples() for evaluator in ["E1", "E2"] for dim in DIMENSIONS]).to_csv(template, index=False)
    write_json(output / "assessment_design.json", {"sample_review_ids": ids, "seed": 42, "fixed_run": run,
               "model": "qwen3_32b", "methods": HUMAN_METHODS, "strata": "iteration x positive true label",
               "quota_method": "largest remainder, stable lexicographic tie break", "ratings_per_output": 6,
               "source_artifacts": [{"file_name": path.name, "sha256": file_sha256(path)} for path in paths],
               "evidence_status": "OBSERVED_FORMAL"})
    return [blind, key, template]


def human_rating_tables(ratings: pd.DataFrame, key: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if key["output_id"].duplicated().any() or ratings.duplicated(["output_id", "evaluator", "dimension"]).any():
        raise ValueError("Duplicate output keys or ratings")
    if not ratings["score"].dropna().isin([0, 1, 2]).all() or set(ratings["dimension"]) != set(DIMENSIONS):
        raise ValueError("Every dimension needs integer scores 0,1,2")
    if set(ratings["output_id"]) != set(key["output_id"]):
        raise ValueError("Every blinded output must have ratings")
    evaluators = sorted(ratings["evaluator"].unique())
    if len(evaluators) != 2:
        raise ValueError("Exactly two evaluators are required")
    counts = ratings.groupby(["output_id", "dimension"]).size()
    if len(counts) != len(key)*3 or not counts.eq(2).all():
        raise ValueError("Every output and dimension needs two independent ratings")
    merged = ratings.merge(key, on="output_id", validate="many_to_one")
    rows = []
    for (method, dim), group in merged.groupby(["method", "dimension"], sort=True):
        scores = group["score"].dropna()
        # A review contributes an averaged score only with both independent ratings.
        per_output = group.groupby("output_id")["score"].agg(lambda values: values.mean() if values.notna().sum() == 2 else np.nan)
        rows.append({"method": method, "dimension": dim, "mean": per_output.mean(), "sd": per_output.std(ddof=1),
                     "ratings": len(scores), "missing_ratings": int(group["score"].isna().sum()), "complete_review_scores": int(per_output.notna().sum()), **{f"score_{value}_proportion": scores.eq(value).mean() for value in [0, 1, 2]}})
    agreement = []
    for dim, group in ratings.groupby("dimension", sort=True):
        paired = group.pivot(index="output_id", columns="evaluator", values="score").dropna()
        agreement.append({"dimension": dim, "paired_outputs": len(paired),
                          "linear_weighted_cohen_kappa": cohen_kappa_score(paired[evaluators[0]], paired[evaluators[1]], labels=[0,1,2], weights="linear") if len(paired) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(agreement)


def summarize_human_assessment(ratings_path: str | Path, key_path: str | Path, output_dir: str | Path) -> list[Path]:
    ratings_path, key_path = Path(ratings_path), Path(key_path)
    outputs = []
    for name, table in zip(["human_ratings", "human_weighted_kappa"], human_rating_tables(pd.read_csv(ratings_path), pd.read_csv(key_path))):
        path = ensure_dir(output_dir) / f"{name}.csv"; table.to_csv(path, index=False); outputs.append(path)
    write_json(Path(output_dir) / "human_ratings.metadata.json", {"source_artifacts": [{"file_name": path.name, "sha256": file_sha256(path)} for path in [ratings_path,key_path]],
               "rating_scale": [0,1,2], "sd_unit": "per-output two-evaluator mean ratings, ddof=1",
               "kappa_unit": "paired method outputs pooled across methods; linear weights",
               "missing_rating_policy": "never impute; only complete two-rater pairs form review means and kappa; proportions use observed individual ratings",
               "evidence_status": "USER_SUPPLIED_RATINGS_NOT_INDEPENDENTLY_AUTHENTICATED",
               "artifact_sha256": {path.name: file_sha256(path) for path in outputs}})
    return outputs


def correction_resource_tables(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, resources = [], []
    for (model, method), group in predictions.groupby(["model", "method"], sort=True):
        _validate_pair(group, group)
        for run, run_frame in group.groupby("run", sort=True):
            run_frame = run_frame.copy()
            for column in ["prompt_tokens", "completion_tokens", "total_elapsed_seconds"]:
                values = pd.to_numeric(run_frame[column], errors="coerce")
                if not np.isfinite(values.to_numpy(dtype=float)).all() or values.lt(0).any():
                    raise ValueError(f"Resource accounting requires complete non-negative API usage: {column}")
                if column != "total_elapsed_seconds" and values.mod(1).ne(0).any():
                    raise ValueError(f"Token counts must be integers: {column}")
                run_frame[column] = values
            for iteration, part in [("all", run_frame), *run_frame.groupby("iteration", sort=True)]:
                identification = part["gt_has_requirement"].ne(part["pred_has_requirement"])
                classification = part["gt_has_requirement"].eq("yes") & part["pred_has_requirement"].eq("yes") & part["gt_label"].ne(part["pred_label"])
                rows.append({"model": model, "method": method, "run": run, "iteration": iteration, "n": len(part),
                             "identification_corrections": int(identification.sum()), "classification_corrections": int(classification.sum()),
                             "unique_corrected_reviews": int((identification|classification).sum()), "proportion": float((identification|classification).mean())})
            resources.append({"model": model, "method": method, "run": run,
                              **{f"{name}_per_1000": float(run_frame[column].sum()*1000/len(run_frame))
                                 for name, column in [("input_tokens","prompt_tokens"),("output_tokens","completion_tokens"),("inference_seconds","total_elapsed_seconds")]}})
    corrections = pd.DataFrame(rows)
    corrections_summary = corrections.groupby(["model","method","iteration"], sort=False).agg(
        n=("n", "first"),
        identification_errors_mean=("identification_corrections", "mean"), identification_errors_sd=("identification_corrections", "std"),
        category_errors_mean=("classification_corrections", "mean"), category_errors_sd=("classification_corrections", "std"),
        corrected_mean=("unique_corrected_reviews","mean"), corrected_sd=("unique_corrected_reviews","std"),
        proportion_mean=("proportion","mean"), proportion_sd=("proportion","std"), runs=("run","nunique")).reset_index()
    resources = pd.DataFrame(resources).groupby(["model","method"], sort=False).agg(
        input_tokens_per_1000=("input_tokens_per_1000","mean"), output_tokens_per_1000=("output_tokens_per_1000","mean"),
        inference_seconds_per_1000=("inference_seconds_per_1000","mean")).reset_index()
    return corrections_summary, resources


def run_correction_resource_analysis(config: Config, prediction_paths: Iterable[str | Path]) -> list[Path]:
    paths = [Path(path) for path in prediction_paths]; assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    output = ensure_dir(config.path("project", "output_root") / "analysis")
    outputs = []
    for name, table in zip(["label_corrections_mean_sd", "inference_resources_per_1000"], correction_resource_tables(predictions)):
        path = output / f"{name}.csv"; table.to_csv(path,index=False); outputs.append(path)
    write_json(output/"correction_resources.metadata.json", {"evidence_status": "OBSERVED_FORMAL", "run_sd_ddof":1,
               "correction_scope":"label errors only, excludes story edits and human time",
               "resource_scope":"recorded task inference only; excludes index construction; seconds sum request elapsed time, not parallel wall time",
               "token_scope":"complete provider-reported input/output usage; input includes task instructions, review and retrieved context; missing usage is rejected",
               "source_artifacts":[{"file_name":path.name,"sha256":file_sha256(path)} for path in paths],
               "artifact_sha256":{path.name:file_sha256(path) for path in outputs}})
    return outputs

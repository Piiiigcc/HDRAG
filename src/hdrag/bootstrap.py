from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import Config
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json


def _metric(frame: pd.DataFrame, name: str) -> float:
    # Use the same definition for observed and resampled metrics, including
    # invalid binary output handling: any non-yes output misses a positive.
    return _weighted_metric(frame, np.ones(len(frame), dtype=np.int64), name)


def _what_values(frame: pd.DataFrame) -> np.ndarray:
    if "what_similarity_e2e" not in frame:
        raise ValueError("Missing end-to-end what scores")
    positive = frame["gt_has_requirement"].eq("yes").to_numpy()
    predicted_positive = frame["pred_has_requirement"].eq("yes").to_numpy()
    valid = np.ones(len(frame), dtype=bool)
    if "pred_schema_valid" in frame:
        flags = frame["pred_schema_valid"].map({True: True, False: False, "True": True, "False": False,
                                                "true": True, "false": False, 1: True, 0: False})
        if flags.isna().any():
            raise ValueError("Unrecognized schema-valid flag")
        valid = flags.to_numpy(dtype=bool)
    scored = positive & predicted_positive & valid
    numeric = pd.to_numeric(frame["what_similarity_e2e"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric[scored]).all() or ((numeric[scored] < -1) | (numeric[scored] > 1)).any():
        raise ValueError("Valid predicted-positive what outputs require finite scored cosine in [-1,1]")
    result = np.zeros(len(frame), dtype=float)
    result[scored] = numeric[scored]
    return result


def _validate_pair(left: pd.DataFrame, right: pd.DataFrame) -> list[int]:
    columns = ["review_id", "run", "iteration", "gt_label", "gt_has_requirement"]
    reference = None
    for side, frame in [("left", left), ("right", right)]:
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{side} missing columns: {sorted(missing)}")
        if frame[columns].isna().any().any():
            raise ValueError(f"{side} contains missing pairing/stratification fields")
        if frame.duplicated(["review_id", "run"]).any():
            raise ValueError(f"{side} contains duplicate review_id/run pairs")
        runs = sorted(frame["run"].unique().tolist())
        if runs != [1, 2, 3]:
            raise ValueError(f"Exactly the three fixed run IDs [1, 2, 3] are required; {side} has {runs}")
        if not frame["gt_label"].isin(["none", "functional", "non-functional"]).all():
            raise ValueError(f"{side} has unknown ground-truth labels")
        expected_positive = frame["gt_label"].ne("none")
        if not frame["gt_has_requirement"].isin(["yes", "no"]).all() or not frame["gt_has_requirement"].eq("yes").eq(expected_positive).all():
            raise ValueError(f"{side} ground-truth category and requirement flag disagree")
        for run in runs:
            group = frame.loc[frame["run"].eq(run), columns].drop(columns="run").sort_values("review_id").reset_index(drop=True)
            if reference is None:
                reference = group
            elif not reference.equals(group):
                raise ValueError(f"Review IDs, iteration or ground truth differ in {side} run {run}")
    return [1, 2, 3]


def _weighted_metric(frame: pd.DataFrame, weights: np.ndarray, metric: str) -> float:
    if metric == "what_similarity":
        positive = frame["gt_has_requirement"].eq("yes").to_numpy()
        values = _what_values(frame)
        denominator = weights[positive].sum()
        return float(weights[positive] @ values[positive] / denominator) if denominator else float("nan")
    if metric == "identification_f1":
        truth = frame["gt_has_requirement"].eq("yes").to_numpy()
        prediction = frame["pred_has_requirement"].eq("yes").to_numpy()
        tp = weights[truth & prediction].sum()
        denominator = 2 * tp + weights[~truth & prediction].sum() + weights[truth & ~prediction].sum()
        return float(2 * tp / denominator) if denominator else 0.0
    if metric == "classification_macro_f1":
        scores = []
        for label in ["none", "functional", "non-functional"]:
            truth = frame["gt_label"].eq(label).to_numpy()
            prediction = frame["pred_label"].eq(label).to_numpy()
            tp = weights[truth & prediction].sum()
            denominator = 2 * tp + weights[~truth & prediction].sum() + weights[truth & ~prediction].sum()
            scores.append(2 * tp / denominator if denominator else 0.0)
        return float(np.mean(scores))
    raise ValueError(metric)


def paired_stratified_bootstrap(
    left: pd.DataFrame, right: pd.DataFrame, metric: str,
    repetitions: int, seed: int, resample_runs: bool = False,
) -> dict[str, Any]:
    """Review-cluster bootstrap conditional on the three recorded prediction runs.

    Each replicate draws one review sample, stratified by iteration and true
    final label, and reuses it for both methods and all fixed runs. A doubled
    add-one sign-tail measure is exploratory bootstrap inference, not an exact
    randomization/permutation p-value. The sequential update process is not rerun.
    """
    if resample_runs:
        raise ValueError("configured study fixes all three recorded runs; run resampling is not permitted")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    runs = _validate_pair(left, right)
    left_runs = [left.loc[left["run"].eq(run)].sort_values("review_id").reset_index(drop=True) for run in runs]
    right_runs = [right.loc[right["run"].eq(run)].sort_values("review_id").reset_index(drop=True) for run in runs]
    reference = left_runs[0]
    if metric == "what_similarity" and not reference["gt_has_requirement"].eq("yes").any():
        raise ValueError("What similarity requires at least one true requirement-positive review")
    strata = [np.flatnonzero(reference["iteration"].eq(iteration).to_numpy() & reference["gt_label"].eq(label).to_numpy())
              for iteration in sorted(reference["iteration"].unique())
              for label in ["none", "functional", "non-functional"]]
    strata = [indices for indices in strata if len(indices)]
    observed = np.mean([_metric(a, metric) - _metric(b, metric) for a, b in zip(left_runs, right_runs)])
    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        weights = np.zeros(len(reference), dtype=np.int64)
        for indices in strata:
            drawn = indices[rng.integers(0, len(indices), size=len(indices))]
            weights += np.bincount(drawn, minlength=len(reference))
        differences[repetition] = np.mean([_weighted_metric(a, weights, metric) - _weighted_metric(b, weights, metric)
                                           for a, b in zip(left_runs, right_runs)])
    # The metrics are bounded by [-1,1]; cancellation across fixed runs can
    # leave machine-epsilon residuals for a mathematically zero contrast.
    zero_tolerance = 100 * np.finfo(np.float64).eps
    differences[np.abs(differences) <= zero_tolerance] = 0.0
    if abs(observed) <= zero_tolerance:
        observed = 0.0
    lower, upper = np.percentile(differences, [2.5, 97.5])
    p_lower = (np.count_nonzero(differences <= 0.0) + 1) / (repetitions + 1)
    p_upper = (np.count_nonzero(differences >= 0.0) + 1) / (repetitions + 1)
    return {
        "metric": metric, "observed_difference": float(observed),
        "bootstrap_mean_difference": float(differences.mean()),
        "ci95_lower": float(lower), "ci95_upper": float(upper),
        "p_value_two_sided": float(min(1.0, 2.0 * min(p_lower, p_upper))),
        "p_value_method": "doubled_sign_add_one",
        "repetitions": repetitions, "runs": 3, "seed": seed,
        "numerical_zero_tolerance": float(zero_tolerance),
        "resample_runs": False, "sampling_unit": "review_id cluster across both methods and all three runs",
        "tail_measure": "doubled add-one sign-tail; exploratory, unadjusted",
    }


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order])
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def run_confirmatory_bootstrap(config: Config, prediction_paths: Iterable[str | Path]) -> Path:
    if config["analysis"].get("bootstrap_p_value_method", "doubled_sign_add_one") != "doubled_sign_add_one":
        raise ValueError("Unsupported bootstrap p-value method")
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rows: list[dict[str, Any]] = []
    comparisons = [("hdrag", "hierarchical_rag"), ("hdrag", "dynamic_rag"), ("hierarchical_rag", "static_rag")]
    metrics = ["identification_f1", "classification_macro_f1", "what_similarity"]
    base_seed = int(config["analysis"]["bootstrap_seed"])
    for model in sorted(predictions["model"].unique()):
        model_data = predictions[predictions["model"].eq(model)]
        for left_name, right_name in comparisons:
            left = model_data[model_data["method"].eq(left_name)]
            right = model_data[model_data["method"].eq(right_name)]
            if left.empty or right.empty:
                continue
            for metric_index, metric in enumerate(metrics):
                result = paired_stratified_bootstrap(
                    left,
                    right,
                    metric,
                    repetitions=int(config["analysis"]["bootstrap_repetitions"]),
                    seed=base_seed,
                    resample_runs=bool(config["analysis"].get("bootstrap_resample_runs", False)),
                )
                rows.append({"model": model, "left_method": left_name, "right_method": right_name, **result})
    result_frame = pd.DataFrame(rows)
    if not result_frame.empty:
        method = str(config["analysis"].get("multiple_testing", "none")).casefold()
        family = str(config["analysis"].get("multiple_testing_family", "all")).casefold()
        if method not in {"none", "holm"}:
            raise ValueError("analysis.multiple_testing must be 'none' or 'holm'")
        if family not in {"all", "comparison", "model", "comparison_model"}:
            raise ValueError(
                "analysis.multiple_testing_family must be all, comparison, model, or comparison_model"
            )
        result_frame["multiple_testing_method"] = method
        result_frame["multiple_testing_family"] = family
        result_frame["p_value_adjusted"] = result_frame["p_value_two_sided"]
        if method == "holm":
            family_columns = {
                "all": [],
                "comparison": ["left_method", "right_method"],
                "model": ["model"],
                "comparison_model": ["model", "left_method", "right_method"],
            }[family]
            if family_columns:
                for _, index in result_frame.groupby(family_columns, sort=True).groups.items():
                    result_frame.loc[index, "p_value_adjusted"] = holm_adjust(
                        result_frame.loc[index, "p_value_two_sided"]
                    )
            else:
                result_frame["p_value_adjusted"] = holm_adjust(result_frame["p_value_two_sided"])
        result_frame["p_value_reported"] = (
            result_frame["p_value_adjusted"] if method == "holm" else result_frame["p_value_two_sided"]
        )
        result_frame["significant_reported_0_05"] = result_frame["p_value_reported"].lt(0.05)
    output = ensure_dir(config.path("project", "output_root") / "analysis") / "bootstrap_summary.csv"
    result_frame.to_csv(output, index=False)
    write_json(
        output.with_suffix(".metadata.json"),
        {
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            "artifact_sha256": {output.name: file_sha256(output)},
            "source_artifacts": [
                {"file_name": path.name, "sha256": file_sha256(path)} for path in paths
            ],
            "strata": "iteration x ground-truth final label",
            "paired_by": "same review_id sample across both methods and all three fixed runs",
            "sequential_knowledge_updates_rerun": False,
            "stratum_order": "iteration ascending; labels none,functional,non-functional; review_id lexical",
            "not_prior_manuscript_p_value_provenance": True,
            "uncertainty_scope": "review sampling conditional on recorded predictions",
            "multiple_testing": config["analysis"].get("multiple_testing", "none"),
            "multiple_testing_family": config["analysis"].get("multiple_testing_family", "all"),
        },
    )
    return output

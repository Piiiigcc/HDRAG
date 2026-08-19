from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import Config
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json


def _metric(frame: pd.DataFrame, name: str) -> float:
    if name == "identification_f1":
        return float(f1_score(frame["gt_has_requirement"], frame["pred_has_requirement"], pos_label="yes", zero_division=0))
    if name == "classification_macro_f1":
        return float(f1_score(frame["gt_label"], frame["pred_label"], labels=["none", "functional", "non-functional"], average="macro", zero_division=0))
    if name == "what_similarity":
        positive = frame["gt_has_requirement"].eq("yes")
        return float(frame.loc[positive, "what_similarity_e2e"].fillna(0.0).mean())
    raise ValueError(f"Unknown bootstrap metric: {name}")


def _validate_pair(left: pd.DataFrame, right: pd.DataFrame) -> list[int]:
    left_runs = sorted(left["run"].unique().tolist())
    right_runs = sorted(right["run"].unique().tolist())
    common = sorted(set(left_runs) & set(right_runs))
    if not common:
        raise ValueError("Methods have no common run identifiers")
    for run in common:
        left_ids = set(left.loc[left["run"].eq(run), "review_id"])
        right_ids = set(right.loc[right["run"].eq(run), "review_id"])
        if left_ids != right_ids:
            raise ValueError(f"Paired methods do not have identical review IDs in run {run}")
    return common


def paired_stratified_bootstrap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    metric: str,
    repetitions: int,
    seed: int,
    resample_runs: bool = True,
) -> dict[str, Any]:
    runs = _validate_pair(left, right)
    rng = np.random.default_rng(seed)
    observed = np.mean(
        [
            _metric(left[left["run"].eq(run)], metric) - _metric(right[right["run"].eq(run)], metric)
            for run in runs
        ]
    )
    differences = np.empty(repetitions, dtype=np.float64)
    for repetition in range(repetitions):
        sampled_runs = rng.choice(runs, size=len(runs), replace=True) if resample_runs else np.asarray(runs)
        run_differences: list[float] = []
        for run in sampled_runs:
            left_run = left[left["run"].eq(run)].copy()
            right_run = right[right["run"].eq(run)].copy()
            merged = left_run.merge(
                right_run,
                on="review_id",
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            sampled_parts: list[pd.DataFrame] = []
            for _, stratum in merged.groupby(["iteration_left", "gt_label_left"], sort=False):
                positions = rng.integers(0, len(stratum), size=len(stratum))
                sampled_parts.append(stratum.iloc[positions])
            resampled_frame = pd.concat(sampled_parts, ignore_index=True)
            columns = ["gt_has_requirement", "pred_has_requirement", "gt_label", "pred_label"]
            if metric == "what_similarity":
                columns.append("what_similarity_e2e")
            left_resample = pd.DataFrame(
                {column: resampled_frame[f"{column}_left"] for column in columns}
            )
            right_resample = pd.DataFrame(
                {column: resampled_frame[f"{column}_right"] for column in columns}
            )
            run_differences.append(_metric(left_resample, metric) - _metric(right_resample, metric))
        differences[repetition] = float(np.mean(run_differences))
    lower, upper = np.percentile(differences, [2.5, 97.5])
    p_lower = (np.count_nonzero(differences <= 0.0) + 1) / (repetitions + 1)
    p_upper = (np.count_nonzero(differences >= 0.0) + 1) / (repetitions + 1)
    return {
        "metric": metric,
        "observed_difference": float(observed),
        "bootstrap_mean_difference": float(differences.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "p_value_two_sided": float(min(1.0, 2.0 * min(p_lower, p_upper))),
        "repetitions": repetitions,
        "runs": len(runs),
        "seed": seed,
        "resample_runs": resample_runs,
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
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rows: list[dict[str, Any]] = []
    comparisons = [("hdrag", "hierarchical_rag"), ("hdrag", "dynamic_rag")]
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
                    seed=base_seed + len(rows) * 1009 + metric_index,
                    resample_runs=bool(config["analysis"].get("bootstrap_resample_runs", True)),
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
            "paired_by": "review_id and run",
            "multiple_testing": config["analysis"].get("multiple_testing", "none"),
            "multiple_testing_family": config["analysis"].get("multiple_testing_family", "all"),
        },
    )
    return output

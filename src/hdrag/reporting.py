from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import Config
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json


REPORT_METRICS = [
    "binary_precision_positive",
    "binary_recall_positive",
    "binary_f1_positive",
    "three_class_precision_macro",
    "three_class_recall_macro",
    "three_class_f1_macro",
    "what_similarity_e2e_mean",
    "schema_valid_rate",
]


def summarize_result_tables(config: Config, metric_paths: Iterable[str | Path]) -> tuple[Path, Path]:
    paths = [Path(path) for path in metric_paths]
    assert_observed_artifacts(paths)
    metrics = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    required = {"model", "method", "run", *REPORT_METRICS}
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"Metric files are missing reporting columns: {missing}")
    overall = metrics[metrics["scope"].eq("overall")].copy()
    aggregate_spec = {}
    for metric in REPORT_METRICS:
        aggregate_spec[f"{metric}_mean"] = (metric, "mean")
        aggregate_spec[f"{metric}_sd"] = (metric, "std")
    aggregate_spec["runs"] = ("run", "nunique")
    main = overall.groupby(["model", "method"], sort=True).agg(**aggregate_spec).reset_index()
    iteration = metrics[metrics["scope"].eq("iteration")].copy()
    iteration_summary = (
        iteration.groupby(["model", "method", "iteration"], sort=True)
        .agg(
            identification_f1_mean=("binary_f1_positive", "mean"),
            identification_f1_sd=("binary_f1_positive", "std"),
            classification_macro_f1_mean=("three_class_f1_macro", "mean"),
            classification_macro_f1_sd=("three_class_f1_macro", "std"),
            what_similarity_mean=("what_similarity_e2e_mean", "mean"),
            what_similarity_sd=("what_similarity_e2e_mean", "std"),
            runs=("run", "nunique"),
        )
        .reset_index()
    )
    output = ensure_dir(config.path("project", "output_root") / "tables")
    main_path = output / "main_results_mean_sd.csv"
    iteration_path = output / "iteration_results_mean_sd.csv"
    compatibility_path = output / "overall_metrics_across_runs.csv"
    main.to_csv(main_path, index=False)
    main.to_csv(compatibility_path, index=False)
    iteration_summary.to_csv(iteration_path, index=False)
    write_json(
        output / "result_tables.metadata.json",
        {
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            "artifact_sha256": {
                path.name: file_sha256(path) for path in (main_path, iteration_path, compatibility_path)
            },
            "source_artifacts": [
                {"file_name": path.name, "sha256": file_sha256(path)} for path in paths
            ],
            "aggregation": "mean and sample standard deviation across independent runs",
        },
    )
    return main_path, iteration_path


def assert_paired_review_ids(prediction_paths: Iterable[str | Path]) -> None:
    frames = [pd.read_csv(path, usecols=["review_id", "model", "method", "run"]) for path in prediction_paths]
    predictions = pd.concat(frames, ignore_index=True)
    for (model, run), group in predictions.groupby(["model", "run"], sort=True):
        sets = [set(method_group["review_id"]) for _, method_group in group.groupby("method")]
        if sets and any(values != sets[0] for values in sets[1:]):
            raise AssertionError(f"Review IDs differ across methods for model={model}, run={run}")

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score

from .analysis import compute_similarity_audit
from .config import Config
from .provenance import assert_observed_artifacts, normalize_evidence_status
from .utils import ensure_dir, file_sha256, write_json


SCOPE_COLUMNS = {
    "fixed_historical": "fixed_historical_max_similarity",
    "adaptive_available": "adaptive_available_max_similarity",
}
METHOD_ORDER = ["original_rag", "hierarchical_rag", "dynamic_rag", "hdrag"]
METHOD_LABELS = {
    "original_rag": "Original RAG",
    "hierarchical_rag": "Hierarchical RAG",
    "dynamic_rag": "Dynamic RAG",
    "hdrag": "HDRAG",
}
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def _analysis_directory(config: Config) -> Path:
    return ensure_dir(config.path("project", "output_root") / "analysis" / "similarity")


def _save_figure(fig: plt.Figure, base: Path) -> tuple[Path, Path]:
    pdf = base.with_suffix(".pdf")
    png = base.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=400, bbox_inches="tight")
    plt.close(fig)
    return pdf, png


def _primary_scope(config: Config) -> tuple[str, str]:
    scope = str(config["analysis"].get("low_similarity_primary_scope", "adaptive_available"))
    if scope not in SCOPE_COLUMNS:
        raise ValueError(f"Unsupported historical-similarity scope: {scope}")
    return scope, SCOPE_COLUMNS[scope]


def historical_similarity_distribution_report(
    config: Config,
    audit_path: str | Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    audit_path = Path(audit_path) if audit_path else compute_similarity_audit(config)
    audit = pd.read_csv(audit_path)
    output = _analysis_directory(config)
    scope_name, primary_column = _primary_scope(config)
    rows: list[dict[str, Any]] = []
    for scope, column in SCOPE_COLUMNS.items():
        if column not in audit:
            continue
        groups: list[tuple[str | int, pd.DataFrame]] = [("all", audit)]
        groups.extend((int(iteration), group) for iteration, group in audit.groupby("iteration", sort=True))
        for iteration, group in groups:
            values = group[column].dropna().astype(float)
            rows.append(
                {
                    "similarity_scope": scope,
                    "is_primary_scope": scope == scope_name,
                    "iteration": iteration,
                    "n": int(len(values)),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    summary_path = output / "historical_max_similarity_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    values = audit[primary_column].dropna().astype(float).to_numpy()
    sns.set_theme(style="ticks", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    bins = np.linspace(0.0, 1.0, 41)
    axes[0].hist(
        values,
        bins=bins,
        weights=np.ones(len(values)) / max(len(values), 1),
        color=OKABE_ITO[0],
        edgecolor="white",
        linewidth=0.35,
    )
    quartiles = {
        "Q1": float(np.quantile(values, 0.25)),
        "Median": float(np.median(values)),
        "Q3": float(np.quantile(values, 0.75)),
        "Mean": float(np.mean(values)),
    }
    line_styles = {"Q1": ":", "Median": "--", "Q3": ":", "Mean": "-"}
    line_colors = {"Q1": "#666666", "Median": "#D55E00", "Q3": "#666666", "Mean": "#009E73"}
    for label, value in quartiles.items():
        axes[0].axvline(value, color=line_colors[label], linestyle=line_styles[label], linewidth=1.2, label=f"{label}: {value:.3f}")
    axes[0].set(xlabel="Maximum similarity to available reviews", ylabel="Review proportion", xlim=(0, 1))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].legend(frameon=False, fontsize=7)

    sns.violinplot(
        data=audit,
        x="iteration",
        y=primary_column,
        color=OKABE_ITO[1],
        inner="quart",
        cut=0,
        density_norm="width",
        linewidth=0.8,
        ax=axes[1],
    )
    axes[1].set(xlabel="Test iteration", ylabel="Maximum similarity", ylim=(0, 1))
    for label, axis in zip(["a", "b"], axes, strict=True):
        axis.text(-0.14, 1.04, label, transform=axis.transAxes, fontweight="bold", fontsize=10)
    sns.despine(fig=fig)
    fig.tight_layout()
    pdf_path, png_path = _save_figure(fig, output / "historical_max_similarity_distribution")
    metadata_path = output / "historical_max_similarity_metadata.json"
    write_json(
        metadata_path,
        {
            "primary_scope": scope_name,
            "primary_column": primary_column,
            "scope_definition": {
                "fixed_historical": "Frozen historical reviews H0 only.",
                "adaptive_available": "H0 plus raw reviews from completed prior test iterations; current-iteration reviews are excluded.",
            },
            "audit_file": Path(audit_path).name,
            "rows": len(audit),
            "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
            "figure": "Panel a reports the overall review-proportion histogram; panel b reports the same maximum similarity by test iteration.",
        },
    )
    return summary_path, pdf_path, png_path, metadata_path


def _mean_ci(values: list[float], seed: int, repetitions: int = 1000) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(array.mean())
    if array.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        bootstrap[repetition] = float(rng.choice(array, size=array.size, replace=True).mean())
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return mean, float(lower), float(upper)


def retrieval_similarity_report(
    config: Config,
    prediction_paths: Iterable[str | Path],
) -> tuple[Path, Path, Path, Path]:
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    predictions = predictions[predictions["method"].isin(METHOD_ORDER)].copy()
    if predictions.empty:
        raise ValueError("No predictions for the four requested RAG methods")
    if "retrieval_trace" not in predictions:
        raise ValueError("Prediction files do not contain retrieval_trace")
    rows: list[dict[str, Any]] = []
    seed = int(config["project"].get("seed", 42))
    for keys, group in predictions.groupby(["model", "method", "run"], sort=True):
        model, method, run = keys
        per_source: dict[str, dict[str, list[float] | int]] = {
            "all": {"top1": [], "topk": [], "queries": len(group), "nonempty": 0}
        }
        if method in {"dynamic_rag", "hdrag"}:
            per_source.update(
                {
                    "static": {"top1": [], "topk": [], "queries": len(group), "nonempty": 0},
                    "dynamic": {"top1": [], "topk": [], "queries": len(group), "nonempty": 0},
                }
            )
        for trace_text in group["retrieval_trace"]:
            selected = json.loads(trace_text).get("selected", [])
            buckets: dict[str, list[float]] = {
                "all": [float(item["similarity"]) for item in selected],
            }
            if method in {"dynamic_rag", "hdrag"}:
                buckets["dynamic"] = [float(item["similarity"]) for item in selected if item.get("source") == "dynamic"]
                buckets["static"] = [float(item["similarity"]) for item in selected if item.get("source") != "dynamic"]
            for source, values in buckets.items():
                if values:
                    per_source[source]["top1"].append(max(values))
                    per_source[source]["topk"].append(float(np.mean(values)))
                    per_source[source]["nonempty"] = int(per_source[source]["nonempty"]) + 1
        for source, values in per_source.items():
            top1_mean, top1_lower, top1_upper = _mean_ci(
                list(values["top1"]), seed + len(rows) * 101
            )
            topk_mean, topk_lower, topk_upper = _mean_ci(
                list(values["topk"]), seed + len(rows) * 101 + 1
            )
            queries = int(values["queries"])
            nonempty = int(values["nonempty"])
            rows.append(
                {
                    "model": model,
                    "method": method,
                    "run": int(run),
                    "knowledge_source": source,
                    "queries": queries,
                    "nonempty_queries": nonempty,
                    "retrieval_coverage": nonempty / queries if queries else float("nan"),
                    "top1_similarity_mean": top1_mean,
                    "top1_ci95_lower": top1_lower,
                    "top1_ci95_upper": top1_upper,
                    "mean_top_k_similarity": topk_mean,
                    "mean_top_k_ci95_lower": topk_lower,
                    "mean_top_k_ci95_upper": topk_upper,
                    "ci_method": "1000-repeat query-level percentile bootstrap",
                }
            )
    result = pd.DataFrame(rows)
    output = _analysis_directory(config)
    table_path = output / "rag_retrieval_similarity.csv"
    result.to_csv(table_path, index=False)

    sns.set_theme(style="ticks", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    overall = result[result["knowledge_source"].eq("all")].copy()
    overall["method_order"] = overall["method"].map({name: index for index, name in enumerate(METHOD_ORDER)})
    overall = overall.sort_values("method_order")
    x = np.arange(len(overall))
    width = 0.34
    for position, (metric, label, color) in enumerate(
        [
            ("top1_similarity_mean", "Top-1", OKABE_ITO[0]),
            ("mean_top_k_similarity", "Mean top-k", OKABE_ITO[1]),
        ]
    ):
        lower = overall[f"{'top1' if metric.startswith('top1') else 'mean_top_k'}_ci95_lower"].to_numpy()
        upper = overall[f"{'top1' if metric.startswith('top1') else 'mean_top_k'}_ci95_upper"].to_numpy()
        values = overall[metric].to_numpy()
        error_kwargs = {}
        if len(values) > 1:
            error_kwargs = {
                "yerr": np.vstack([values - lower, upper - values]),
                "capsize": 2,
            }
        axes[0].bar(
            x + (position - 0.5) * width,
            values,
            width,
            label=label,
            color=color,
            linewidth=0.5,
            edgecolor="black",
            **error_kwargs,
        )
    axes[0].set_xticks(x, [METHOD_LABELS[name] for name in overall["method"]], rotation=20, ha="right")
    axes[0].set(xlabel="RAG method", ylabel="Cosine similarity", ylim=(0, 1))
    axes[0].legend(frameon=False, loc="upper center", ncol=2, fontsize=8)

    split = result[
        result["method"].isin(["dynamic_rag", "hdrag"])
        & result["knowledge_source"].isin(["static", "dynamic"])
    ].copy()
    split["group"] = split["method"].map(METHOD_LABELS) + "\n" + split["knowledge_source"].str.title()
    x2 = np.arange(len(split))
    for position, (metric, label, color) in enumerate(
        [
            ("top1_similarity_mean", "Top-1", OKABE_ITO[2]),
            ("mean_top_k_similarity", "Mean top-k", OKABE_ITO[3]),
        ]
    ):
        prefix = "top1" if metric.startswith("top1") else "mean_top_k"
        lower = split[f"{prefix}_ci95_lower"].to_numpy()
        upper = split[f"{prefix}_ci95_upper"].to_numpy()
        values = split[metric].to_numpy()
        error_kwargs = {}
        if len(values) > 1:
            error_kwargs = {
                "yerr": np.vstack([values - lower, upper - values]),
                "capsize": 2,
            }
        axes[1].bar(
            x2 + (position - 0.5) * width,
            values,
            width,
            label=label,
            color=color,
            linewidth=0.5,
            edgecolor="black",
            **error_kwargs,
        )
    axes[1].set_xticks(x2, split["group"], rotation=20, ha="right")
    axes[1].set(xlabel="Method and knowledge source", ylabel="Cosine similarity", ylim=(0, 1))
    axes[1].legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    for label, axis in zip(["a", "b"], axes, strict=True):
        axis.text(-0.14, 1.04, label, transform=axis.transAxes, fontweight="bold", fontsize=10)
    sns.despine(fig=fig)
    fig.tight_layout()
    pdf_path, png_path = _save_figure(fig, output / "rag_retrieval_similarity")
    metadata_path = output / "rag_retrieval_similarity_metadata.json"
    write_json(
        metadata_path,
        {
            "top1_definition": "For each query, maximum cosine similarity among selected contexts; table reports the mean over non-empty queries.",
            "mean_top_k_definition": "For each query, arithmetic mean similarity across selected contexts; table reports the mean over non-empty queries.",
            "static_definition": "Every selected HDRAG/Dynamic-RAG item whose source is not dynamic.",
            "dynamic_definition": "Selected items whose retrieval source is dynamic.",
            "empty_query_handling": "Excluded from similarity means and exposed through retrieval_coverage.",
            "prediction_artifacts": [
                {"file_name": path.name, "sha256": file_sha256(path)} for path in paths
            ],
        },
    )
    return table_path, pdf_path, png_path, metadata_path


def low_similarity_subset_report(
    config: Config,
    prediction_paths: Iterable[str | Path],
    audit_path: str | Path,
) -> tuple[Path, Path, Path]:
    paths = [Path(path) for path in prediction_paths]
    assert_observed_artifacts(paths)
    predictions = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    predictions = predictions[predictions["method"].isin(METHOD_ORDER)].copy()
    scope_name, score_column = _primary_scope(config)
    audit = pd.read_csv(audit_path, usecols=["review_id", score_column])
    merged = predictions.merge(audit, on="review_id", how="left", validate="many_to_one")
    if "user_story_similarity_e2e" not in merged:
        raise ValueError(
            "Predictions do not contain user_story_similarity_e2e; rerun the single-seed experiment with the current code."
        )
    thresholds = [float(value) for value in config["analysis"]["similarity_thresholds"]]
    rows: list[dict[str, Any]] = []
    subset_ids: dict[str, list[str]] = {}
    for threshold in thresholds:
        ids = sorted(audit.loc[audit[score_column].lt(threshold), "review_id"].astype(str).tolist())
        subset_ids[f"top_similarity_lt_{threshold:.2f}"] = ids
        subset = merged[merged["review_id"].isin(ids)]
        for keys, group in subset.groupby(["model", "method", "run"], sort=True):
            positive = group["gt_has_requirement"].eq("yes")
            rows.append(
                {
                    "model": keys[0],
                    "method": keys[1],
                    "run": int(keys[2]),
                    "similarity_scope": scope_name,
                    "threshold": threshold,
                    "subset_size": int(group["review_id"].nunique()),
                    "positive_subset_size": int(positive.sum()),
                    "identification_f1": float(
                        f1_score(group["gt_has_requirement"], group["pred_has_requirement"], pos_label="yes", zero_division=0)
                    ),
                    "classification_macro_f1": float(
                        f1_score(
                            group["gt_label"],
                            group["pred_label"],
                            labels=["none", "functional", "non-functional"],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "user_story_similarity": (
                        float(group.loc[positive, "user_story_similarity_e2e"].fillna(0.0).mean())
                        if positive.any()
                        else float("nan")
                    ),
                    "what_similarity": (
                        float(group.loc[positive, "what_similarity_e2e"].fillna(0.0).mean())
                        if positive.any() and "what_similarity_e2e" in group
                        else float("nan")
                    ),
                }
            )
    output = _analysis_directory(config)
    table_path = output / "low_similarity_subset_results.csv"
    ids_path = output / "low_similarity_subset_ids.json"
    metadata_path = output / "low_similarity_subset_metadata.json"
    pd.DataFrame(rows).to_csv(table_path, index=False)
    write_json(ids_path, subset_ids)
    write_json(
        metadata_path,
        {
            "similarity_scope": scope_name,
            "score_column": score_column,
            "subset_rule": "A review belongs to a subset when its maximum similarity is strictly lower than the threshold.",
            "identification_f1": "Positive-class F1 for requirement identification.",
            "classification_macro_f1": "Macro-F1 over none, functional, and non-functional labels.",
            "user_story_similarity": "Cosine similarity between the end-to-end generated full user story and the annotated full user story, evaluated only on ground-truth-positive reviews.",
            "what_similarity": "Cosine similarity between the forced generated and annotated What components, retained for manuscript compatibility.",
        },
    )
    return table_path, ids_path, metadata_path

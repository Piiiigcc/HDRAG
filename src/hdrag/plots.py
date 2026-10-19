from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import Config
from .utils import ensure_dir
from .provenance import assert_observed_artifacts


PALETTE = {
    "supervised_svm": "#0072B2",
    "supervised_bert": "#56B4E9",
    "structured_prompt": "#999999",
    "original_rag": "#E69F00",
    "static_rag": "#332288",
    "raptor": "#44AA99",
    "hierarchical_rag": "#009E73",
    "dynamic_rag": "#CC79A7",
    "hdrag": "#D55E00",
    "hdrag_no_human_feedback": "#F0E442",
}

METHOD_LABELS = {
    "supervised_svm": "TF-IDF + SVM",
    "supervised_bert": "Fine-tuned BERT",
    "structured_prompt": "Structured Prompt",
    "original_rag": "Original RAG",
    "static_rag": "Static RAG",
    "raptor": "RAPTOR",
    "hierarchical_rag": "Hierarchical RAG",
    "dynamic_rag": "Dynamic RAG",
    "hdrag": "HDRAG",
    "hdrag_no_human_feedback": "HDRAG (no feedback)",
}

METRIC_LABELS = {
    "binary_f1_positive": "Identification F1",
    "three_class_f1_macro": "Classification macro-F1",
    "what_similarity_e2e_mean": "What similarity",
}


def _save(fig: plt.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def create_publication_figures(config: Config, metric_paths: Iterable[str | Path]) -> list[Path]:
    paths = [Path(path) for path in metric_paths]
    assert_observed_artifacts(paths)
    metrics = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    output = ensure_dir(config.path("project", "output_root") / "figures")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1, font="Times New Roman")
    outputs: list[Path] = []
    overall = metrics[metrics["scope"].eq("overall")].copy()
    if not overall.empty and {"model", "method", "run"}.issubset(overall.columns):
        for model, model_data in overall.groupby("model", sort=True):
            long = model_data.melt(
                id_vars=["model", "method", "run"],
                value_vars=["binary_f1_positive", "three_class_f1_macro", "what_similarity_e2e_mean"],
                var_name="metric",
                value_name="score",
            ).dropna(subset=["score"])
            long["method_label"] = long["method"].map(METHOD_LABELS).fillna(long["method"])
            long["metric_label"] = long["metric"].map(METRIC_LABELS)
            fig, ax = plt.subplots(figsize=(max(6.4, 1.2 * model_data["method"].nunique()), 4.0))
            sns.barplot(
                data=long,
                x="method_label",
                y="score",
                hue="metric_label",
                palette={
                    "Identification F1": "#0072B2",
                    "Classification macro-F1": "#D55E00",
                    "What similarity": "#009E73",
                },
                errorbar="sd",
                ax=ax,
            )
            ax.set(xlabel="Method", ylabel="Score", ylim=(0, 1))
            ax.tick_params(axis="x", rotation=22)
            ax.legend(title=None, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
            safe_model = str(model).replace("/", "_").replace(" ", "_")
            base = output / f"main_performance_{safe_model}"
            _save(fig, base)
            outputs.extend([base.with_suffix(".pdf"), base.with_suffix(".png")])
    iteration = metrics[metrics["scope"].eq("iteration")].copy()
    if not iteration.empty and {"model", "method", "run"}.issubset(iteration.columns):
        for model, model_data in iteration.groupby("model", sort=True):
            model_data = model_data.copy()
            model_data["method_label"] = model_data["method"].map(METHOD_LABELS).fillna(model_data["method"])
            palette = {
                METHOD_LABELS.get(key, key): value
                for key, value in PALETTE.items()
                if key in model_data["method"].unique()
            }
            for metric, slug in [("binary_f1_positive", "identification_f1"),
                                 ("three_class_f1_macro", "classification_f1"),
                                 ("what_similarity_e2e_mean", "what_similarity")]:
                plot_data = model_data.dropna(subset=[metric])
                if plot_data.empty:
                    continue
                fig, ax = plt.subplots(figsize=(7.4, 4.0))
                sns.lineplot(data=plot_data, x="iteration", y=metric,
                             hue="method_label", style="method_label", markers=True,
                             dashes=False, palette=palette, errorbar="sd", ax=ax)
                ax.set(xlabel="Iteration", ylabel=METRIC_LABELS[metric], ylim=(0,1), xticks=sorted(plot_data["iteration"].unique()))
                ax.legend(title=None, frameon=False, bbox_to_anchor=(1.02,1), loc="upper left")
                safe_model = str(model).replace("/", "_").replace(" ", "_")
                base = output / f"iteration_{slug}_{safe_model}"
                _save(fig, base)
                outputs.extend([base.with_suffix(".pdf"),base.with_suffix(".png")])
    return outputs

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from .config import Config
from .data import load_frozen_data
from .embeddings import create_embedder
from .knowledge import load_or_build_static_knowledge
from .pipeline import run_experiment
from .utils import ensure_dir


def gate_sensitivity_model(config: Config) -> str:
    model = str(
        config["analysis"].get(
            "gate_sensitivity_model",
            config["experiments"]["models"][0],
        )
    )
    if model not in config["llm"]["models"]:
        raise ValueError(
            f"Gate sensitivity model {model!r} is not present in llm.models"
        )
    if model not in config["experiments"]["models"]:
        raise ValueError(
            f"Gate sensitivity model {model!r} is not present in experiments.models"
        )
    return model


def _normalized_weights(weights: dict[str, object]) -> dict[str, float]:
    required = {"time", "similarity", "type"}
    missing = sorted(required - set(weights))
    if missing:
        raise ValueError(f"Gate-weight definition is missing keys: {missing}")
    return {name: float(weights[name]) for name in sorted(required)}


def gate_sensitivity_reference(config: Config) -> str | None:
    """Return the named main-experiment weight set only when it is identical.

    Reusing an existing HDRAG run is valid only if that run used exactly the
    same gate weights as the declared sensitivity reference condition.
    """
    reference = config["analysis"].get("gate_sensitivity_reference_weight_set")
    if reference in {None, "", "null"}:
        return None
    name = str(reference)
    variants = config["analysis"].get("gate_sensitivity", {})
    if name not in variants:
        raise ValueError(f"Declared gate-sensitivity reference {name!r} is not defined")
    if _normalized_weights(config["retrieval"]["gate_weights"]) != _normalized_weights(variants[name]):
        raise ValueError(
            "The declared gate-sensitivity reference does not match retrieval.gate_weights; "
            "rerun it as a variant or correct the configuration."
        )
    return name


def run_gate_sensitivity(config: Config, force: bool = False) -> list[Path]:
    model = gate_sensitivity_model(config)
    reference = gate_sensitivity_reference(config)
    history, _, logs = load_frozen_data(config)
    retrieval_embedder = create_embedder(config, "retrieval")
    evaluation_embedder = create_embedder(config, "evaluation")
    knowledge = load_or_build_static_knowledge(config, history, logs)
    original_root = config.path("project", "output_root")
    outputs: list[Path] = []
    for weight_name, weights in config["analysis"]["gate_sensitivity"].items():
        if weight_name == reference:
            # Reuse is safe only after gate_sensitivity_reference verified exact equality.
            for run in config["experiments"]["runs"]:
                main = original_root / "experiments" / model / "hdrag" / f"run_{run}"
                if not (main / "predictions.csv").exists():
                    raise FileNotFoundError(f"Reference {reference} result is missing: {main / 'predictions.csv'}")
                outputs.append(main)
            continue
        raw = deepcopy(config.raw)
        raw["retrieval"]["gate_weights"] = deepcopy(weights)
        raw["project"]["output_root"] = str(original_root / "gate_sensitivity" / weight_name)
        variant = Config(raw=raw, root=config.root, source=config.source)
        for run in config["experiments"]["runs"]:
            outputs.append(
                run_experiment(
                    variant,
                    model,
                    "hdrag",
                    int(run),
                    force=force,
                    knowledge=knowledge,
                    retrieval_embedder=retrieval_embedder,
                    evaluation_embedder=evaluation_embedder,
                )
            )
    return outputs


def summarize_gate_sensitivity(config: Config, directories: list[str | Path]) -> Path:
    frames: list[pd.DataFrame] = []
    reference = gate_sensitivity_reference(config)
    default_root = config.path("project", "output_root").resolve()
    for directory in directories:
        path = Path(directory)
        metrics = pd.read_csv(path / "metrics.csv")
        if "gate_sensitivity" in path.parts:
            index = path.parts.index("gate_sensitivity")
            weight = path.parts[index + 1]
        else:
            if reference is None:
                raise ValueError(
                    "A main-experiment directory was supplied, but analysis.gate_sensitivity_reference_weight_set is unset"
                )
            weight = reference
        metrics["gate_weight_set"] = weight
        frames.append(metrics)
    result = pd.concat(frames, ignore_index=True)
    result = result[result["scope"].eq("overall")]
    summary = (
        result.groupby("gate_weight_set", sort=True)
        .agg(
            binary_f1_mean=("binary_f1_positive", "mean"),
            binary_f1_sd=("binary_f1_positive", "std"),
            classification_macro_f1_mean=("three_class_f1_macro", "mean"),
            classification_macro_f1_sd=("three_class_f1_macro", "std"),
            what_similarity_mean=("what_similarity_e2e_mean", "mean"),
            what_similarity_sd=("what_similarity_e2e_mean", "std"),
            runs=("run", "nunique"),
        )
        .reset_index()
    )
    output = ensure_dir(default_root / "analysis") / "gate_sensitivity_summary.csv"
    summary.to_csv(output, index=False)
    return output

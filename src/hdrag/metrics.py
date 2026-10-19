from __future__ import annotations

from .utils import recorded_usage_total

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .embeddings import TextEmbedder


VALID_LABELS = {"functional", "non-functional", "none"}


def normalize_prediction(parsed: dict[str, Any] | None, forced: bool = False) -> dict[str, Any]:
    empty = {
        "has_requirement": "yes" if forced else "invalid",
        "category": "invalid",
        "who": "",
        "what": "",
        "why": "",
        "user_story": "",
        "confidence": np.nan,
        "schema_valid": False,
    }
    if not isinstance(parsed, dict):
        return empty
    category = str(parsed.get("requirement_category", "")).strip().casefold().replace("_", "-")
    category_map = {
        "functional requirement": "functional",
        "non functional requirement": "non-functional",
        "non-functional requirement": "non-functional",
        "none": "none",
    }
    category = category_map.get(category, category)
    raw_has = "yes" if forced else str(parsed.get("has_latent_requirement", "")).strip().casefold()
    has_map = {"yes": "yes", "no": "no"}
    has_requirement = has_map.get(raw_has, raw_has)
    if forced:
        valid = category in {"functional", "non-functional"}
    else:
        valid = has_requirement in {"yes", "no"} and category in VALID_LABELS
        valid = valid and ((has_requirement == "no" and category == "none") or (has_requirement == "yes" and category != "none"))
    story = parsed.get("user_story")
    if not isinstance(story, dict):
        story = {}
        valid = False
    text_fields = {
        "who": str(story.get("who", "")).strip(),
        "what": str(story.get("what", "")).strip(),
        "why": str(story.get("why", "")).strip(),
        "user_story": str(story.get("full_story", "")).strip(),
    }
    if forced or has_requirement == "yes":
        valid = valid and all(text_fields.values())
    elif has_requirement == "no":
        valid = valid and not any(text_fields.values())
    result = {
        "has_requirement": has_requirement if has_requirement in {"yes", "no"} else empty["has_requirement"],
        "category": category if category in VALID_LABELS else empty["category"],
        **text_fields,
        "confidence": np.nan,
        "schema_valid": bool(valid),
    }
    if not valid:
        result.update(empty)
    return result


def semantic_similarity(predicted: list[str], reference: list[str], embedder: TextEmbedder) -> np.ndarray:
    if len(predicted) != len(reference):
        raise ValueError("Prediction and reference lengths differ")
    if not predicted:
        return np.empty(0, dtype=np.float32)
    pred_vectors = embedder.encode(predicted)
    ref_vectors = embedder.encode(reference)
    denominator = np.maximum(np.linalg.norm(pred_vectors, axis=1) * np.linalg.norm(ref_vectors, axis=1), 1e-12)
    return np.clip(np.sum(pred_vectors * ref_vectors, axis=1) / denominator, -1.0, 1.0)


def attach_what_scores(frame: pd.DataFrame, embedder: TextEmbedder) -> pd.DataFrame:
    result = frame.copy()
    positive = result["gt_has_requirement"].eq("yes")
    result["what_similarity_e2e"] = 0.0
    result["what_similarity_forced"] = np.nan
    result["user_story_similarity_e2e"] = 0.0
    result["user_story_similarity_forced"] = np.nan
    if positive.any():
        index = result.index[positive]
        gt = result.loc[index, "gt_what"].fillna("").astype(str).tolist()
        e2e = result.loc[index, "pred_what"].fillna("").astype(str).tolist()
        forced = result.loc[index, "forced_what"].fillna("").astype(str).tolist()
        result.loc[index, "what_similarity_e2e"] = semantic_similarity(e2e, gt, embedder)
        result.loc[index, "what_similarity_forced"] = semantic_similarity(forced, gt, embedder)
        missed_or_invalid = ~result.loc[index, "pred_schema_valid"].astype(bool) | result.loc[index, "pred_has_requirement"].ne("yes")
        result.loc[index[missed_or_invalid], "what_similarity_e2e"] = 0.0
        result.loc[index[~result.loc[index, "forced_schema_valid"].astype(bool)], "what_similarity_forced"] = 0.0
        gt_story = result.loc[index, "gt_user_story"].fillna("").astype(str).tolist()
        e2e_story = result.loc[index, "pred_user_story"].fillna("").astype(str).tolist()
        forced_story = result.loc[index, "forced_user_story"].fillna("").astype(str).tolist()
        result.loc[index, "user_story_similarity_e2e"] = semantic_similarity(e2e_story, gt_story, embedder)
        result.loc[index, "user_story_similarity_forced"] = semantic_similarity(forced_story, gt_story, embedder)
        result.loc[index[missed_or_invalid], "user_story_similarity_e2e"] = 0.0
        result.loc[
            index[~result.loc[index, "forced_schema_valid"].astype(bool)],
            "user_story_similarity_forced",
        ] = 0.0
    return result


def _classification_metrics(y_true: pd.Series, y_pred: pd.Series, labels: list[str], prefix: str) -> dict[str, float]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    result: dict[str, float] = {f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred))}
    for metric_name, values in [("precision", precision), ("recall", recall), ("f1", f1)]:
        result[f"{prefix}_{metric_name}_macro"] = float(np.mean(values))
        for label, value in zip(labels, values, strict=True):
            result[f"{prefix}_{metric_name}_{label.replace('-', '_')}"] = float(value)
    for label, value in zip(labels, support, strict=True):
        result[f"{prefix}_support_{label.replace('-', '_')}"] = int(value)
    return result


def metric_row(frame: pd.DataFrame, scope: str, iteration: int | str = "all") -> dict[str, Any]:
    binary_true = frame["gt_has_requirement"].map({"yes": "positive", "no": "negative"})
    binary_pred = frame["pred_has_requirement"].map({"yes": "positive", "no": "negative"}).fillna("invalid")
    result: dict[str, Any] = {"scope": scope, "iteration": iteration, "n": int(len(frame))}
    result.update(_classification_metrics(binary_true, binary_pred, ["negative", "positive"], "binary"))
    result.update(_classification_metrics(frame["gt_label"], frame["pred_label"], ["none", "functional", "non-functional"], "three_class"))
    positive = frame["gt_has_requirement"].eq("yes")
    result.update(
        {
            "schema_valid_rate": float(frame["pred_schema_valid"].mean()),
            "forced_schema_valid_rate": float(frame.loc[positive, "forced_schema_valid"].mean()) if positive.any() else np.nan,
            "what_similarity_e2e_mean": float(frame.loc[positive, "what_similarity_e2e"].mean()) if positive.any() else np.nan,
            "what_similarity_forced_mean": float(frame.loc[positive, "what_similarity_forced"].mean()) if positive.any() else np.nan,
            "user_story_similarity_e2e_mean": (
                float(frame.loc[positive, "user_story_similarity_e2e"].mean())
                if positive.any() and "user_story_similarity_e2e" in frame
                else np.nan
            ),
            "user_story_similarity_forced_mean": (
                float(frame.loc[positive, "user_story_similarity_forced"].mean())
                if positive.any() and "user_story_similarity_forced" in frame
                else np.nan
            ),
            "mean_retrieval_similarity": float(frame["retrieval_max_similarity"].dropna().mean()) if frame["retrieval_max_similarity"].notna().any() else np.nan,
            "mean_latency_seconds": float(frame["total_elapsed_seconds"].mean()),
            "prompt_tokens": recorded_usage_total(frame["prompt_tokens"], preserve_missing=True),
            "completion_tokens": recorded_usage_total(frame["completion_tokens"], preserve_missing=True),
        }
    )
    return result


def summarize_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    identifiers = {
        column: frame[column].iloc[0]
        for column in ["model", "method", "run"]
        if column in frame.columns and frame[column].nunique(dropna=False) == 1
    }
    overall = metric_row(frame, "overall")
    overall.update(identifiers)
    rows = [overall]
    for iteration, group in frame.groupby("iteration", sort=True):
        row = metric_row(group, "iteration", int(iteration))
        row.update(identifiers)
        rows.append(row)
    return pd.DataFrame(rows)

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import write_json


def krippendorff_alpha_nominal(frame: pd.DataFrame, item_column: str, value_column: str) -> float:
    usable = frame[[item_column, value_column]].dropna()
    units = [group[value_column].astype(str).tolist() for _, group in usable.groupby(item_column) if len(group) >= 2]
    if not units:
        return float("nan")
    categories = sorted({value for unit in units for value in unit})
    index = {category: position for position, category in enumerate(categories)}
    coincidence = np.zeros((len(categories), len(categories)), dtype=float)
    for ratings in units:
        denominator = len(ratings) - 1
        for left_position, left in enumerate(ratings):
            for right_position, right in enumerate(ratings):
                if left_position != right_position:
                    coincidence[index[left], index[right]] += 1.0 / denominator
    total = coincidence.sum()
    if total <= 1:
        return float("nan")
    observed = (coincidence.sum() - np.trace(coincidence)) / total
    marginals = coincidence.sum(axis=0)
    chance_disagreement = (total * total - np.sum(marginals * marginals)) / (total * (total - 1.0))
    return float(1.0 - observed / chance_disagreement) if chance_disagreement > 0 else float("nan")


def agreement_report(
    input_path: str | Path,
    output_path: str | Path,
    item_column: str = "review_id",
    annotator_column: str = "annotator_id",
    value_columns: Iterable[str] = ("has_requirement", "final_label"),
    bootstrap_repetitions: int = 2000,
    seed: int = 42,
) -> Path:
    frame = pd.read_csv(input_path)
    required = {item_column, annotator_column, *value_columns}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Annotator file is missing columns: {missing}")
    if frame.duplicated([item_column, annotator_column]).any():
        raise ValueError("Each annotator may provide at most one rating per item")
    rng = np.random.default_rng(seed)
    unit_ids = frame[item_column].drop_duplicates().to_numpy()
    results: dict[str, object] = {
        "items": int(len(unit_ids)),
        "annotators": int(frame[annotator_column].nunique()),
        "bootstrap_repetitions": bootstrap_repetitions,
        "dimensions": {},
    }
    for column in value_columns:
        observed = krippendorff_alpha_nominal(frame, item_column, column)
        bootstrap_values = []
        for _ in range(bootstrap_repetitions):
            sampled_ids = rng.choice(unit_ids, size=len(unit_ids), replace=True)
            pieces = []
            for position, unit_id in enumerate(sampled_ids):
                piece = frame[frame[item_column].eq(unit_id)].copy()
                piece[item_column] = f"bootstrap_{position}"
                pieces.append(piece)
            bootstrap_values.append(
                krippendorff_alpha_nominal(pd.concat(pieces, ignore_index=True), item_column, column)
            )
        valid = np.asarray([value for value in bootstrap_values if np.isfinite(value)])
        results["dimensions"][column] = {
            "alpha_nominal": observed,
            "ci95_lower": float(np.percentile(valid, 2.5)) if valid.size else None,
            "ci95_upper": float(np.percentile(valid, 97.5)) if valid.size else None,
        }
    target = Path(output_path)
    write_json(target, results)
    return target


def formal_annotation_audit(
    input_path: str | Path,
    output_path: str | Path,
    item_column: str = "review_id",
    annotator_column: str = "annotator_id",
    requirement_column: str = "has_requirement",
    category_column: str = "requirement_category",
    resolution_column: str = "resolution_status",
) -> Path:
    """Audit the two-rater protocol specified for the paper's gold labels.

    Category agreement is calculated only on reviews independently labelled as
    requirements by both raters.  Disagreements must be explicitly marked as
    adjudicated when a resolution column is supplied, preserving the trace
    required by the methodology rather than silently treating it as agreement.
    """
    frame = pd.read_csv(input_path)
    required = {item_column, annotator_column, requirement_column, category_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Annotation-audit file is missing columns: {missing}")
    if frame.duplicated([item_column, annotator_column]).any():
        raise ValueError("Each annotator may provide at most one rating per item")
    ratings_per_item = frame.groupby(item_column)[annotator_column].nunique()
    invalid_items = ratings_per_item[ratings_per_item.ne(2)].index.astype(str).tolist()
    if invalid_items:
        raise ValueError(
            "The paper protocol requires exactly two independent ratings per review; "
            f"violations: {invalid_items[:10]}"
        )

    normalized_requirement = frame[requirement_column].astype(str).str.strip().str.casefold()
    if not normalized_requirement.isin({"yes", "no"}).all():
        raise ValueError(f"{requirement_column} must contain only yes/no ratings")
    normalized_category = frame[category_column].fillna("").astype(str).str.strip().str.casefold()
    group_requirement = normalized_requirement.groupby(frame[item_column])
    requirement_disagreements = group_requirement.nunique().gt(1)
    positive_items = group_requirement.apply(lambda values: values.eq("yes").all())
    positive_ids = positive_items[positive_items].index
    category_frame = frame[frame[item_column].isin(positive_ids)].copy()
    category_frame[category_column] = normalized_category.loc[category_frame.index]
    allowed_categories = {"functional requirement", "non-functional requirement"}
    if not category_frame.empty and not category_frame[category_column].isin(allowed_categories).all():
        raise ValueError(
            "Jointly positive reviews must have a functional requirement or "
            "non-functional requirement category from each rater"
        )
    if category_frame.empty:
        category_disagreements = pd.Series(dtype=bool)
    else:
        category_disagreements = category_frame.groupby(item_column)[category_column].nunique().gt(1)
    disagreement_ids = sorted(
        set(requirement_disagreements[requirement_disagreements].index.astype(str))
        | set(category_disagreements[category_disagreements].index.astype(str))
    )
    unresolved_ids: list[str] = []
    if resolution_column in frame:
        resolution = frame[resolution_column].fillna("").astype(str).str.strip().str.casefold()
        for item_id in disagreement_ids:
            values = resolution[frame[item_column].astype(str).eq(item_id)]
            if not values.eq("adjudicated").all():
                unresolved_ids.append(item_id)
    else:
        # A missing resolution column is absence of evidence, not evidence that
        # all disagreements were adjudicated.
        unresolved_ids = disagreement_ids.copy()

    results: dict[str, object] = {
        "protocol": "two independent raters; requirement-category alpha only on jointly positive reviews; discussion adjudication for disagreements",
        "items": int(ratings_per_item.size),
        "annotators": int(frame[annotator_column].nunique()),
        "ratings_per_item": 2,
        "requirement_informativeness": {
            "alpha_nominal": krippendorff_alpha_nominal(frame, item_column, requirement_column),
            "disagreement_items": sorted(requirement_disagreements[requirement_disagreements].index.astype(str).tolist()),
        },
        "requirement_category": {
            "eligible_jointly_positive_items": int(len(positive_ids)),
            "alpha_nominal": krippendorff_alpha_nominal(category_frame, item_column, category_column),
            "disagreement_items": sorted(category_disagreements[category_disagreements].index.astype(str).tolist()),
        },
        "adjudication": {
            "disagreement_item_count": len(disagreement_ids),
            "resolution_column_present": resolution_column in frame,
            "unresolved_disagreement_items": unresolved_ids,
        },
    }
    target = Path(output_path)
    write_json(target, results)
    return target

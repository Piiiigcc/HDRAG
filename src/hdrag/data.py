from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .provenance import normalize_evidence_status
from .utils import environment_metadata, ensure_dir, file_sha256, normalize_text, read_json, stable_hash, write_json


REVIEW_FIELDS = [
    "date",
    "author",
    "star",
    "title",
    "comment",
    "has_requirement_label",
    "requirement_category_label",
    "who",
    "what",
    "why",
    "user_story",
]

UPDATE_LOG_FIELDS = ["code", "date", "logs", "requirement_category_label"]


def _clean_string(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _mapped_source_frame(
    frame: pd.DataFrame,
    config: Config,
    section: str,
    canonical_fields: list[str],
) -> pd.DataFrame:
    mappings = config.get("data", {}).get("source_columns", {}).get(section)
    if not isinstance(mappings, dict):
        raise ValueError(f"Private configuration must define data.source_columns.{section}")
    missing_mappings = [field for field in canonical_fields if not mappings.get(field)]
    if missing_mappings:
        raise ValueError(f"Missing source-column mappings for {section}: {missing_mappings}")
    source_names = [str(mappings[field]) for field in canonical_fields]
    if len(source_names) != len(set(source_names)):
        raise ValueError(f"Source-column mappings for {section} must be unique")
    missing_columns = [name for name in source_names if name not in frame.columns]
    if missing_columns:
        raise ValueError(f"Configured source columns are absent for {section}: {missing_columns}")
    renamed = frame[source_names].rename(
        columns={str(mappings[field]): field for field in canonical_fields}
    )
    return renamed[canonical_fields].copy()


_EMOJI_PATTERN = (
    r"[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE0E\U0000FE0F"
    r"\U0000200D\U000020E3]"
)


def _preprocess_reviews(frame: pd.DataFrame, split: str, config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the formal preprocessing protocol before deriving labels and identifiers."""
    settings = config.get("preprocessing", {})
    result = frame.copy()
    text = result["comment"].fillna("").astype(str)
    result["source_row"] = np.arange(2, len(result) + 2)
    result["raw_comment_sha256"] = text.map(lambda value: stable_hash(value, length=64))
    emoji_rows = text.str.contains(_EMOJI_PATTERN, regex=True, na=False)
    cleaned_text = text.str.replace(_EMOJI_PATTERN, "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    normalized = cleaned_text.map(normalize_text)
    alphabetic = cleaned_text.str.count(r"[A-Za-z]")
    all_letters = cleaned_text.map(lambda value: sum(character.isalpha() for character in value))
    no_letters = all_letters.eq(0)
    english_ratio = alphabetic / all_letters.replace(0, np.nan)
    non_english = all_letters.gt(0) & english_ratio.lt(float(settings.get("min_ascii_letter_ratio", 0.70)))
    duplicates = normalized.duplicated(keep="first")
    removed = duplicates | no_letters | non_english
    audit = {
        "input_rows": int(len(result)),
        "duplicate_rows": int(duplicates.sum()),
        "empty_or_numeric_or_punctuation_rows": int(no_letters.sum()),
        "non_english_rows": int(non_english.sum()),
        "emoji_rows_cleaned": int(emoji_rows.sum()),
        "duplicates_after_cleaning": int(duplicates.sum()),
        "removed_rows": int(removed.sum()),
    }
    result["comment"] = cleaned_text
    result = result.loc[~removed].copy()
    return result, audit


def _normalize_review_frame(frame: pd.DataFrame, split: str, config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    normalized_source = _mapped_source_frame(frame, config, "review", REVIEW_FIELDS)
    result, preprocessing_audit = _preprocess_reviews(normalized_source, split, config)
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    for column in [
        "author",
        "title",
        "comment",
        "requirement_category_label",
        "who",
        "what",
        "why",
        "user_story",
    ]:
        result[column] = _clean_string(result[column])
    raw_label = _clean_string(result["has_requirement_label"]).str.casefold()
    label_map = {"yes": "yes", "no": "no"}
    if not raw_label.isin(label_map).all():
        invalid = sorted(raw_label[~raw_label.isin(label_map)].unique().tolist())
        raise ValueError(f"Unsupported requirement labels in {split}: {invalid}")
    result["has_requirement"] = raw_label.map(label_map)

    raw_category = result["requirement_category_label"].str.casefold()
    category_map = {
        "functional requirement": "functional",
        "non-functional requirement": "non-functional",
        "": "none",
    }
    if not raw_category.isin(category_map).all():
        invalid = sorted(raw_category[~raw_category.isin(category_map)].unique().tolist())
        raise ValueError(f"Unsupported requirement categories in {split}: {invalid}")
    result["requirement_category"] = raw_category.map(category_map)
    inconsistent = (
        result["has_requirement"].eq("no") & result["requirement_category"].ne("none")
    ) | (
        result["has_requirement"].eq("yes") & result["requirement_category"].eq("none")
    )
    if inconsistent.any():
        raise ValueError(f"Found {int(inconsistent.sum())} inconsistent labels in {split}")

    result["final_label"] = np.where(
        result["has_requirement"].eq("no"), "none", result["requirement_category"]
    )
    result["normalized_comment"] = result["comment"].map(normalize_text)
    result["split"] = split
    prefix = "hist" if split == "historical" else "test"
    result["review_id"] = [
        f"{prefix}_{stable_hash(prefix, value.date.isoformat(), value.author, value.title, value.comment, value.source_row)}"
        for value in result.itertuples(index=False)
    ]
    if not result["review_id"].is_unique:
        raise AssertionError(f"Generated review IDs are not unique in {split}")
    result["exact_duplicate_within_split"] = result["normalized_comment"].duplicated(keep=False)
    result["iteration"] = 0
    if split == "test":
        assigned = pd.Series(False, index=result.index)
        for boundary in config["data"]["iterations"]:
            mask = result["date"].ge(pd.Timestamp(boundary["start"])) & result["date"].lt(
                pd.Timestamp(boundary["end_exclusive"])
            )
            result.loc[mask, "iteration"] = int(boundary["id"])
            assigned |= mask
        if not assigned.all():
            bad = result.loc[~assigned, ["review_id", "date"]].to_dict("records")
            raise ValueError(f"Test reviews outside configured iterations: {bad[:10]}")
        if result["date"].max() > pd.Timestamp(config["data"]["test_end"]):
            raise ValueError("Test review date exceeds configured test_end")
    elif result["date"].max() > pd.Timestamp(config["data"]["historical_cutoff"]):
        raise ValueError("Historical review date exceeds configured historical_cutoff")
    return result, preprocessing_audit


def _clean_logs(
    frame: pd.DataFrame,
    config: Config,
    split: str = "historical",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = _mapped_source_frame(frame, config, "update_log", UPDATE_LOG_FIELDS)
    result["code"] = _clean_string(result["code"])
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["logs"] = _clean_string(result["logs"])
    result["normalized_log"] = result["logs"].map(normalize_text)
    result["requirement_category"] = _clean_string(result["requirement_category_label"]).str.casefold().map(
        {"functional requirement": "functional", "non-functional requirement": "non-functional"}
    )
    result["source_row"] = np.arange(2, len(result) + 2)
    result["split"] = split
    result["duplicate_full_row"] = result.duplicated(
        subset=["code", "date", "normalized_log", "requirement_category"], keep="first"
    )
    result["malformed_log"] = result["normalized_log"].str.replace(r"[^a-z0-9]+", "", regex=True).str.len().lt(3)
    result["usable"] = ~(result["duplicate_full_row"] | result["malformed_log"])
    result["log_id"] = [
        f"log_{stable_hash(value.code, value.date.isoformat(), value.normalized_log, value.source_row)}"
        for value in result.itertuples(index=False)
    ]
    audit = result.loc[~result["usable"]].copy()
    return result.loc[result["usable"]].copy(), audit


@dataclass(frozen=True)
class FrozenDataPaths:
    historical_reviews: Path
    test_reviews: Path
    historical_logs: Path
    test_logs: Path
    log_exclusions: Path
    manifest: Path


def freeze_data(config: Config) -> FrozenDataPaths:
    output_dir = ensure_dir(config.path("project", "frozen_data_dir"))
    history_path = config.path("data", "historical_reviews")
    test_path = config.path("data", "test_reviews")
    logs_path = config.path("data", "historical_update_logs")

    history, history_preprocessing = _normalize_review_frame(
        pd.read_excel(history_path, keep_default_na=False), "historical", config
    )
    test, test_preprocessing = _normalize_review_frame(
        pd.read_excel(test_path, keep_default_na=False), "test", config
    )
    history_texts = set(history["normalized_comment"])
    test["exact_overlap_with_history"] = test["normalized_comment"].isin(history_texts)
    history["exact_overlap_with_test"] = history["normalized_comment"].isin(set(test["normalized_comment"]))

    usable_logs, excluded_logs = _clean_logs(
        pd.read_excel(logs_path, keep_default_na=False), config, "historical"
    )
    if usable_logs["date"].max() > pd.Timestamp(config["data"]["historical_cutoff"]):
        raise ValueError("Historical update log exceeds configured historical_cutoff")

    test_logs_path_value = config["data"].get("test_update_logs")
    test_logs_path = config.path("data", "test_update_logs") if test_logs_path_value else None
    if test_logs_path is not None:
        usable_test_logs, excluded_test_logs = _clean_logs(
            pd.read_excel(test_logs_path, keep_default_na=False), config, "test"
        )
        if not usable_test_logs.empty:
            cutoff = pd.Timestamp(config["data"]["historical_cutoff"])
            test_end = pd.Timestamp(config["data"]["test_end"])
            if usable_test_logs["date"].le(cutoff).any() or usable_test_logs["date"].gt(test_end).any():
                raise ValueError("Test update logs fall outside the configured evaluation period")
    else:
        usable_test_logs = pd.DataFrame(columns=[*usable_logs.columns])
        excluded_test_logs = pd.DataFrame(columns=[*excluded_logs.columns])

    verified_counts = config["data"]["verified_counts"]
    observed = {
        "historical_reviews": int(len(history)),
        "test_reviews": int(len(test)),
        "test_positive": int(test["has_requirement"].eq("yes").sum()),
        "test_negative": int(test["has_requirement"].eq("no").sum()),
        "historical_logs_raw": int(len(usable_logs) + len(excluded_logs)),
        "historical_logs_usable": int(len(usable_logs)),
        "test_logs": int(len(usable_test_logs)),
    }
    missing_verified_counts = sorted(set(observed) - set(verified_counts))
    if missing_verified_counts:
        raise ValueError(f"Missing verified data counts: {missing_verified_counts}")
    mismatches = {
        key: {"verified": verified_counts[key], "observed": value}
        for key, value in observed.items()
        if verified_counts[key] != value
    }
    if mismatches:
        raise AssertionError(f"Configured data counts do not match current files: {mismatches}")

    history_out = output_dir / "historical_reviews.csv"
    test_out = output_dir / "test_reviews.csv"
    logs_out = output_dir / "historical_update_logs.csv"
    test_logs_out = output_dir / "test_update_logs.csv"
    exclusions_out = output_dir / "historical_update_log_exclusions.csv"
    test_exclusions_out = output_dir / "test_update_log_exclusions.csv"
    manifest_out = output_dir / "manifest.json"
    history.to_csv(history_out, index=False)
    test.to_csv(test_out, index=False)
    usable_logs.to_csv(logs_out, index=False)
    usable_test_logs.to_csv(test_logs_out, index=False)
    excluded_logs.to_csv(exclusions_out, index=False)
    excluded_test_logs.to_csv(test_exclusions_out, index=False)

    per_iteration = []
    for iteration, group in test.groupby("iteration", sort=True):
        per_iteration.append(
            {
                "iteration": int(iteration),
                "rows": int(len(group)),
                "positive": int(group["has_requirement"].eq("yes").sum()),
                "negative": int(group["has_requirement"].eq("no").sum()),
                "functional": int(group["final_label"].eq("functional").sum()),
                "non_functional": int(group["final_label"].eq("non-functional").sum()),
            }
        )
    manifest: dict[str, Any] = {
        "source_files": {
            "historical_reviews": {"file_name": history_path.name, "sha256": file_sha256(history_path)},
            "test_reviews": {"file_name": test_path.name, "sha256": file_sha256(test_path)},
            "historical_update_logs": {"file_name": logs_path.name, "sha256": file_sha256(logs_path)},
            "test_update_logs": (
                {"file_name": test_logs_path.name, "sha256": file_sha256(test_logs_path)}
                if test_logs_path is not None
                else None
            ),
        },
        "frozen_files": {
            "historical_reviews": {"file_name": history_out.name, "sha256": file_sha256(history_out)},
            "test_reviews": {"file_name": test_out.name, "sha256": file_sha256(test_out)},
            "historical_update_logs": {"file_name": logs_out.name, "sha256": file_sha256(logs_out)},
            "test_update_logs": {"file_name": test_logs_out.name, "sha256": file_sha256(test_logs_out)},
            "historical_update_log_exclusions": {"file_name": exclusions_out.name, "sha256": file_sha256(exclusions_out)},
            "test_update_log_exclusions": {"file_name": test_exclusions_out.name, "sha256": file_sha256(test_exclusions_out)},
        },
        "counts": observed,
        "iteration_counts": per_iteration,
        "quality": {
            "preprocessing": {"historical": history_preprocessing, "test": test_preprocessing},
            "history_exact_duplicate_rows_by_comment": int(history["exact_duplicate_within_split"].sum()),
            "test_exact_duplicate_rows_by_comment": int(test["exact_duplicate_within_split"].sum()),
            "test_rows_exactly_overlapping_history": int(test["exact_overlap_with_history"].sum()),
            "unique_overlap_texts": int(test.loc[test["exact_overlap_with_history"], "normalized_comment"].nunique()),
            "excluded_log_rows": excluded_logs[
                ["source_row", "code", "date", "logs", "duplicate_full_row", "malformed_log"]
            ].to_dict("records"),
            "excluded_test_log_rows": excluded_test_logs[
                ["source_row", "code", "date", "logs", "duplicate_full_row", "malformed_log"]
            ].to_dict("records") if not excluded_test_logs.empty else [],
        },
        "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
        "environment": environment_metadata(config.root),
        "config_file": config.source.name,
    }
    write_json(manifest_out, manifest)
    return FrozenDataPaths(history_out, test_out, logs_out, test_logs_out, exclusions_out, manifest_out)


def load_frozen_data(config: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frozen = config.path("project", "frozen_data_dir")
    manifest_path = frozen / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen-data manifest is missing: run `hdrag freeze-data` for {config.source}")
    manifest = read_json(manifest_path)
    verified_counts = config["data"]["verified_counts"]
    observed = manifest.get("counts", {})
    count_mismatch = {
        key: {"verified": verified_counts[key], "frozen": observed.get(key)}
        for key in verified_counts
        if observed.get(key) != verified_counts[key]
    }
    if count_mismatch:
        raise RuntimeError(
            "Frozen data do not match the configured counts; run `hdrag freeze-data` before any KB build or experiment "
            f"(count mismatch: {count_mismatch})."
        )
    history = pd.read_csv(frozen / "historical_reviews.csv", parse_dates=["date"], keep_default_na=False)
    test = pd.read_csv(frozen / "test_reviews.csv", parse_dates=["date"], keep_default_na=False)
    logs = pd.read_csv(frozen / "historical_update_logs.csv", parse_dates=["date"], keep_default_na=False)
    return history, test, logs

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from hdrag.config import Config, load_config
from hdrag.data import _preprocess_reviews, freeze_data, load_frozen_data


def test_public_config_excludes_restricted_dataset_metadata() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config = load_config(project_root / "configs" / "default.yaml", root=project_root)
    assert "data" not in config.raw
    assert "evidence_status" not in config["project"]


def _config(tmp_path) -> Config:
    return Config(
        raw={
            "project": {"frozen_data_dir": "data/frozen", "evidence_status": "OBSERVED_FORMAL"},
            "preprocessing": {"min_ascii_letter_ratio": 0.70},
            "data": {
                "historical_reviews": "history.xlsx",
                "historical_update_logs": "logs.xlsx",
                "test_reviews": "test.xlsx",
                "historical_cutoff": "2030-01-31 23:59:59",
                "test_end": "2030-02-28 23:59:59",
                "iterations": [{"id": 1, "start": "2030-02-01", "end_exclusive": "2030-03-01"}],
                "verified_counts": {
                    "historical_reviews": 1,
                    "test_reviews": 1,
                    "test_positive": 0,
                    "test_negative": 1,
                    "historical_logs_raw": 1,
                    "historical_logs_usable": 1,
                    "test_logs": 0,
                },
                "source_columns": {
                    "review": {
                        "date": "review_time",
                        "author": "reviewer_id",
                        "star": "rating",
                        "title": "review_title",
                        "comment": "review_text",
                        "has_requirement_label": "requirement_present",
                        "requirement_category_label": "requirement_type",
                        "who": "story_actor",
                        "what": "story_action",
                        "why": "story_rationale",
                        "user_story": "story_text",
                    },
                    "update_log": {
                        "code": "release_id",
                        "date": "release_time",
                        "logs": "release_text",
                        "requirement_category_label": "requirement_type",
                    },
                },
            },
        },
        root=tmp_path,
        source=tmp_path / "experiment.yaml",
    )


def _review_rows(date: str, label: str) -> pd.DataFrame:
    category = "functional requirement" if label == "Yes" else ""
    return pd.DataFrame(
        [{
            "review_time": date,
            "reviewer_id": "reviewer",
            "rating": 4,
            "review_title": "title",
            "review_text": "Please add a search option.",
            "requirement_present": label,
            "requirement_type": category,
            "story_actor": "user" if label == "Yes" else "",
            "story_action": "search records" if label == "Yes" else "",
            "story_rationale": "find information" if label == "Yes" else "",
            "story_text": "As a user, I want search records." if label == "Yes" else "",
        }]
    )


def test_freeze_verifies_configured_counts_and_records_observed_values(tmp_path) -> None:
    _review_rows("2030-01-15", "Yes").to_excel(tmp_path / "history.xlsx", index=False)
    _review_rows("2030-02-15", "No").to_excel(tmp_path / "test.xlsx", index=False)
    pd.DataFrame(
        [{
            "release_id": "v1",
            "release_time": "2030-01-20",
            "release_text": "Added search support.",
            "requirement_type": "functional requirement",
        }]
    ).to_excel(tmp_path / "logs.xlsx", index=False)
    config = _config(tmp_path)

    paths = freeze_data(config)
    history, test, logs = load_frozen_data(config)
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))

    assert (len(history), len(test), len(logs)) == (1, 1, 1)
    assert manifest["counts"]["test_positive"] == 0
    assert manifest["counts"]["test_negative"] == 1


def test_formal_preprocessing_removes_duplicates_content_free_and_non_english_reviews(tmp_path) -> None:
    frame = pd.DataFrame({"comment": ["Useful app!", " useful   app! ", "!!!", "你好", "love☺"]})
    cleaned, audit = _preprocess_reviews(frame, "historical", _config(tmp_path))
    assert cleaned["comment"].tolist() == ["Useful app!", "love"]
    assert audit["duplicate_rows"] == 1
    assert audit["empty_or_numeric_or_punctuation_rows"] == 1
    assert audit["non_english_rows"] == 1
    assert audit["emoji_rows_cleaned"] == 1


def test_preprocessing_deduplicates_after_emoji_removal(tmp_path) -> None:
    frame = pd.DataFrame({"comment": ["love☺", "love"]})
    cleaned, audit = _preprocess_reviews(frame, "historical", _config(tmp_path))
    assert cleaned["comment"].tolist() == ["love"]
    assert cleaned["source_row"].tolist() == [2]
    assert len(cleaned.iloc[0]["raw_comment_sha256"]) == 64
    assert audit["duplicates_after_cleaning"] == 1

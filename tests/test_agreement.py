from __future__ import annotations

import json

import pandas as pd

from hdrag.agreement import formal_annotation_audit, krippendorff_alpha_nominal


def test_nominal_alpha_is_one_for_perfect_agreement() -> None:
    frame = pd.DataFrame(
        {
            "item": [1, 1, 2, 2, 3, 3],
            "label": ["yes", "yes", "no", "no", "yes", "yes"],
        }
    )
    assert krippendorff_alpha_nominal(frame, "item", "label") == 1.0


def test_nominal_alpha_handles_variable_raters() -> None:
    frame = pd.DataFrame(
        {
            "item": [1, 1, 1, 2, 2, 3, 3],
            "label": ["yes", "yes", "no", "no", "no", "yes", "no"],
        }
    )
    value = krippendorff_alpha_nominal(frame, "item", "label")
    assert -1.0 <= value <= 1.0


def test_formal_annotation_audit_uses_only_jointly_positive_category_ratings(tmp_path) -> None:
    source = tmp_path / "ratings.csv"
    output = tmp_path / "audit.json"
    pd.DataFrame(
        {
            "review_id": ["a", "a", "b", "b", "c", "c"],
            "annotator_id": ["r1", "r2", "r1", "r2", "r1", "r2"],
            "has_requirement": ["yes", "yes", "yes", "no", "no", "no"],
            "requirement_category": [
                "functional requirement",
                "functional requirement",
                "functional requirement",
                "",
                "",
                "",
            ],
            "resolution_status": ["", "", "adjudicated", "adjudicated", "", ""],
        }
    ).to_csv(source, index=False)
    formal_annotation_audit(source, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["requirement_category"]["eligible_jointly_positive_items"] == 1
    assert report["adjudication"]["unresolved_disagreement_items"] == []


def test_missing_resolution_column_does_not_hide_disagreements(tmp_path) -> None:
    source = tmp_path / "ratings.csv"
    output = tmp_path / "audit.json"
    pd.DataFrame(
        {
            "review_id": ["a", "a"],
            "annotator_id": ["r1", "r2"],
            "has_requirement": ["yes", "no"],
            "requirement_category": ["functional requirement", ""],
        }
    ).to_csv(source, index=False)
    formal_annotation_audit(source, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["adjudication"]["resolution_column_present"] is False
    assert report["adjudication"]["unresolved_disagreement_items"] == ["a"]

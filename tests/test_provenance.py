from __future__ import annotations

import pytest

import json

from hdrag.provenance import assert_observed_artifacts
from hdrag.utils import file_sha256


def test_simulated_paths_are_rejected_from_empirical_reporting(tmp_path) -> None:
    inferred = tmp_path / "inferred_result" / "predictions.csv"
    inferred.parent.mkdir()
    inferred.write_text("review_id\nexample\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-observed"):
        assert_observed_artifacts([inferred])


def test_missing_evidence_metadata_is_rejected(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("review_id\nexample\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing evidence metadata"):
        assert_observed_artifacts([predictions])


def test_only_formal_evidence_is_accepted_by_default(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("review_id\nexample\n", encoding="utf-8")
    (tmp_path / "run_metadata.json").write_text(
        json.dumps(
            {
                "evidence_status": "OBSERVED_FORMAL",
                "experiment_signature": "signature",
                "model": "model",
                "method": "hdrag",
                "run": 1,
                "resolved_model_id": "model-id",
                "endpoint_fingerprint": "fingerprint",
                "artifact_sha256": {"predictions.csv": file_sha256(predictions)},
            }
        ),
        encoding="utf-8",
    )
    assert_observed_artifacts([predictions])


def test_formal_metadata_without_signature_is_rejected(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("review_id\nexample\n", encoding="utf-8")
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"evidence_status": "OBSERVED_FORMAL"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing experiment/baseline signature"):
        assert_observed_artifacts([predictions])


def test_modified_formal_artifact_is_rejected(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("review_id\nexample\n", encoding="utf-8")
    metadata = {
        "evidence_status": "OBSERVED_FORMAL",
        "experiment_signature": "signature",
        "model": "model",
        "method": "hdrag",
        "run": 1,
        "resolved_model_id": "model-id",
        "endpoint_fingerprint": "fingerprint",
        "artifact_sha256": {"predictions.csv": file_sha256(predictions)},
    }
    (tmp_path / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    predictions.write_text("review_id\nchanged\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        assert_observed_artifacts([predictions])

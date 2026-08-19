from __future__ import annotations

import pandas as pd

from hdrag.embeddings import HashingEmbedder
from hdrag.metrics import attach_what_scores, normalize_prediction


def test_normalize_prediction_accepts_valid_schema() -> None:
    result = normalize_prediction(
        {
            "has_latent_requirement": "Yes",
            "requirement_category": "functional requirement",
            "user_story": {
                "who": "user",
                "what": "export data",
                "why": "keep a backup",
                "full_story": "As a user, I want to export data, so that I can keep a backup.",
            },
        }
    )
    assert result["schema_valid"] is True
    assert result["category"] == "functional"


def test_normalize_prediction_zeros_inconsistent_schema() -> None:
    result = normalize_prediction(
        {
            "has_latent_requirement": "No",
            "requirement_category": "functional requirement",
            "user_story": {"who": "", "what": "", "why": "", "full_story": ""},
        }
    )
    assert result["schema_valid"] is False
    assert result["has_requirement"] == "invalid"
    assert result["category"] == "invalid"


def test_generation_scores_include_full_user_story_similarity() -> None:
    frame = pd.DataFrame(
        {
            "gt_has_requirement": ["yes"],
            "gt_what": ["export data"],
            "pred_what": ["export data"],
            "forced_what": ["export data"],
            "gt_user_story": ["As a user, I want to export data, so that I can keep a backup."],
            "pred_user_story": ["As a user, I want to export data, so that I can keep a backup."],
            "forced_user_story": ["As a user, I want to export data, so that I can keep a backup."],
            "pred_schema_valid": [True],
            "pred_has_requirement": ["yes"],
            "forced_schema_valid": [True],
        }
    )
    scored = attach_what_scores(frame, HashingEmbedder(64))
    assert scored.loc[0, "user_story_similarity_forced"] > 0.999

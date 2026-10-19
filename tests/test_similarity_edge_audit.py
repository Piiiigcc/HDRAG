"""Independent checks for the manuscript's repeated-run and rating units."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from hdrag.revision_analysis import DIMENSIONS, human_rating_tables, interval_tables


def test_human_sd_uses_per_output_two_rater_averages():
    key = pd.DataFrame([{"output_id": f"o{i}", "method": "hdrag"} for i in range(3)])
    pairs = [(0, 2), (0, 2), (2, 2)]
    ratings = pd.DataFrame([
        {"output_id": f"o{i}", "dimension": dimension, "evaluator": evaluator, "score": score}
        for i, pair in enumerate(pairs)
        for dimension in DIMENSIONS
        for evaluator, score in zip(["E1", "E2"], pair)
    ])
    summary, _ = human_rating_tables(ratings, key)
    # Three review scores are 1,1,2: sample SD sqrt(1/3), not raw-rater SD.
    assert summary["mean"].tolist() == pytest.approx([4 / 3] * 3)
    assert summary["sd"].tolist() == pytest.approx([math.sqrt(1 / 3)] * 3)
    assert summary["score_0_proportion"].tolist() == pytest.approx([2 / 6] * 3)
    assert summary["score_2_proportion"].tolist() == pytest.approx([4 / 6] * 3)


def test_interval_what_keeps_same_reference_positive_denominator_for_three_runs():
    # Two positive reviews per canonical interval: one missed/invalid, one .8.
    audit_rows, prediction_rows = [], []
    for interval_index, score in enumerate([.7, .82, .87, .92, .97]):
        for j in range(2):
            review_id = f"r{interval_index}_{j}"
            audit_rows.append({"review_id": review_id, "adaptive_available_max_similarity": score,
                               "final_label": "functional", "iteration": 1})
            for run in [1, 2, 3]:
                prediction_rows.append({"model": "qwen3_32b", "method": "hdrag", "review_id": review_id,
                                        "iteration": 1, "run": run, "gt_label": "functional",
                                        "gt_has_requirement": "yes", "pred_label": "functional" if j else "none",
                                        "pred_has_requirement": "yes" if j else "no", "pred_schema_valid": bool(j),
                                        "what_similarity_e2e": .8 if j else float("nan")})
    composition, by_run, summary = interval_tables(pd.DataFrame(audit_rows), pd.DataFrame(prediction_rows))
    assert composition["requirement_positive"].tolist() == [2] * 5
    assert by_run["positive_n"].tolist() == [2] * 15
    assert by_run["what_similarity"].tolist() == pytest.approx([.4] * 15)
    assert summary["runs"].tolist() == [3] * 5
    assert summary["what_similarity_mean"].tolist() == pytest.approx([.4] * 5)
    assert summary["what_similarity_sd"].tolist() == pytest.approx([0.] * 5)

from __future__ import annotations

import pandas as pd

from hdrag.bootstrap import holm_adjust, paired_stratified_bootstrap


def _predictions(correct: bool) -> pd.DataFrame:
    rows = []
    for run in [1, 2, 3]:
        for index in range(40):
            truth = "yes" if index % 2 else "no"
            label = "functional" if truth == "yes" else "none"
            rows.append(
                {
                    "review_id": f"r{index}",
                    "run": run,
                    "iteration": index % 4 + 1,
                    "gt_has_requirement": truth,
                    "pred_has_requirement": truth if correct or index % 4 else ("no" if truth == "yes" else "yes"),
                    "gt_label": label,
                    "pred_label": label if correct or index % 4 else "none",
                    "what_similarity_forced": 0.8 if correct else 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_paired_bootstrap_detects_positive_difference() -> None:
    result = paired_stratified_bootstrap(
        _predictions(True), _predictions(False), "identification_f1", 200, 7
    )
    assert result["observed_difference"] > 0
    assert result["ci95_lower"] >= 0


def test_holm_adjustment_is_monotone_in_sorted_order() -> None:
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert all(0 <= value <= 1 for value in adjusted)
    assert adjusted[0] <= adjusted[2] <= adjusted[1]

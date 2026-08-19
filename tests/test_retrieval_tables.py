from __future__ import annotations

import json

import pandas as pd

from hdrag.analysis import manuscript_retrieval_tables


def test_manuscript_retrieval_tables_use_mutually_exclusive_final_categories() -> None:
    selected = [
        {"similarity": 0.9, "metadata": {"context_category": "direct_historical"}},
        {"similarity": 0.8, "metadata": {"context_category": "direct_dynamic"}},
        {"similarity": 0.7, "metadata": {"context_category": "lca"}},
        {"similarity": 0.6, "metadata": {"context_category": "relation"}},
    ]
    trace = {
        "stages": {
            "static": {
                "thresholded_top_k": {"count": 1, "top1_similarity": 0.9, "mean_similarity": 0.9}
            },
            "dynamic": {
                "gated_dynamic_candidates": {"count": 1, "top1_similarity": 0.8, "mean_similarity": 0.8}
            },
        },
        "selected": selected,
    }
    predictions = pd.DataFrame(
        [{"model": "m", "method": "hdrag", "run": 1, "retrieval_trace": json.dumps(trace)}]
    )
    table11, table12 = manuscript_retrieval_tables(predictions)
    assert len(table11) == 2
    row = table12.iloc[0]
    assert row["selected_historical_items_mean"] == 1
    assert row["selected_dynamic_items_mean"] == 1
    assert row["additional_anchor_hierarchy_relation_items_mean"] == 2
    assert row["final_context_items_mean"] == 4

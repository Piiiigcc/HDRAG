from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Config
from .llm import create_llm_client
from .provenance import normalize_evidence_status
from .utils import stable_hash


SEMANTIC_CONSISTENCY_SYSTEM_PROMPT = """You are a software-requirements annotation assistant.
Given an original app review and two expert-written user stories, determine whether the stories express the same underlying requirement.
Focus on the actionable requirement in the what component. Differences in wording, user role, or motivation do not imply inconsistency when the core requirement is the same.
Return exactly one JSON object with semantic_consistency set to Consistent, Inconsistent, or Uncertain, and brief_explanation containing a concise reason."""


def semantic_consistency_prompt(review: str, story_a: str, story_b: str) -> tuple[str, str]:
    return (
        SEMANTIC_CONSISTENCY_SYSTEM_PROMPT,
        f"Original review:\n{review.strip()}\n\nUser story A:\n{story_a.strip()}\n\nUser story B:\n{story_b.strip()}",
    )


def adjudicate_user_story_consistency(
    config: Config,
    input_path: str | Path,
    output_path: str | Path,
    model_name: str | None = None,
) -> Path:
    """Run the manuscript's advisory LLM consistency adjudication.

    The input must contain ``review_id``, ``original_review``, ``user_story_a``
    and ``user_story_b``. The output is advisory evidence; it never overwrites
    expert labels or stories.
    """
    frame = pd.read_csv(input_path)
    required = {"review_id", "original_review", "user_story_a", "user_story_b"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Consistency-adjudication input is missing columns: {missing}")
    selected_model = model_name or str(
        config.get("annotation", {}).get(
            "semantic_consistency_model",
            config["hierarchy"]["summary_backend"],
        )
    )
    client = create_llm_client(config, selected_model)
    model_config = config["llm"]["models"][selected_model]
    rows: list[dict[str, object]] = []
    for record in frame.itertuples(index=False):
        system, user = semantic_consistency_prompt(
            str(record.original_review), str(record.user_story_a), str(record.user_story_b)
        )
        result = client.generate(system, user, "semantic_consistency", cache_key=f"consistency:{record.review_id}")
        parsed = result.parsed if isinstance(result.parsed, dict) else {}
        judgment = str(parsed.get("semantic_consistency", "")).strip().title()
        explanation = str(parsed.get("brief_explanation", "")).strip()
        valid = judgment in {"Consistent", "Inconsistent", "Uncertain"} and bool(explanation)
        model_judgment = judgment if valid else "Uncertain"
        final_resolution = str(getattr(record, "final_resolution", "") or "").strip()
        resolution_status = str(getattr(record, "resolution_status", "") or "").strip()
        expert_disagreed = str(getattr(record, "expert_disagreed_with_model", "") or "").strip()
        rows.append(
            {
                "review_id": record.review_id,
                "semantic_consistency": model_judgment,
                "model_judgment": model_judgment,
                "brief_explanation": explanation if valid else "Invalid model output.",
                "schema_valid": valid,
                "model": selected_model,
                "model_id": client.model_id,
                "model_access_date": model_config.get("access_date"),
                "system_prompt_hash": stable_hash(SEMANTIC_CONSISTENCY_SYSTEM_PROMPT, length=64),
                "prompt_hash": stable_hash(system, user, length=64),
                "input_row_hash": stable_hash(
                    record.review_id,
                    record.original_review,
                    record.user_story_a,
                    record.user_story_b,
                    length=64,
                ),
                "requires_human_resolution": model_judgment in {"Inconsistent", "Uncertain"},
                "expert_disagreed_with_model": expert_disagreed,
                "final_resolution": final_resolution,
                "resolution_status": resolution_status or (
                    "pending" if model_judgment in {"Inconsistent", "Uncertain"} else "not_required"
                ),
                "evidence_status": normalize_evidence_status(config.get("project", {}).get("evidence_status")),
                "raw_output": result.content,
                "error": result.error or "",
            }
        )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target, index=False)
    return target

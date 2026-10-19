from __future__ import annotations

import json
from typing import Iterable

from .types import RetrievalItem


SYSTEM_PROMPT = """You are a software requirements analyst. Process one mobile-app review.
Task definitions:
1. A requirement-informative review contains an actionable request to add, remove, change, repair, or improve software behaviour or a system quality attribute.
2. A functional requirement describes what the system should do or how functional logic should be added, changed, or fixed.
3. A non-functional requirement describes a cross-functional quality attribute, such as reliability, responsiveness, stability, security, usability, maintainability, or portability.
4. Mere sentiment, praise, insults, or vague statements without an actionable implication are not requirements.

Output rules:
1. Return exactly one valid JSON object in English.
2. Do not output Markdown, explanations, alternative answers, or additional fields.
3. If no requirement is present, set "has_latent_requirement" to "No", set "requirement_category" to "None", and set all fields within "user_story" to empty strings.
4. If a requirement is present, set "has_latent_requirement" to "Yes", classify it as either a functional requirement or a non-functional requirement, and generate exactly one user story in the following form: As a [who], I want [what], so that [why].
5. Retrieved knowledge is supporting evidence only. Do not copy a retrieved historical example when it conflicts with the target review."""

OUTPUT_TEMPLATE = {
    "has_latent_requirement": "Yes or No",
    "requirement_category": "functional requirement, non-functional requirement, or None",
    "user_story": {"who": "user role", "what": "actionable requirement",
                   "why": "reason or intended benefit", "full_story": "As a ..., I want ..., so that ..."},
}


FORCED_GENERATION_SYSTEM_PROMPT = """You are a software requirements analyst.
The supplied app review is known to contain a latent requirement. Extract it without deciding whether it exists.
Classify a functional requirement as software behaviour or functional logic to add, change, or fix. Classify a non-functional requirement as a cross-functional quality attribute, such as reliability, responsiveness, stability, security, usability, maintainability, or portability.
Retrieved knowledge is supporting evidence only. Do not copy a retrieved historical example when it conflicts with the target review.
Return exactly one valid JSON object in English and no markdown, explanations, alternative answers, or additional fields, with keys:
requirement_category, user_story.
requirement_category must be functional requirement or non-functional requirement.
user_story must contain who, what, why, and full_story. full_story must follow:
As a <who>, I want <what>, so that <why>.
Use only the review and supplied context; do not invent product facts."""


SUMMARY_SYSTEM_PROMPT = """You summarize a cluster of requirements-engineering knowledge.
Preserve concrete actors, requested behavior, quality attributes, motivations, and product constraints.
Do not add facts. Return plain text only, at most 180 words."""


def _context_block(items: Iterable[RetrievalItem]) -> str:
    records = []
    for index, item in enumerate(items, start=1):
        records.append(
            {
                "rank": index,
                "source": item.source,
                "type": item.entity_type,
                "similarity": round(float(item.similarity), 6),
                "gate_score": None if item.gate_score is None else round(float(item.gate_score), 6),
                "text": item.text,
            }
        )
    return json.dumps(records, ensure_ascii=False)


def classification_prompt(review: str, contexts: Iterable[RetrievalItem],
                          application_name: str | None = None) -> tuple[str, str]:
    system = SYSTEM_PROMPT
    if application_name is not None:
        if not isinstance(application_name, str) or not application_name.strip():
            raise ValueError("Private application_name must be a non-empty string")
        system = system.replace("one mobile-app review", f"one {application_name.strip()} app review", 1)
    user = (
        "Retrieved requirement knowledge:\n"
        f"{_context_block(contexts)}\n\n"
        "Target review:\n"
        f"{review.strip()}\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(OUTPUT_TEMPLATE, indent=2)}"
    )
    return system, user


def forced_generation_prompt(review: str, contexts: Iterable[RetrievalItem]) -> tuple[str, str]:
    user = (
        "Retrieved requirement knowledge (may be empty and may contain irrelevant examples):\n"
        f"{_context_block(contexts)}\n\n"
        "Target review known to contain a latent requirement:\n"
        f"{review.strip()}"
    )
    return FORCED_GENERATION_SYSTEM_PROMPT, user


def summary_prompt(texts: list[str]) -> tuple[str, str]:
    numbered = "\n".join(f"[{index}] {text}" for index, text in enumerate(texts, start=1))
    return SUMMARY_SYSTEM_PROMPT, f"Cluster members:\n{numbered}"

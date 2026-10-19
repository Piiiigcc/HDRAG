from hdrag.prompts import SYSTEM_PROMPT, classification_prompt


def test_classification_prompt_contains_the_table_2_decision_rules() -> None:
    system, user = classification_prompt("Please fix the broken export.", [])

    assert "actionable request" in system
    assert "Mere sentiment" in system
    assert "Retrieved knowledge is supporting evidence only" in system
    assert user.startswith("Retrieved requirement knowledge")
    assert "Please fix the broken export." in user
    assert "Required JSON schema:" in user
    assert '"full_story"' in user

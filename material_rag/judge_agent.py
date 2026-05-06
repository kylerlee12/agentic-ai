"""Judge Agent: 4B Qwen model that evaluates if computed properties match desired properties."""
from langchain_community.llms import Ollama


JUDGE_PROMPT = """You are a judge evaluating material design results.

DESIRED PROPERTIES (target):
{desired_properties}

COMPUTED PROPERTIES (from RVE analysis):
{computed_properties}

Student reasoning/approach:
{student_reasoning}

Evaluate:
1. Do the computed properties match the desired properties within reasonable tolerance? (e.g. E within 10%, nu within 0.05)
2. Is the approach sound?

Respond with a JSON object:
{{"approved": true/false, "reason": "brief explanation", "feedback": "suggestions if not approved"}}
"""


def create_judge_llm():
    return Ollama(model="qwen3:4b", temperature=0, timeout=300)


def judge_result(
    desired_properties: dict,
    computed_properties: dict,
    student_reasoning: str = "",
) -> dict:
    """
    Judge whether the computed properties satisfy the desired properties.
    Returns dict with approved (bool), reason (str), feedback (str).
    """
    import json as _json
    llm = create_judge_llm()
    prompt = JUDGE_PROMPT.format(
        desired_properties=_json.dumps(desired_properties, indent=2),
        computed_properties=_json.dumps(computed_properties, indent=2),
        student_reasoning=student_reasoning or "No additional reasoning provided.",
    )
    response = llm.invoke(prompt).strip()

    # Parse JSON from response (may be embedded in text)
    import json
    import re
    try:
        match = re.search(r"\{[^{}]*\"approved\"[^{}]*\}", response)
        if match:
            data = json.loads(match.group())
            return {
                "approved": data.get("approved", False),
                "reason": data.get("reason", response),
                "feedback": data.get("feedback", ""),
            }
    except json.JSONDecodeError:
        pass

    # Fallback: infer from keywords
    approved = "approved" in response.lower() and "false" not in response[:100].lower()
    return {
        "approved": approved,
        "reason": response[:500],
        "feedback": "",
    }

"""
Step 10: Featherless narrative summary.

Turns a pipeline result (which already includes the deterministic
interpretation.py findings) into a short plain-language paragraph via an
LLM call, explicitly instructed not to invent numbers. This sits on top of
interpretation.py, not instead of it -- interpretation.py's numbers are
computed once and handed to the model as the only numbers it's allowed to
reference; the model's job is prose, not arithmetic.
"""
import json
import os

import requests

FEATHERLESS_API_URL = "https://api.featherless.ai/v1/chat/completions"
FEATHERLESS_MODEL = os.environ.get("FEATHERLESS_MODEL", "Qwen/Qwen2.5-7B-Instruct")

_SYSTEM_PROMPT = (
    "You write a fast-read summary of a knee imaging analysis for a radiologist "
    "triaging cases, not a patient-facing explainer. Rules: "
    "(1) Only reference numbers that literally appear in the JSON you are given -- "
    "never compute, estimate, or invent a number that isn't there. "
    "(2) Lead with whatever is abnormal or outside the typical range; if nothing is, "
    "say so in one clause and move on -- do not pad a normal case with filler. "
    "(3) Maximum 3 sentences. No headers, no bullet points, no restating the scope "
    "note or disclaimer (already shown elsewhere in the UI) -- every sentence must "
    "carry a finding, not a caveat. "
    "(4) Not a diagnosis; do not use diagnostic language ('you have osteoarthritis', "
    "'this is a tear'). "
    "(5) If a field is null or missing (e.g. tibia on the CT track), omit it silently "
    "rather than noting its absence, unless its absence is itself the main finding."
)


def generate_narrative_summary(result: dict) -> str:
    api_key = os.environ.get("FEATHERLESS_API_KEY")
    if not api_key:
        raise RuntimeError("FEATHERLESS_API_KEY is not set")

    user_prompt = (
        "Summarize this analysis result in plain language:\n\n"
        f"{json.dumps(result, indent=2)}"
    )

    resp = requests.post(
        FEATHERLESS_API_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": FEATHERLESS_MODEL,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 350,
            "temperature": 0.2,
        },
        timeout=45,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()

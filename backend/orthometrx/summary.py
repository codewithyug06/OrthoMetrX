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

FEATHERLESS_API_URL = os.environ.get("FEATHERLESS_API_URL", "https://api.featherless.ai/v1/chat/completions")
FEATHERLESS_MODEL = os.environ.get("FEATHERLESS_MODEL", "Qwen/Qwen2.5-7B-Instruct")
FEATHERLESS_MAX_TOKENS = int(os.environ.get("FEATHERLESS_MAX_TOKENS", "350"))
FEATHERLESS_TIMEOUT_SECONDS = float(os.environ.get("FEATHERLESS_TIMEOUT_SECONDS", "45"))

_SYSTEM_PROMPT = (
    "You summarize research-prototype knee imaging analysis results for a "
    "non-clinical reader. Rules: (1) Only reference numbers that literally "
    "appear in the JSON you are given -- never compute, estimate, or invent "
    "a number that isn't there. (2) This is not a diagnosis; do not use "
    "diagnostic language ('you have osteoarthritis', 'this is a tear'). "
    "(3) Keep it to 4-6 plain sentences, no headers or bullet points. "
    "(4) If a field is null or missing (e.g. tibia on the CT track), say "
    "it wasn't available rather than guessing a value."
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
            "max_tokens": FEATHERLESS_MAX_TOKENS,
            "temperature": 0.2,
        },
        timeout=FEATHERLESS_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()

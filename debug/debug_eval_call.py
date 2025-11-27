# debug/debug_eval_call.py

import sys, os
# make the project root importable (adjusts sys.path so "server" package is found)
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import asyncio
from server.aipipe_client import call_aipipe, redact_secrets

prompt = """
Grade the following student submission.

QUESTION: What is the capital of France?
RUBRIC: Correct answer: 1 point
STUDENT ANSWER: Paris

Output ONLY JSON.
"""

async def test():
    system_prompt = None
    try:
        # try to load the grader system prompt if available
        system_prompt = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", "grader_system.txt")).read()
    except Exception:
        # fallback to None if file can't be read
        system_prompt = None

    res = await call_aipipe(
        prompt=prompt,
        model_hint="openai/gpt-4o-mini",
        temperature=0.0,
        system_prompt=system_prompt,
        json_only_enforce=True,
        timeout=30
    )

    print("\n--- RAW CLIENT RETURN ---")
    for k, v in res.items():
        # redact and pretty-print non-scalar values
        if isinstance(v, (str, int, float, bool)) or v is None:
            print(f"{k} = {v!r}")
        else:
            print(f"{k} = {redact_secrets(v)}")

if __name__ == "__main__":
    asyncio.run(test())

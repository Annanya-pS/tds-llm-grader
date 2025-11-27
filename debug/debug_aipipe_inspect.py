# debug/debug_aipipe_inspect.py
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import asyncio
import os
import json
from pprint import pprint
from server.aipipe_client import call_aipipe, redact_secrets

async def inspect_once(model_hint=None):
    prompt = (
        "Return a JSON object with keys score, max_score, breakdown, feedback, confidence(0-1), "
        "and rationale. Use numbers for scores. Output only the JSON object."
    )
    print("Using model_hint:", model_hint)
    res = await call_aipipe(
        prompt=prompt,
        model_hint=model_hint or "openai/gpt-4o-mini",
        temperature=0.0,
        json_only_enforce=True,
        system_prompt=None,  # system prompt optional for this test
        timeout=30
    )

    print("\n--- TOP-LEVEL RETURN (client output) ---")
    # safe print of returned dict keys
    for k in ("ok", "status_code", "model_used", "raw_response", "prompt_hash", "error"):
        print(f"{k}: {res.get(k)!r}")

    print("\n--- raw_response (repr, truncated) ---")
    rr = res.get("raw_response")
    from server.aipipe_client import redact_secrets
    print(repr(redact_secrets(rr)[:200]) if rr else "None")

    print("\n--- response_body (redacted) ---")
    try:
        rb = res.get("response_body")
        print(redact_secrets(rb) if rb is not None else "None")
    except Exception as e:
        print("Failed to redact response_body:", e)

    print("\n--- response_body keys / type ---")
    rb = res.get("response_body")
    if isinstance(rb, dict):
        print("keys:", list(rb.keys()))
        # if choices exist, show the first choice structure (redacted)
        choices = rb.get("choices")
        if choices:
            print("choices[0] type:", type(choices[0]).__name__)
            try:
                # print redacted first choice
                print("choices[0] (redacted):", redact_secrets(choices[0]))
            except Exception:
                pprint(choices[0])
    else:
        print("response_body is not a dict, type:", type(rb).__name__)

if __name__ == "__main__":
    asyncio.run(inspect_once())

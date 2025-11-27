import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

import httpx
from server.aipipe_client import redact_secrets

async def test_aipipe():
    token = os.getenv("AIPIPE_API_KEY")
    
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "Say 'hello' in JSON format: {\"message\": \"hello\"}"}
        ],
        "temperature": 0.0,
        "max_tokens": 100
    }
    
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://aipipe.org/openrouter/v1/chat/completions",
            json=payload,
            headers=headers
        )
        print(f"Status: {response.status_code}")
        # redact provider response before printing
        print(f"Response: {redact_secrets(response.text)}")

asyncio.run(test_aipipe())

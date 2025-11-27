"""
server/aipipe_client.py

Async Aipipe client wrapper for TDS LLM grading project.

Features:
- Reads AIPIPE_API_KEY from env
- Supports primary model_hint and fallback_models
- Retries on transient HTTP errors
- Optional "json_only" enforcement (adds a short instruction to the prompt)
- Logs non-sensitive metadata (no API keys)
- Returns raw_response (text) and parsed JSON if requested

Install dependencies:
    pip install httpx tenacity python-dotenv
"""
import re
from typing import Any
import os
import json
import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Configure module logger (do not include secrets in logs)
logger = logging.getLogger("aipipe_client")
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(ch)

AIPIPE_BASE = os.getenv("AIPIPE_BASE_URL", "https://aipipe.org/openrouter/v1")
CHAT_COMPLETIONS_PATH = "/chat/completions"  # Not used anymore, but keep for reference
AIPIPE_KEY = os.getenv("AIPIPE_API_KEY")

if not AIPIPE_KEY:
    logger.warning("AIPIPE_API_KEY is not set in environment. Set it in your runtime environment.")

# default endpoint; if Aipipe docs differ, overwrite AIPIPE_BASE or update send path
CHAT_COMPLETIONS_PATH = "/chat/completions"

# Defaults (changeable)
DEFAULT_TIMEOUT = 30.0  # seconds
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0

# Fallback models (configurable)
DEFAULT_FALLBACK_MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3"]


def _hash_prompt(prompt: str) -> str:
    """Return sha256 hash of the prompt for audit logging."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()



def _as_text(obj: Any) -> str:
    """
    Convert common objects to a text representation for redaction.
    - dict/list: JSON string
    - bytes: decode as utf-8 (fallback to repr)
    - otherwise: str(obj)
    """
    try:
        if isinstance(obj, (dict, list)):
            return json.dumps(obj, ensure_ascii=False)
        if isinstance(obj, bytes):
            try:
                return obj.decode("utf-8", errors="replace")
            except Exception:
                return repr(obj)
        return str(obj)
    except Exception:
        return repr(obj)


def redact_secrets(obj: Any, extra_tokens: Optional[list] = None) -> str:
    """
    Redact likely secret values from text.

    - obj: input (str, dict, list, bytes). Returns a redacted string.
    - extra_tokens: optional list of literal tokens (strings) to redact (e.g., runtime AIPIPE_API_KEY).
    
    Redaction rules implemented:
    1. If `AIPIPE_API_KEY` exists in environment and appears in text, it is replaced.
    2. Bearer / API key patterns after keywords like "Authorization", "api_key", "apikey", "token" are redacted.
    3. Long hex-like sequences (>=20 hex chars) are redacted.
    4. Extra literal tokens passed in `extra_tokens` are redacted.

    Returns:
      a string with sensitive substrings replaced by "[REDACTED]".
    """
    text = _as_text(obj)

    # 1) redact the actual environment AIPIPE_API_KEY if present
    env_key = os.getenv("AIPIPE_API_KEY")
    if env_key:
        if env_key in text:
            text = text.replace(env_key, "[REDACTED]")

    # 2) redact any literal extra tokens provided by caller
    if extra_tokens:
        for tok in extra_tokens:
            if tok and tok in text:
                text = text.replace(tok, "[REDACTED]")

    # 3) common key patterns: Authorization: Bearer <token>, api_key=..., apikey: ...
    #    Replace the token part while keeping the field name for context.
    patterns = [
        # Authorization: Bearer <TOKEN>
        r'(?i)(authorization\s*[:=]\s*bearer\s+)([A-Za-z0-9\-\._~+/]+=*)',
        # api_key= or api_key: or "api_key" : "<token>"
        r'(?i)(api[_-]?key\s*[:=]\s*)(["\']?)([A-Za-z0-9\-_\.\/\+]{8,})\2',
        # token= or token: <token>
        r'(?i)(token\s*[:=]\s*)(["\']?)([A-Za-z0-9\-_\.\/\+]{8,})\2',
        # basic token patterns like "key":"<value>"
        r'(?i)(key\s*[:=]\s*)(["\']?)([A-Za-z0-9\-_\.\/\+]{8,})\2',
    ]

    for pat in patterns:
        text = re.sub(pat, lambda m: m.group(1) + "[REDACTED]", text)

    # 4) redact long hex-like sequences (>=20 hex chars) which often are keys/tokens
    text = re.sub(r'([A-Fa-f0-9]{20,})', '[REDACTED]', text)

    # 5) redact long alphanumeric tokens (>=30 chars) that look like long tokens
    text = re.sub(r'([A-Za-z0-9\-_]{30,})', '[REDACTED]', text)

    return text

async def _post(
    client: httpx.AsyncClient,
    url: str,
    headers: Dict[str, str],
    json_body: Dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
) -> httpx.Response:
    """Simple POST helper with timeout."""
    response = await client.post(url, json=json_body, headers=headers, timeout=timeout)
    return response

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(httpx.HTTPError),
)
async def _call_api_once(
    payload: Dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
) -> httpx.Response:
    """Call the Aipipe endpoint once. Retries are handled by decorator on network errors."""
    if not AIPIPE_KEY:
        raise RuntimeError("AIPIPE_API_KEY environment variable not set")

    # FIX: Build URL correctly - AIPIPE_BASE should be https://aipipe.org/openrouter/v1
    url = f"{AIPIPE_BASE}/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {AIPIPE_KEY}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient() as client:
        response = await _post(client, url, headers, payload, timeout=timeout)
        return response

def _extract_first_json_substring(s: Optional[str]) -> Optional[str]:
    """
    Given a string s, find the first balanced JSON object substring starting at the
    first '{' and return it as a string. If none found, return the original string.

    This protects against cases where the assistant content is followed by the
    provider's response JSON appended (which we saw in AIPipe responses).
    """
    if not s or not isinstance(s, str):
        return s

    text = s.strip()

    first_open = text.find("{")
    if first_open == -1:
        return text

    stack = 0
    end_idx = -1
    for i in range(first_open, len(text)):
        ch = text[i]
        if ch == "{":
            stack += 1
        elif ch == "}":
            stack -= 1
            if stack == 0:
                end_idx = i
                break

    if end_idx != -1:
        # return just the balanced JSON substring
        return text[first_open : end_idx + 1].strip()
    # nothing balanced found — return original trimmed text
    return text


# --- REPLACE THE call_aipipe FUNCTION WITH THIS VERSION ---
async def call_aipipe(
    prompt: str,
    model_hint: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    json_only_enforce: bool = False,
    system_prompt: Optional[str] = None,
    stop_sequences: Optional[List[str]] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """
    Calls Aipipe chat completion endpoint and returns a structured result.

    Parameters:
      - prompt: the user-facing prompt content (string)
      - model_hint: which model to route the request to
      - temperature, max_tokens: request params
      - json_only_enforce: if True, append JSON enforcement instruction to the user prompt
      - system_prompt: optional system role content (will be inserted as role 'system')
      - stop_sequences, timeout: optional.

    Returns dict with keys:
      - ok, status_code, model_used, raw_response, response_body, prompt_hash, error
    """

    prompt_hash = _hash_prompt(prompt)

    # Append JSON enforcement to user prompt if requested
    effective_user_prompt = prompt
    if json_only_enforce:
        effective_user_prompt = (
            prompt
            + "\n\nIMPORTANT: Return ONLY a single JSON object as the assistant output."
            + " Do not include any extra text, explanation, or markdown. Exact JSON only."
        )

    # Build messages list with optional system prompt first
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": effective_user_prompt})

    body = {
        "model": model_hint if model_hint else DEFAULT_FALLBACK_MODELS[0],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if stop_sequences:
        body["stop"] = stop_sequences

    try:
        response = await _call_api_once(body, timeout=timeout)
    except Exception as e:
        logger.exception("Aipipe request failed after retries")
        return {
            "ok": False,
            "status_code": None,
            "model_used": body.get("model"),
            "raw_response": None,
            "response_body": None,
            "prompt_hash": prompt_hash,
            "error": str(e),
        }

    status = response.status_code
    try:
        resp_json = response.json()
    except Exception:
        text = response.text
        redacted_text = redact_secrets(text)
        logger.warning("Aipipe returned non-JSON response; captured raw text.")
        return {
            "ok": status == 200,
            "status_code": status,
            "model_used": body.get("model"),
            "raw_response": redacted_text,
            "response_body": None,
            "prompt_hash": prompt_hash,
            "error": "non_json_response",
        }

    # Extract assistant text content (OpenRouter-style)
        # ------------------ Robust assistant content extraction ------------------
    raw_content = None

    try:
        choices = resp_json.get("choices") or []

        if len(choices) > 0 and isinstance(choices[0], dict):
            first = choices[0]

            # 1) OpenAI / OpenRouter modern: choices[0].message.content (string)
            message = first.get("message")
            if isinstance(message, dict):
                # Some providers return {"content": "text"} or {"content": {"type":"...","parts":[...]} }
                content_field = message.get("content")
                if isinstance(content_field, str):
                    raw_content = content_field
                elif isinstance(content_field, dict):
                    # e.g., Anthropic-like or other shapes -> check 'parts' or nested string
                    parts = content_field.get("parts")
                    if isinstance(parts, list) and parts:
                        # join parts into one string
                        raw_content = "".join(str(p) for p in parts)
                    else:
                        # fallback to stringifying the dict
                        raw_content = json.dumps(content_field, ensure_ascii=False)
            # 2) Some responses use choices[0].text (older OpenAI style)
            if raw_content is None and first.get("text"):
                raw_content = first.get("text")
            # 3) Anthropic style: choices[0].message may be a string directly
            if raw_content is None and isinstance(message, str):
                raw_content = message
            # 4) Some wrappers put result in 'output' or 'result' fields
            if raw_content is None:
                if first.get("output"):
                    raw_content = _as_text(first.get("output"))
                elif first.get("result"):
                    raw_content = _as_text(first.get("result"))

        # 5) As a last resort, look for common top-level fields
        if raw_content is None and isinstance(resp_json, dict):
            # check top-level 'output' or 'text' or 'message' keys
            for key in ("output", "text", "message", "response"):
                if key in resp_json:
                    rc = resp_json.get(key)
                    if isinstance(rc, str):
                        raw_content = rc
                        break
                    else:
                        raw_content = _as_text(rc)
                        break

    except Exception:
        raw_content = None

    # If nothing found, log a redacted debug of the response body to help diagnosis
    if raw_content is None:
        try:
            redacted = redact_secrets(resp_json)
            logger.debug("Could not extract assistant content. Full response (redacted): %s", redacted)
        except Exception:
            logger.debug("Could not extract assistant content and failed to stringify response body.")
    # -------------------------------------------------------------------------
    
    logger.info(
        "Aipipe call finished; status=%s; provider_model=%s; prompt_hash=%s",
        status,
        resp_json.get("model") or body.get("model"),
        prompt_hash,
    )

    if isinstance(raw_content, str):
        raw_content = _extract_first_json_substring(raw_content)



    return {
        "ok": status == 200,
        "status_code": status,
        "model_used": resp_json.get("model") or body.get("model"),
        "raw_response": raw_content,
        "response_body": resp_json,
        "prompt_hash": prompt_hash,
        "error": None if status == 200 else f"http_status_{status}",
    }


# --- REPLACE THE call_with_fallbacks FUNCTION WITH THIS VERSION ---
async def call_with_fallbacks(
    prompt: str,
    model_hints: Optional[List[str]] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    json_only_enforce: bool = True,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    fallback_models: Optional[List[str]] = None,
    system_prompt: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Attempt calls to a list of models until a suitable response is returned.

    Parameters:
      - prompt: user prompt
      - model_hints: preferred list of model hints to try
      - json_only_enforce: whether to enforce JSON-only instruction on user prompt
      - system_prompt: optional system role message to include on every call

    Returns (result_dict, used_model_hint)
    """
    fallback_models = fallback_models or DEFAULT_FALLBACK_MODELS
    model_hints = model_hints or fallback_models

    last_result = None
    for model in model_hints:
        logger.info("Trying model hint: %s", model)
        res = await call_aipipe(
            prompt=prompt,
            model_hint=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_only_enforce=json_only_enforce,
            system_prompt=system_prompt,
        )
        last_result = res
        # Consider successful if ok and raw_response non-empty
        if res.get("ok") and res.get("raw_response"):
            return res, model
        logger.info("Model %s failed to produce usable output; trying next.", model)

    logger.warning("All fallback models exhausted without usable output.")
    return last_result or {"ok": False, "error": "no_response"}, None

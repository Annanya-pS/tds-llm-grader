"""
Core grading logic with retry and fallback mechanisms
"""
import re
import json
import hashlib
import logging
from typing import Dict, Any, Optional, Tuple
from datetime import timezone, datetime

from server.aipipe_client import call_aipipe, redact_secrets
from server.schemas import GradeResponse
from server.db import insert_grade_record, update_grade_with_override
import yaml

# Module logger (do NOT force level here; control at the script entrypoint)
logger = logging.getLogger(__name__)
logger.debug("grader module loaded")

# Load configuration
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Load prompts 
with open("prompts/grader_system.txt", "r") as f:
    SYSTEM_PROMPT = f.read()

with open("prompts/grader_template.txt", "r") as f:
    GRADER_TEMPLATE = f.read()


def compute_prompt_hash(question: str, rubric: str, answer: str) -> str:
    """
    Compute a hash of the grading inputs for reproducibility tracking.

    Args:
        question: The question text
        rubric: The rubric text
        answer: The student's answer

    Returns:
        SHA-256 hash as hex string
    """
    content = f"{question}|||{rubric}|||{answer}"
    return hashlib.sha256(content.encode()).hexdigest()


def build_grading_prompt(question: str, rubric: str, answer: str) -> str:
    """
    Build the grading prompt from template with few-shot examples.

    Args:
        question: The question text
        rubric: The rubric criteria
        answer: Student's answer

    Returns:
        Formatted prompt string
    """
    return GRADER_TEMPLATE.format(
        question=question,
        rubric=rubric,
        answer=answer
    )


def extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """
    Robustly extract and parse a JSON object from an LLM response.

    Strategy (in order):
    1. If the entire response parses as JSON, return it.
    2. Remove common markdown fences (```json``` / ```).
    3. Find the first '{' and then find the matching closing '}' using a stack
       so nested objects are handled correctly. Parse that substring.
    4. If that fails, try to locate the longest {...} substring via regex as fallback.
    5. If still fails, try small repairs (single->double quotes, remove trailing commas).
    6. If still fails, raise json.JSONDecodeError with the redacted fragment for debugging.
    """
    if not isinstance(response_text, str):
        raise json.JSONDecodeError("Response is not a string", str(response_text), 0)

    # 1) Direct parse (allows leading/trailing whitespace)
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # Helper to strip code fences and leading/trailing whitespace
    def _strip_code_fences(s: str) -> str:
        # Remove triple-backtick blocks (```json or ```) and single backticks
        s = re.sub(r"```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```", "", s)
        s = s.replace("`", "")
        return s.strip()

    cleaned = _strip_code_fences(response_text)

    # 2) Balanced-brace scanning: find first '{' then match to corresponding '}'
    first_open = cleaned.find("{")
    if first_open != -1:
        stack = []
        for i in range(first_open, len(cleaned)):
            ch = cleaned[i]
            if ch == "{":
                stack.append(i)
            elif ch == "}":
                if stack:
                    stack.pop()
                # if stack is empty, we closed the top-level object
                if not stack:
                    candidate = cleaned[first_open: i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        # continue scanning (maybe there are multiple objects)
                        continue

    # 3) Fallback: regex to find {...} blocks and attempt to parse the largest one
    try:
        matches = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", cleaned, flags=re.DOTALL)
    except re.error:
        matches = re.findall(r"\{[\s\S]*?\}", cleaned, flags=re.DOTALL)

    if matches:
        matches.sort(key=lambda s: len(s), reverse=True)
        for m in matches:
            try:
                return json.loads(m)
            except json.JSONDecodeError:
                continue

    # 4) As a last resort, try to repair minor common problems:
    repair = cleaned.strip()
    if repair.count("'") > 0 and repair.count('"') == 0:
        repair_candidate = repair.replace("'", '"')
        repair_candidate = re.sub(r",\s*}", "}", repair_candidate)
        repair_candidate = re.sub(r",\s*]", "]", repair_candidate)
        try:
            return json.loads(repair_candidate)
        except json.JSONDecodeError:
            pass

    # 5) Logging then raise
    try:
        debug_fragment = redact_secrets(cleaned[:1000])
    except Exception:
        debug_fragment = cleaned[:1000]

    logger.error("Failed to extract JSON from LLM response. Redacted snippet: %s", debug_fragment)
    raise json.JSONDecodeError("No valid JSON found in response", cleaned, 0)


def validate_grade_response(data: Dict[str, Any]) -> GradeResponse:
    """
    Validate parsed JSON against GradeResponse schema.

    Args:
        data: Parsed JSON dictionary

    Returns:
        Validated GradeResponse object

    Raises:
        ValueError: If validation fails
    """
    # Ensure required fields exist
    required = ["score", "max_score", "breakdown", "feedback", "confidence", "rationale"]
    for field in required:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")

    # Add metadata fields (caller will overwrite prompt_hash and timestamp)
    data.setdefault("prompt_hash", "placeholder")
    if "timestamp" not in data:
        data["timestamp"] = datetime.now(timezone.utc)

    return GradeResponse(**data)


async def grade_with_llm(
    question: str,
    rubric: str,
    answer: str,
    student_id: str,
    question_id: str,
    model_hint: Optional[str] = None
) -> GradeResponse:
    """
    Grade a student submission using LLM with retry and fallback logic.
    """
    prompt_hash = compute_prompt_hash(question, rubric, answer)
    base_prompt = build_grading_prompt(question, rubric, answer)

    # Configuration
    max_attempts = config.get("retry", {}).get("max_attempts", 2)
    fallback_models = config.get("llm", {}).get("fallback_models", [])
    temperature = config.get("llm", {}).get("temperature", 0.0)

    models_to_try = [model_hint or config.get("llm", {}).get("default_model")] + fallback_models
    attempt = 0

    for model in models_to_try:
        for retry in range(max_attempts):
            attempt += 1
            try:
                # Add JSON enforcement on retry
                if retry > 0:
                    current_prompt = base_prompt + "\n\nIMPORTANT: Respond with ONLY valid JSON. No markdown, no preamble, no explanations. Just the JSON object."
                else:
                    current_prompt = base_prompt

                logger.info(f"Grading attempt {attempt}: model={model}, retry={retry}")
                logger.debug(f"Prompt length: {len(current_prompt)} chars, System prompt length: {len(SYSTEM_PROMPT)} chars")

                # Call LLM (client returns structured dict)
                response = await call_aipipe(
                    prompt=current_prompt,
                    model_hint=model,
                    temperature=temperature,
                    system_prompt=SYSTEM_PROMPT
                )

                raw_response = response.get("raw_response")
                model_used = response.get("model_used") or response.get("model")

                # Defensive normalization if raw_response exists
                if raw_response and isinstance(raw_response, str):
                    raw_response = raw_response.strip()
                    raw_response = raw_response.replace("```json", "").replace("```", "").strip()
                    first_brace = raw_response.find("{")
                    if first_brace > 0:
                        raw_response = raw_response[first_brace:].strip()

                    try:
                        redacted_snip = redact_secrets(raw_response[:1000])
                        logger.debug("RAW_RESPONSE_REDACTED (repr): %r", redacted_snip)
                    except Exception:
                        logger.debug("RAW_RESPONSE debug logging failed.")
                else:
                    try:
                        full_body = response.get("response_body")
                        logger.debug("No raw_response extracted. Full provider response (redacted): %s", redact_secrets(full_body))
                    except Exception:
                        logger.debug("No raw_response and response_body unavailable for redaction.")
                    raise ValueError("No assistant content found in response; will retry or fallback.")

                # Optionally log entire raw_response redacted
                if config.get("logging", {}).get("log_raw_responses"):
                    logger.debug("Raw LLM response (redacted): %s", redact_secrets(raw_response[:1000]))

                # --- Parse JSON: fast path then robust fallback ---
                try:
                    parsed_json = json.loads(raw_response)
                except Exception as fast_e:
                    logger.debug("Direct json.loads failed: %s. Falling back to extractor.", str(fast_e))
                    parsed_json = extract_json_from_response(raw_response)

                # FIX: Remove timestamp from parsed_json before storing
                # The timestamp should come from the GradeResponse object, not the LLM
                parsed_json_for_storage = {k: v for k, v in parsed_json.items() if k != "timestamp"}

                # Validate schema and build GradeResponse
                grade_response = validate_grade_response(parsed_json)

                # Update metadata
                grade_response.model_hint = model_used
                grade_response.prompt_hash = prompt_hash
                grade_response.needs_human_review = False

                # Store in database (raw_response redacted, parsed_json without datetime)
                await insert_grade_record(
                    student_id=student_id,
                    question_id=question_id,
                    question=question,
                    rubric=rubric,
                    answer=answer,
                    raw_response=redact_secrets(raw_response),
                    parsed_json=parsed_json_for_storage,  # Use cleaned version
                    grade_response=grade_response
                )

                logger.info(f"Successfully graded submission: score={grade_response.score}/{grade_response.max_score}")
                return grade_response

            except (json.JSONDecodeError, ValueError) as e:
                try:
                    logger.warning("Parsing/validation failed on attempt %s: %s. Raw response (redacted): %s",
                                   attempt, str(e), redact_secrets((raw_response or "")[:500]))
                except Exception:
                    logger.warning("Parsing/validation failed on attempt %s: %s", attempt, str(e))
                continue

            except Exception as e:
                logger.error(f"Error on attempt {attempt} with model {model}: {str(e)}")
                continue

    # All attempts failed - return deterministic fallback
    logger.error(f"All grading attempts failed for student={student_id}, question={question_id}")

    fallback_grade = GradeResponse(
        score=0.0,
        max_score=10.0,
        breakdown={"error": 0.0},
        feedback="Unable to grade automatically. This submission requires human review.",
        confidence=0.0,
        rationale="All automated grading attempts failed due to parsing errors or API failures.",
        model_hint="fallback",
        prompt_hash=prompt_hash,
        needs_human_review=True,
        timestamp=datetime.now(timezone.utc)
    )

    # Store fallback grade in database
    try:
        await insert_grade_record(
            student_id=student_id,
            question_id=question_id,
            question=question,
            rubric=rubric,
            answer=answer,
            raw_response="FALLBACK_ALL_ATTEMPTS_FAILED",
            parsed_json={},  # Empty dict - no problematic datetime
            grade_response=fallback_grade
        )
    except Exception as db_exc:
        try:
            logger.error("Failed to store fallback grade (redacted): %s", redact_secrets(str(db_exc)))
        except Exception:
            logger.error("Failed to store fallback grade and could not redact exception.")
    return fallback_grade

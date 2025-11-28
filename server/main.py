# ...existing code...
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import json
import hashlib
from typing import Any, Dict, Optional
from fastapi.encoders import jsonable_encoder

from server.aipipe_client import redact_secrets
from server.grader import grade_with_llm
from server.schemas import GradeResponse
from server.db import (
    init_database,
    get_student_results,
    get_question_results,
    update_grade_with_override,
    get_grades_needing_review
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup"""
    try:
        logger.info("Initializing database...")
        await init_database()
        yield
    finally:
        logger.info("Shutting down app.")


# Create FastAPI app
app = FastAPI(
    title="TDS LLM Grader API",
    description="Automated grading system with LLM backend and human-in-the-loop review",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "healthy", "service": "tds-llm-grader", "version": "1.0.0"}


def _safe_redact(obj: Any) -> str:
    """Return a redacted JSON string for logging (never include secrets)."""
    try:
        s = json.dumps(obj, default=str, ensure_ascii=False)
    except Exception:
        try:
            s = str(obj)
        except Exception:
            s = "<unserializable-payload>"
    try:
        return redact_secrets(s)
    except Exception:
        return s


# Metadata and non-content keys to NEVER use for question/answer
METADATA_KEYS = {
    "email", "id", "uuid", "token", "secret", 
    "meta", "auth", "headers", "identity", "user", "student_id",
    "model_hint", "model", "model_name", "timestamp", "created_at"
}

# Nested object keys to search inside
NESTED_CONTAINER_KEYS = {"payload", "data", "body", "input", "submission", "request", "content_wrapper"}

# Priority keys for content extraction
QUESTION_KEYS = {"question", "question_text", "prompt", "task", "q"}
ANSWER_KEYS = {"answer", "student_answer", "response", "output", "content", "text", "submission", "result"}
RUBRIC_KEYS = {"rubric", "grading_rubric", "criteria", "grading", "rubric_text"}


def _first_string_in_keys(d: Dict[str, Any], candidates: set) -> Optional[str]:
    """Extract first non-empty string from dict using candidate keys (priority order)."""
    if not isinstance(d, dict):
        return None
    for k in candidates:
        if k in d:
            v = d[k]
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def _search_nested_for_field(obj: Any, field_keys: set, depth: int = 2) -> Optional[str]:
    """
    Recursively search inside nested objects for a field matching field_keys.
    
    Strategy:
    1. Check direct keys in current dict (priority order)
    2. Recursively search inside NESTED_CONTAINER_KEYS
    3. Never extract from METADATA_KEYS
    
    Args:
        obj: Object to search (dict)
        field_keys: Set of acceptable key names
        depth: Maximum recursion depth to avoid infinite loops
    
    Returns:
        First matching string value or None
    """
    if depth <= 0 or not isinstance(obj, dict):
        return None
    
    # First, check direct keys in this dict (strict priority)
    result = _first_string_in_keys(obj, field_keys)
    if result:
        return result
    
    # Second, recursively search inside known nested containers
    for container_key in NESTED_CONTAINER_KEYS:
        if container_key in obj:
            nested = obj[container_key]
            if isinstance(nested, dict):
                result = _search_nested_for_field(nested, field_keys, depth - 1)
                if result:
                    return result
    
    return None


def _extract_grading_fields(payload: Dict[str, Any]) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Extract question, answer, rubric, and student_id from payload.
    
    Strategy:
    1. Search inside nested containers (payload, data, body, input, etc.) first
    2. Fall back to top-level if not found
    3. Use priority key sets (QUESTION_KEYS, ANSWER_KEYS, RUBRIC_KEYS)
    4. Never extract metadata keys (email, id, uuid, etc.) as question/answer
    5. Apply sensible defaults (rubric, student_id)
    
    Returns:
        Tuple of (question, answer, rubric, student_id) — may include None values
    """
    question = None
    answer = None
    rubric = None
    student_id = None
    
    # Step 1: Search nested containers first (depth 2)
    question = _search_nested_for_field(payload, QUESTION_KEYS, depth=2)
    answer = _search_nested_for_field(payload, ANSWER_KEYS, depth=2)
    rubric = _search_nested_for_field(payload, RUBRIC_KEYS, depth=2)
    
    # Step 2: If not found in nested, try top-level only
    if not question:
        question = _first_string_in_keys(payload, QUESTION_KEYS)
    if not answer:
        answer = _first_string_in_keys(payload, ANSWER_KEYS)
    if not rubric:
        rubric = _first_string_in_keys(payload, RUBRIC_KEYS)
    
    # Step 3: Extract student_id (never from question/answer fields)
    if "email" in payload and isinstance(payload["email"], str) and payload["email"].strip():
        student_id = payload["email"].strip().lower()
    elif "student_id" in payload and isinstance(payload["student_id"], str) and payload["student_id"].strip():
        student_id = payload["student_id"].strip()
    elif "student" in payload and isinstance(payload["student"], str) and payload["student"].strip():
        student_id = payload["student"].strip()
    else:
        student_id = "iitm_auto"
    
    # Step 4: Default rubric if not found
    if not rubric:
        rubric = "Grade based on correctness and clarity"
    
    return question, answer, rubric, student_id


@app.post("/grade")
async def grade_submission_freeform(request: Request):
    """
    Permissive /grade endpoint: accept any JSON payload (IITM orchestrator formats).
    Extract question, rubric, answer, student_id; call internal grader.
    
    NEW: Uses nested-first extraction logic. Never raises 400; always returns JSON.
    Logs payload with redaction. Never extracts metadata (email, id, uuid) as content.
    """
    try:
        payload = await request.json()
    except Exception:
        # Couldn't parse JSON body at all
        raw = (await request.body()).decode("utf-8", errors="replace")
        logger.warning("Received non-JSON /grade payload")
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields"}
        )

    # Safe logging (redact before logging)
    try:
        logger.info("Received /grade payload (redacted): %s", _safe_redact(payload))
    except Exception:
        logger.info("Received /grade payload (unable to log safely)")

    if not isinstance(payload, dict):
        logger.warning("Non-object JSON received at /grade")
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields"}
        )

    # Extract grading fields using improved nested-first logic
    question, answer, rubric, student_id = _extract_grading_fields(payload)

    # Validate that we have minimum required fields
    if not question or not answer:
        logger.warning("Could not extract required grading fields (question or answer missing)")
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields"}
        )

    # Generate deterministic question_id (hash of question)
    try:
        question_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()
    except Exception:
        try:
            question_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        except Exception:
            question_hash = hashlib.sha256(str(payload).encode("utf-8")).hexdigest()

    # Extract model_hint if present (try nested first, then top-level)
    model_hint = None
    for container_key in NESTED_CONTAINER_KEYS:
        if container_key in payload and isinstance(payload[container_key], dict):
            for k in ("model_hint", "model", "model_name"):
                if k in payload[container_key] and isinstance(payload[container_key][k], str):
                    model_hint = payload[container_key][k].strip()
                    if model_hint:
                        break
            if model_hint:
                break
    # Also check top-level
    if not model_hint:
        for k in ("model_hint", "model", "model_name"):
            if k in payload and isinstance(payload[k], str) and payload[k].strip():
                model_hint = payload[k].strip()
                break

    # Call internal grader
    try:
        grade_response: GradeResponse = await grade_with_llm(
            question=question,
            rubric=rubric,
            answer=answer,
            student_id=student_id,
            question_id=question_hash,
            model_hint=model_hint
        )

        # Serialize pydantic model to dict
        out = jsonable_encoder(grade_response)
        return JSONResponse(status_code=200, content=out)

    except Exception as e:
        # Never leak secrets or system prompt; redact before logging
        red = _safe_redact(str(e))
        logger.error("Error during grading (redacted): %s", red)
        # Return safe JSON (never 500/400; always valid JSON response)
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields"}
        )


@app.post("/override")
async def override_grade(request):
    # ...existing override handler...
    raise HTTPException(status_code=500, detail="Override endpoint implementation placeholder.")


@app.get("/results/{student_id}", response_model=Dict[str, Any])
async def get_student_grades(student_id: str):
    """
    Retrieve all grades for a student.

    Args:
        student_id: Student identifier

    Returns:
        StudentResultsResponse with all grades and totals
    """
    try:
        results = await get_student_results(student_id)
        return results
    except Exception as e:
        redacted = redact_secrets(str(e))
        logger.error("Error retrieving student results (redacted): %s", redacted)
        raise HTTPException(status_code=500, detail="Retrieval failed due to internal error.")


@app.get("/question/{question_id}", response_model=Dict[str, Any])
async def get_question_submissions(question_id: str):
    """
    Retrieve all submissions for a question.

    Args:
        question_id: Question identifier

    Returns:
        QuestionResultsResponse with statistics
    """
    try:
        results = await get_question_results(question_id)
        return results
    except Exception as e:
        redacted = redact_secrets(str(e))
        logger.error("Error retrieving question results (redacted): %s", redacted)
        raise HTTPException(status_code=500, detail="Retrieval failed due to internal error.")


@app.get("/review/pending")
async def get_pending_reviews():
    """
    Get all grades flagged for human review.

    Returns:
        List of grades needing review
    """
    try:
        grades = await get_grades_needing_review()
        return {"count": len(grades), "grades": grades}
    except Exception as e:
        redacted = redact_secrets(str(e))
        logger.error("Error retrieving pending reviews (redacted): %s", redacted)
        raise HTTPException(status_code=500, detail="Retrieval failed due to internal error.")
# ...existing code...
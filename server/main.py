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


def _first_string_in_keys(d: Dict[str, Any], candidates):
    for k in candidates:
        if k in d:
            v = d[k]
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def _first_string_value_anywhere(d: Dict[str, Any]) -> Optional[str]:
    # shallow scan for first string-ish value
    for v in d.values():
        if isinstance(v, str) and v.strip():
            return v.strip()
        # if nested dict, try one level deep
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, str) and vv.strip():
                    return vv.strip()
    return None


@app.post("/grade")
async def grade_submission_freeform(request: Request):
    """
    Permissive /grade endpoint: accept any JSON payload (IITM orchestrator formats).
    Extract question, rubric, answer, student_id; call internal grader.
    Never raises 400 for missing fields; always returns JSON. Logs payload with redaction.
    """
    try:
        payload = await request.json()
    except Exception:
        # Couldn't parse JSON body at all — capture raw bytes as string
        raw = (await request.body()).decode("utf-8", errors="replace")
        logger.warning("Received non-JSON /grade payload (redacted): %s", _safe_redact(raw))
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields", "received": raw}
        )

    # Safe logging
    try:
        logger.info("Received /grade payload (redacted): %s", _safe_redact(payload))
    except Exception:
        logger.info("Received /grade payload (unserializable)")

    if not isinstance(payload, dict):
        # If payload is not an object, wrap it and return error
        logger.warning("Non-object JSON received at /grade")
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields", "received": payload}
        )

    # 1) Extract question
    question = None
    question_candidates = ["question", "prompt", "q", "task", "question_text"]
    question = _first_string_in_keys(payload, question_candidates) or _first_string_value_anywhere(payload)

    # 2) Extract rubric (default fallback)
    rubric = None
    rubric_candidates = ["rubric", "criteria", "grading_rubric", "grading"]
    rubric = _first_string_in_keys(payload, rubric_candidates)
    if not rubric:
        rubric = "Grade based on correctness and clarity"

    # 3) Extract answer (direct keys or typical fields)
    answer = None
    answer_candidates = ["answer", "response", "output", "content", "text", "submission", "student_answer", "result"]
    answer = _first_string_in_keys(payload, answer_candidates)
    if not answer:
        # fallback: first top-level string value again (if used for question, avoid double use)
        # prefer keys that are not question
        for k, v in payload.items():
            if k.lower() in (qc.lower() for qc in question_candidates):
                continue
            if isinstance(v, str) and v.strip():
                answer = v.strip()
                break
        # one-level nested search
    if not answer:
        answer = _first_string_value_anywhere(payload)

    # 4) student_id: email preferred, else student_id or fallback
    student_id = None
    if "email" in payload and isinstance(payload["email"], str) and payload["email"].strip():
        student_id = payload["email"].strip().lower()
    elif "student_id" in payload and isinstance(payload["student_id"], str) and payload["student_id"].strip():
        student_id = payload["student_id"].strip()
    elif "student" in payload and isinstance(payload["student"], str) and payload["student"].strip():
        student_id = payload["student"].strip()
    else:
        student_id = "iitm_auto"

    # 5) question_id: deterministic hash of question if present, else hash of payload
    if question and isinstance(question, str):
        question_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()
    else:
        # fallback: hash whole payload
        try:
            question_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        except Exception:
            question_hash = hashlib.sha256(str(payload).encode("utf-8")).hexdigest()

    # 6) model_hint if present
    model_hint = None
    for k in ("model_hint", "model", "model_name"):
        if k in payload and isinstance(payload[k], str) and payload[k].strip():
            model_hint = payload[k].strip()
            break

    # Required extraction check: at minimum we need question and answer to grade automatically
    if not question or not answer:
        logger.warning("Could not extract required grading fields from payload (redacted): %s", _safe_redact(payload))
        return JSONResponse(
            status_code=200,
            content={"error": "Unable to extract grading fields", "received": payload}
        )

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

        # Ensure pydantic model -> dict for JSON serialization
        out = jsonable_encoder(grade_response)
        return JSONResponse(status_code=200, content=out)

    except Exception as e:
        # Never leak secrets or system prompt; redact before logging
        red = _safe_redact(str(e))
        logger.error("Error during grading (redacted): %s", red)
        # Return a safe, informative JSON payload (always JSON, never 500/400)
        return JSONResponse(
            status_code=200,
            content={
                "error": "Grading invocation failed",
                "detail": str(e),
                "received": payload
            }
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
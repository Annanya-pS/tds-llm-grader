"""
FastAPI application exposing grading endpoints
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from server.aipipe_client import redact_secrets

from server.schemas import (
    GradeRequest,
    GradeResponse,
    OverrideRequest,
    StudentResultsResponse,
    QuestionResultsResponse
)
from server.grader import grade_with_llm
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
    logger.info("Initializing application...")
    await init_database()
    logger.info("Application ready")
    yield
    logger.info("Shutting down...")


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
    return {
        "status": "healthy",
        "service": "TDS LLM Grader",
        "version": "1.0.0"
    }


@app.post("/grade", response_model=GradeResponse)
async def grade_submission(request: GradeRequest):
    """
    Grade a student submission.

    Args:
        request: GradeRequest with question, rubric, and answer

    Returns:
        GradeResponse with score, feedback, and metadata
    """
    try:
        logger.info(f"Grading request: student={request.student_id}, question={request.question_id}")

        grade_response = await grade_with_llm(
            question=request.question,
            rubric=request.rubric,
            answer=request.answer,
            student_id=request.student_id,
            question_id=request.question_id,
            model_hint=request.model_hint
        )

        return grade_response

    except Exception as e:
        redacted = redact_secrets(str(e))
        logger.error("Error grading submission (redacted): %s", redacted)
        raise HTTPException(status_code=500, detail="Grading failed due to internal error.")


@app.post("/override")
async def override_grade(request: OverrideRequest):
    """
    Override an LLM-generated grade with instructor's manual score.

    Args:
        request: OverrideRequest with new score and reason

    Returns:
        Success message
    """
    try:
        logger.info(f"Override request: student={request.student_id}, question={request.question_id}")

        success = await update_grade_with_override(
            student_id=request.student_id,
            question_id=request.question_id,
            new_score=request.new_score,
            override_reason=request.override_reason,
            instructor_id=request.instructor_id
        )

        if not success:
            raise HTTPException(status_code=404, detail="Grade not found")

        return {
            "status": "success",
            "message": f"Grade overridden to {request.new_score}"
        }

    except HTTPException:
        raise
    except Exception as e:
        redacted = redact_secrets(str(e))
        logger.error("Error overriding grade (redacted): %s", redacted)
        raise HTTPException(status_code=500, detail="Override failed due to internal error.")


@app.get("/results/{student_id}", response_model=StudentResultsResponse)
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


@app.get("/question/{question_id}", response_model=QuestionResultsResponse)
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


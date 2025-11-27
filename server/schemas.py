"""
Pydantic schemas for request/response validation
"""

from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Dict, Optional
from datetime import datetime
from datetime import timezone


class GradeRequest(BaseModel):
    """Request schema for grading a submission"""

    model_config = ConfigDict(protected_namespaces=())

    student_id: str = Field(..., description="Unique identifier for the student")
    question_id: str = Field(..., description="Unique identifier for the question")
    question: str = Field(..., description="The question text")
    rubric: str = Field(..., description="Grading rubric criteria")
    answer: str = Field(..., description="Student's answer to grade")
    model_hint: Optional[str] = Field(None, description="Preferred LLM model")

    @field_validator("question", "rubric", "answer")
    @classmethod
    def not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v


class GradeResponse(BaseModel):
    """Response schema for a graded submission"""

    model_config = ConfigDict(protected_namespaces=())

    score: float = Field(..., description="Points awarded", ge=0)
    max_score: float = Field(..., description="Maximum possible points", ge=0)
    breakdown: Dict[str, float] = Field(
        ...,
        description="Points breakdown by criterion"
    )
    feedback: str = Field(..., description="Constructive feedback for student")
    confidence: float = Field(
        ...,
        description="Grader confidence (0.0-1.0)",
        ge=0.0,
        le=1.0
    )
    rationale: str = Field(
        ...,
        description="Internal reasoning for the grade (for instructor review)"
    )
    model_hint: Optional[str] = Field(
        None,
        description="Model used for grading"
    )
    prompt_hash: str = Field(
        ...,
        description="Hash of the prompt for reproducibility"
    )
    needs_human_review: bool = Field(
        default=False,
        description="Flag indicating manual review needed"
    )
    
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When the grade was generated"
    )

    @field_validator("score")
    @classmethod
    def score_validation(cls, v, info):
        # Access other field values through info.data
        if "max_score" in info.data and v > info.data["max_score"]:
            raise ValueError("Score cannot exceed max_score")
        return v


class OverrideRequest(BaseModel):
    """Request to override an LLM-generated grade"""

    student_id: str = Field(..., description="Student identifier")
    question_id: str = Field(..., description="Question identifier")
    new_score: float = Field(..., description="New score", ge=0)
    override_reason: str = Field(..., description="Reason for override")
    instructor_id: str = Field(..., description="Instructor making the override")


class StudentResultsResponse(BaseModel):
    """Response containing all grades for a student"""

    student_id: str
    grades: list[GradeResponse]
    total_score: float
    total_max_score: float


class QuestionResultsResponse(BaseModel):
    """Response containing all submissions for a question"""

    model_config = ConfigDict(protected_namespaces=())

    question_id: str
    submissions: list[GradeResponse]
    average_score: float
    median_score: float
    needs_review_count: int
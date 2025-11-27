"""
SQLite database operations for storing grades and audit logs
"""

import aiosqlite
import json
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from server.schemas import GradeResponse, StudentResultsResponse, QuestionResultsResponse

logger = logging.getLogger(__name__)

# Database path from config
import os
DATABASE_PATH = os.getenv("DATABASE_PATH", "./grader.db")


async def init_database():
    """
    Initialize database schema.
    Creates tables if they don't exist.
    """
    async with aiosqlite.connect(DATABASE_PATH) as db:
        # Grades table - stores all grading results
        await db.execute("""
            CREATE TABLE IF NOT EXISTS grades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                question TEXT NOT NULL,
                rubric TEXT NOT NULL,
                answer TEXT NOT NULL,
                score REAL NOT NULL,
                max_score REAL NOT NULL,
                breakdown TEXT NOT NULL,  -- JSON string
                feedback TEXT NOT NULL,
                confidence REAL NOT NULL,
                rationale TEXT NOT NULL,
                model_hint TEXT,
                prompt_hash TEXT NOT NULL,
                needs_human_review BOOLEAN DEFAULT 0,
                raw_response TEXT,  -- Raw LLM response for debugging
                parsed_json TEXT,  -- Successfully parsed JSON
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(student_id, question_id, prompt_hash)
            )
        """)

        # Overrides table - stores instructor overrides
        await db.execute("""
            CREATE TABLE IF NOT EXISTS overrides (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                grade_id INTEGER NOT NULL,
                original_score REAL NOT NULL,
                new_score REAL NOT NULL,
                override_reason TEXT NOT NULL,
                instructor_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (grade_id) REFERENCES grades(id)
            )
        """)

        # Indexes for common queries
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_student_id ON grades(student_id)
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_question_id ON grades(question_id)
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_needs_review ON grades(needs_human_review)
        """)

        await db.commit()
        logger.info("Database initialized successfully")


async def insert_grade_record(
    student_id: str,
    question_id: str,
    question: str,
    rubric: str,
    answer: str,
    raw_response: str,
    parsed_json: Dict[str, Any],
    grade_response: GradeResponse
) -> int:
    """
    Insert a grade record into the database.

    Args:
        student_id: Student identifier
        question_id: Question identifier
        question: Question text
        rubric: Rubric text
        answer: Student answer
        raw_response: Raw LLM response
        parsed_json: Parsed JSON dict
        grade_response: Validated GradeResponse object

    Returns:
        ID of inserted record
    """
    async with aiosqlite.connect(DATABASE_PATH) as db:
        timestamp_str = grade_response.timestamp.isoformat() if hasattr(grade_response.timestamp, 'isoformat') else str(grade_response.timestamp)
        cursor = await db.execute("""
            INSERT OR REPLACE INTO grades (
                student_id, question_id, question, rubric, answer,
                score, max_score, breakdown, feedback, confidence,
                rationale, model_hint, prompt_hash, needs_human_review,
                raw_response, parsed_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            question_id,
            question,
            rubric,
            answer,
            grade_response.score,
            grade_response.max_score,
            json.dumps(grade_response.breakdown),
            grade_response.feedback,
            grade_response.confidence,
            grade_response.rationale,
            grade_response.model_hint,
            grade_response.prompt_hash,
            grade_response.needs_human_review,
            raw_response,
            json.dumps(parsed_json),
            timestamp_str  
        ))
        await db.commit()
        return cursor.lastrowid


async def get_student_results(student_id: str) -> StudentResultsResponse:
    """
    Retrieve all grades for a student.

    Args:
        student_id: Student identifier

    Returns:
        StudentResultsResponse with all grades
    """
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("""
            SELECT * FROM grades WHERE student_id = ? ORDER BY created_at DESC
        """, (student_id,))
        rows = await cursor.fetchall()

        grades = []
        total_score = 0.0
        total_max_score = 0.0

        for row in rows:
            grade = GradeResponse(
                score=row["score"],
                max_score=row["max_score"],
                breakdown=json.loads(row["breakdown"]),
                feedback=row["feedback"],
                confidence=row["confidence"],
                rationale=row["rationale"],
                model_hint=row["model_hint"],
                prompt_hash=row["prompt_hash"],
                needs_human_review=bool(row["needs_human_review"]),
                timestamp=datetime.fromisoformat(row["created_at"])
            )
            grades.append(grade)
            total_score += row["score"]
            total_max_score += row["max_score"]

        return StudentResultsResponse(
            student_id=student_id,
            grades=grades,
            total_score=total_score,
            total_max_score=total_max_score
        )


async def get_question_results(question_id: str) -> QuestionResultsResponse:
    """
    Retrieve all submissions for a question.

    Args:
        question_id: Question identifier

    Returns:
        QuestionResultsResponse with statistics
    """
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("""
            SELECT * FROM grades WHERE question_id = ? ORDER BY created_at DESC
        """, (question_id,))
        rows = await cursor.fetchall()

        submissions = []
        scores = []
        needs_review_count = 0

        for row in rows:
            grade = GradeResponse(
                score=row["score"],
                max_score=row["max_score"],
                breakdown=json.loads(row["breakdown"]),
                feedback=row["feedback"],
                confidence=row["confidence"],
                rationale=row["rationale"],
                model_hint=row["model_hint"],
                prompt_hash=row["prompt_hash"],
                needs_human_review=bool(row["needs_human_review"]),
                timestamp=datetime.fromisoformat(row["created_at"])
            )
            submissions.append(grade)
            scores.append(row["score"])
            if row["needs_human_review"]:
                needs_review_count += 1

        # Calculate statistics
        average_score = sum(scores) / len(scores) if scores else 0.0
        median_score = sorted(scores)[len(scores) // 2] if scores else 0.0

        return QuestionResultsResponse(
            question_id=question_id,
            submissions=submissions,
            average_score=average_score,
            median_score=median_score,
            needs_review_count=needs_review_count
        )


async def update_grade_with_override(
    student_id: str,
    question_id: str,
    new_score: float,
    override_reason: str,
    instructor_id: str
) -> bool:
    """
    Override a grade with instructor's manual score.

    Args:
        student_id: Student identifier
        question_id: Question identifier
        new_score: New score to apply
        override_reason: Reason for override
        instructor_id: Instructor making the change

    Returns:
        True if successful, False otherwise
    """
    async with aiosqlite.connect(DATABASE_PATH) as db:
        # Get the original grade
        cursor = await db.execute("""
            SELECT id, score FROM grades 
            WHERE student_id = ? AND question_id = ?
            ORDER BY created_at DESC LIMIT 1
        """, (student_id, question_id))
        row = await cursor.fetchone()

        if not row:
            logger.error(f"No grade found for student={student_id}, question={question_id}")
            return False

        grade_id, original_score = row

        # Insert override record
        await db.execute("""
            INSERT INTO overrides (
                grade_id, original_score, new_score, override_reason, instructor_id
            ) VALUES (?, ?, ?, ?, ?)
        """, (grade_id, original_score, new_score, override_reason, instructor_id))

        # Update the grade
        await db.execute("""
            UPDATE grades SET score = ?, needs_human_review = 0
            WHERE id = ?
        """, (new_score, grade_id))

        await db.commit()
        logger.info(f"Grade overridden: grade_id={grade_id}, {original_score} -> {new_score}")
        return True


async def get_grades_needing_review() -> List[Dict[str, Any]]:
    """
    Retrieve all grades flagged for human review.

    Returns:
        List of grade records needing review
    """
    async with aiosqlite.connect(DATABASE_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("""
            SELECT * FROM grades 
            WHERE needs_human_review = 1
            ORDER BY created_at DESC
        """)
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

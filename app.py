"""
Gradio UI for TDS LLM Grader
Provides student and instructor interfaces
"""

import os
import gradio as gr
import httpx
import asyncio
import json
from datetime import datetime

# Get API key from environment
# IMPORTANT: Set this in Hugging Face Space secrets!
AIPIPE_API_KEY = os.environ.get("AIPIPE_API_KEY", "")

if not AIPIPE_API_KEY:
    print("WARNING: AIPIPE_API_KEY not set! Set it in HF Space settings under 'Repository secrets'")

# FastAPI backend URL (running in same process)
API_BASE_URL = "http://localhost:8000"

# Start FastAPI server in background
import uvicorn
import threading
from server.main import app as fastapi_app


def start_fastapi():
    """Run FastAPI server in background thread"""
    uvicorn.run(fastapi_app, host="0.0.0.0", port=8000, log_level="info")


# Start FastAPI in background
api_thread = threading.Thread(target=start_fastapi, daemon=True)
api_thread.start()

# Wait for API to be ready
import time
time.sleep(2)


async def submit_for_grading(student_id, question_id, question, rubric, answer, model_hint):
    """
    Submit an answer for grading via API.
    """
    if not all([student_id, question_id, question, rubric, answer]):
        return "Error: All fields are required"

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{API_BASE_URL}/grade",
                json={
                    "student_id": student_id,
                    "question_id": question_id,
                    "question": question,
                    "rubric": rubric,
                    "answer": answer,
                    "model_hint": model_hint or None
                }
            )
            response.raise_for_status()
            result = response.json()

            # Format response for display
            output = f"""
## Grading Results

**Score:** {result['score']}/{result['max_score']}

**Breakdown:**
{json.dumps(result['breakdown'], indent=2)}

**Feedback:**
{result['feedback']}

**Confidence:** {result['confidence']:.2%}

**Model Used:** {result.get('model_hint', 'Unknown')}

**Timestamp:** {result['timestamp']}

{'⚠️ **Flagged for Human Review**' if result.get('needs_human_review') else ''}
            """
            return output

    except httpx.HTTPError as e:
        return f"Error: API request failed - {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


async def get_student_history(student_id):
    """
    Retrieve grading history for a student.
    """
    if not student_id:
        return "Error: Student ID required"

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{API_BASE_URL}/results/{student_id}")
            response.raise_for_status()
            result = response.json()

            output = f"""
## Student Results: {student_id}

**Total Score:** {result['total_score']:.1f}/{result['total_max_score']:.1f}

### Individual Grades:
"""
            for grade in result['grades']:
                output += f"""
---
**Question:** (ID: {grade.get('question_id', 'N/A')})
**Score:** {grade['score']}/{grade['max_score']}
**Feedback:** {grade['feedback']}
**Date:** {grade['timestamp']}
"""
            return output

    except httpx.HTTPError as e:
        return f"Error: API request failed - {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


async def override_grade_action(student_id, question_id, new_score, reason, instructor_id):
    """
    Override a grade as an instructor.
    """
    if not all([student_id, question_id, new_score, reason, instructor_id]):
        return "Error: All fields are required"

    try:
        new_score = float(new_score)
    except ValueError:
        return "Error: New score must be a number"

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{API_BASE_URL}/override",
                json={
                    "student_id": student_id,
                    "question_id": question_id,
                    "new_score": new_score,
                    "override_reason": reason,
                    "instructor_id": instructor_id
                }
            )
            response.raise_for_status()
            result = response.json()

            return f"✅ {result['message']}"

    except httpx.HTTPError as e:
        return f"Error: API request failed - {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


async def get_pending_reviews():
    """
    Get all submissions needing human review.
    """
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{API_BASE_URL}/review/pending")
            response.raise_for_status()
            result = response.json()

            output = f"## Pending Reviews: {result['count']} submission(s)\n\n"

            for grade in result['grades']:
                output += f"""
---
**Student ID:** {grade['student_id']}
**Question ID:** {grade['question_id']}
**Score:** {grade['score']}/{grade['max_score']}
**Rationale:** {grade['rationale']}
**Date:** {grade['created_at']}

"""
            return output if result['count'] > 0 else "No submissions needing review"

    except httpx.HTTPError as e:
        return f"Error: API request failed - {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


# Build Gradio Interface
with gr.Blocks(title="TDS LLM Grader", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎓 TDS LLM Grader
    
    Automated grading system with LLM-powered assessment and human-in-the-loop review.
    
    ⚠️ **Important:** Make sure `AIPIPE_API_KEY` is set in your environment or HF Space secrets!
    """)

    with gr.Tabs():
        # Student Tab
        with gr.Tab("Student Submission"):
            gr.Markdown("### Submit Your Answer for Grading")

            with gr.Row():
                student_id_input = gr.Textbox(label="Student ID", placeholder="e.g., student123")
                question_id_input = gr.Textbox(label="Question ID", placeholder="e.g., q1")

            question_input = gr.Textbox(
                label="Question",
                placeholder="Enter the question text",
                lines=3
            )
            rubric_input = gr.Textbox(
                label="Rubric",
                placeholder="Enter grading rubric (e.g., 'Correctness: 2pts, Clarity: 1pt')",
                lines=3
            )
            answer_input = gr.Textbox(
                label="Your Answer",
                placeholder="Enter your answer here",
                lines=5
            )
            model_input = gr.Textbox(
                label="Model Hint (optional)",
                placeholder="e.g., gpt-4o, claude-3-5-sonnet"
            )

            submit_btn = gr.Button("Submit for Grading", variant="primary")
            grade_output = gr.Markdown()

            submit_btn.click(
                fn=lambda *args: asyncio.run(submit_for_grading(*args)),
                inputs=[student_id_input, question_id_input, question_input, rubric_input, answer_input, model_input],
                outputs=grade_output
            )

            gr.Markdown("---")
            gr.Markdown("### View Your Grading History")

            history_student_id = gr.Textbox(label="Student ID", placeholder="e.g., student123")
            history_btn = gr.Button("Get History")
            history_output = gr.Markdown()

            history_btn.click(
                fn=lambda sid: asyncio.run(get_student_history(sid)),
                inputs=history_student_id,
                outputs=history_output
            )

        # Instructor Tab
        with gr.Tab("Instructor Panel"):
            gr.Markdown("### Override a Grade")

            with gr.Row():
                override_student_id = gr.Textbox(label="Student ID")
                override_question_id = gr.Textbox(label="Question ID")

            override_score = gr.Number(label="New Score")
            override_reason = gr.Textbox(label="Reason for Override", lines=3)
            instructor_id = gr.Textbox(label="Your Instructor ID")

            override_btn = gr.Button("Override Grade", variant="primary")
            override_output = gr.Markdown()

            override_btn.click(
                fn=lambda *args: asyncio.run(override_grade_action(*args)),
                inputs=[override_student_id, override_question_id, override_score, override_reason, instructor_id],
                outputs=override_output
            )

            gr.Markdown("---")
            gr.Markdown("### Submissions Needing Review")

            review_btn = gr.Button("Load Pending Reviews")
            review_output = gr.Markdown()

            review_btn.click(
                fn=lambda: asyncio.run(get_pending_reviews()),
                outputs=review_output
            )

    gr.Markdown("""
    ---
    **Security Note:** This system uses LLM-based grading with fallback mechanisms and human review flags for uncertain cases.
    """)

# Launch Gradio
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

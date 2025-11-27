import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

import sys
sys.path.append(".")

from server.grader import grade_with_llm
from server.db import init_database

async def test():
    await init_database()
    
    result = await grade_with_llm(
        question="What is 2+2?",
        rubric="Correct answer: 1 point",
        answer="4",
        student_id="test_student",
        question_id="test_q1"
    )
    
    print(f"\n✅ SUCCESS!")
    print(f"Score: {result.score}/{result.max_score}")
    print(f"Feedback: {result.feedback}")
    print(f"Confidence: {result.confidence}")
    print(f"Model: {result.model_hint}")

if __name__ == "__main__":
    asyncio.run(test())
"""
Evaluation script for LLM grader

Computes metrics:
- MAE (Mean Absolute Error)
- Accuracy within ±1 point
- ECE (Expected Calibration Error)
"""

import asyncio
import json
import numpy as np
from datetime import datetime
from pathlib import Path
import sys
import os
import traceback

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from server.grader import grade_with_llm
from server.db import init_database


async def run_evaluation(data_file: str = "eval/sample_data.json"):
    """
    Run evaluation on sample data and compute metrics.

    Args:
        data_file: Path to JSON file with evaluation data

    Returns:
        Dictionary with evaluation results
    """
    print("🔬 Starting LLM Grader Evaluation\n")

    # Initialize database
    await init_database()

    # Load evaluation data
    with open(data_file, "r") as f:
        eval_data = json.load(f)

    print(f"Loaded {len(eval_data)} evaluation samples\n")

    # Run grading on all samples
    results = []
    failed = 0
    for i, sample in enumerate(eval_data, 1):
        print(f"[{i}/{len(eval_data)}] Grading sample {sample['student_id']}...", end=" ")

        try:
            grade_response = await grade_with_llm(
                question=sample["question"],
                rubric=sample["rubric"],
                answer=sample["answer"],
                student_id=sample["student_id"],
                question_id=sample["question_id"]
            )

            results.append({
                "student_id": sample["student_id"],
                "question_id": sample["question_id"],
                "predicted_score": grade_response.score,
                "ground_truth_score": sample["ground_truth_score"],
                "max_score": sample["max_score"],
                "confidence": grade_response.confidence,
                "needs_review": grade_response.needs_human_review,
                "model": grade_response.model_hint
            })

            print(f"✓ Predicted: {grade_response.score}, Ground Truth: {sample['ground_truth_score']}")

        except Exception as e:
            failed += 1
            print(f"✗ ERROR: {str(e)}")
            print(f"  Traceback: {traceback.format_exc()}")
            continue
            # Continue with other samples

    if not results:
        print("\n❌ No successful gradings. Cannot compute metrics.")
        return None

    print("\n" + "="*60)
    print("📊 Computing Metrics\n")

    # Extract scores
    predicted = np.array([r["predicted_score"] for r in results])
    ground_truth = np.array([r["ground_truth_score"] for r in results])
    confidences = np.array([r["confidence"] for r in results])

    # Compute MAE (Mean Absolute Error)
    mae = np.mean(np.abs(predicted - ground_truth))
    print(f"Mean Absolute Error (MAE): {mae:.3f}")

    # Compute accuracy within ±1 point
    within_one = np.mean(np.abs(predicted - ground_truth) <= 1.0) * 100
    print(f"Accuracy within ±1 point: {within_one:.1f}%")

    # Compute exact accuracy
    exact_accuracy = np.mean(np.isclose(predicted, ground_truth, atol=1e-6)) * 100
    print(f"Exact accuracy: {exact_accuracy:.1f}%")

    # Compute ECE (Expected Calibration Error)
    ece = compute_ece(predicted, ground_truth, confidences)
    print(f"Expected Calibration Error (ECE): {ece:.3f}")

    # Additional statistics
    print(f"\nAverage confidence: {np.mean(confidences):.3f}")
    print(f"Samples needing review: {sum(r['needs_review'] for r in results)}/{len(results)}")

    # Per-question breakdown
    print("\n" + "="*60)
    print("📋 Per-Question Breakdown\n")

    questions = {}
    for r in results:
        qid = r["question_id"]
        if qid not in questions:
            questions[qid] = {"predicted": [], "ground_truth": []}
        questions[qid]["predicted"].append(r["predicted_score"])
        questions[qid]["ground_truth"].append(r["ground_truth_score"])

    for qid, scores in questions.items():
        q_mae = np.mean(np.abs(np.array(scores["predicted"]) - np.array(scores["ground_truth"])))
        print(f"{qid}: MAE = {q_mae:.3f}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"eval/report_{timestamp}.json"

    report = {
        "timestamp": timestamp,
        "num_samples": len(results),
        "num_failed_samples": failed,
        "metrics": {
            "mae": float(mae),
            "accuracy_within_1": float(within_one),
            "exact_accuracy": float(exact_accuracy),
            "ece": float(ece),
            "avg_confidence": float(np.mean(confidences))
        },
        "per_question": {
            qid: {
                "mae": float(np.mean(np.abs(np.array(scores["predicted"]) - np.array(scores["ground_truth"])))),
                "count": len(scores["predicted"])
            }
            for qid, scores in questions.items()
        },
        "detailed_results": results
    }

    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Evaluation complete! Report saved to {output_file}")

    return report

def compute_ece(predicted, ground_truth, confidences, n_bins=10):
    """
    Compute Expected Calibration Error (ECE).
    """
    errors = np.abs(predicted - ground_truth)
    accuracy = (errors <= 0.5).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            avg_accuracy_in_bin = np.mean(accuracy[in_bin])
            ece += prop_in_bin * np.abs(avg_confidence_in_bin - avg_accuracy_in_bin)

    return ece


if __name__ == "__main__":
    import logging
    
    # Set logging to INFO to see what's happening
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Check for API key
    if not os.getenv("AIPIPE_API_KEY"):
        print("⚠️  WARNING: AIPIPE_API_KEY not set!")
        print("Set it in your environment: export AIPIPE_API_KEY='your-key'\n")

    # Run evaluation
    asyncio.run(run_evaluation())
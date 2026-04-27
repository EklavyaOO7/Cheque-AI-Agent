"""
Performance Metrics for Cheque OCR Agent
Scale: 1 — 10,000
Run: python metrics.py
"""

import json
import time
import os

METRICS_FILE = "metrics_report.json"


def evaluate_field_accuracy(extracted: dict, ground_truth: dict) -> dict:
    """Compare extracted fields against ground truth."""
    scores = {}
    for key in ground_truth:
        expected = str(ground_truth[key]).strip().lower()
        actual = str(extracted.get(key, "")).strip().lower()
        if not expected:
            scores[key] = 1.0  # empty expected = skip
        elif expected == actual:
            scores[key] = 1.0
        elif expected in actual or actual in expected:
            scores[key] = 0.7  # partial match
        else:
            scores[key] = 0.0
    return scores


def compute_agent_score(test_results: list) -> dict:
    """
    Scoring methodology (1–10,000 scale):

    Components (weighted):
    1. Field Extraction Accuracy  — 40% (max 4000 pts)
       Per-field exact/partial match against ground truth
    2. Amount Validation Rate     — 15% (max 1500 pts)
       % of cheques where amount_words matches amount_digits
    3. Document Classification    — 15% (max 1500 pts)
       Correct cheque type detection rate
    4. Pipeline Success Rate      — 15% (max 1500 pts)
       % of requests that complete without error
    5. Response Time              — 10% (max 1000 pts)
       Avg processing time (< 5s = full marks, > 30s = 0)
    6. Confidence Calibration     — 5%  (max 500 pts)
       How well confidence score predicts actual accuracy

    Total: 10,000
    """
    if not test_results:
        return {"total_score": 0, "breakdown": {}, "methodology": "No test data"}

    n = len(test_results)

    # 1. Field accuracy
    all_field_scores = []
    for t in test_results:
        if t.get("ground_truth") and t.get("extracted"):
            fs = evaluate_field_accuracy(t["extracted"], t["ground_truth"])
            all_field_scores.append(sum(fs.values()) / max(len(fs), 1))
    field_acc = (sum(all_field_scores) / max(len(all_field_scores), 1)) if all_field_scores else 0
    field_pts = int(field_acc * 4000)

    # 2. Amount validation
    amt_valid = sum(1 for t in test_results if t.get("extracted", {}).get("amount_validation"))
    amt_pts = int((amt_valid / n) * 1500)

    # 3. Classification accuracy
    class_correct = sum(1 for t in test_results if t.get("expected_type") == t.get("extracted", {}).get("cheque_type"))
    class_pts = int((class_correct / n) * 1500)

    # 4. Success rate
    successes = sum(1 for t in test_results if "error" not in t.get("extracted", {}))
    success_pts = int((successes / n) * 1500)

    # 5. Response time
    times = [t.get("time_seconds", 30) for t in test_results]
    avg_time = sum(times) / len(times)
    time_score = max(0, min(1, (30 - avg_time) / 25))  # 5s=1.0, 30s=0.0
    time_pts = int(time_score * 1000)

    # 6. Confidence calibration
    cal_diffs = []
    for t in test_results:
        conf = t.get("extracted", {}).get("confidence", 0)
        if t.get("ground_truth") and t.get("extracted"):
            fs = evaluate_field_accuracy(t["extracted"], t["ground_truth"])
            actual_acc = sum(fs.values()) / max(len(fs), 1)
            cal_diffs.append(abs(conf - actual_acc))
    cal_score = 1 - (sum(cal_diffs) / max(len(cal_diffs), 1)) if cal_diffs else 0.5
    cal_pts = int(max(0, cal_score) * 500)

    total = field_pts + amt_pts + class_pts + success_pts + time_pts + cal_pts

    return {
        "total_score": total,
        "max_possible": 10000,
        "breakdown": {
            "field_extraction_accuracy": {"points": field_pts, "max": 4000, "rate": round(field_acc, 4)},
            "amount_validation": {"points": amt_pts, "max": 1500, "rate": round(amt_valid / n, 4)},
            "classification_accuracy": {"points": class_pts, "max": 1500, "rate": round(class_correct / n, 4)},
            "pipeline_success_rate": {"points": success_pts, "max": 1500, "rate": round(successes / n, 4)},
            "response_time": {"points": time_pts, "max": 1000, "avg_seconds": round(avg_time, 2)},
            "confidence_calibration": {"points": cal_pts, "max": 500, "score": round(cal_score, 4)},
        },
        "test_count": n,
        "methodology": (
            "Score = (field_accuracy * 4000) + (amount_validation_rate * 1500) + "
            "(classification_rate * 1500) + (success_rate * 1500) + "
            "(time_score * 1000) + (confidence_calibration * 500). "
            "Field accuracy: exact=1.0, partial=0.7, miss=0.0. "
            "Time: <5s=full, >30s=zero, linear between."
        )
    }


# ============ EXAMPLE TEST DATA (replace with real test runs) ============
SAMPLE_TEST_RESULTS = [
    {
        "expected_type": "indian",
        "ground_truth": {
            "Bank_name": "State Bank of India",
            "payee_name": "John Doe",
            "ifsc_code": "SBIN0001234",
            "date": "15-02-2024",
            "amount_words": "fifty thousand rupees",
            "amount_digits": "50000",
        },
        "extracted": {
            "cheque_type": "indian",
            "Bank_name": "State Bank of India",
            "payee_name": "John Doe",
            "ifsc_code": "SBIN0001234",
            "date": "15-02-2024",
            "amount_words": "fifty thousand rupees",
            "amount_digits": "50000",
            "amount_validation": True,
            "confidence": 0.85,
        },
        "time_seconds": 8.5,
    },
    {
        "expected_type": "uk",
        "ground_truth": {
            "bank_name": "HSBC",
            "payee_name": "Jane Smith",
            "date": "10-03-2024",
            "amount_words": "two hundred pounds",
            "amount_digits": "200.00",
            "sort_code": "40-12-34",
            "account_number": "12345678",
        },
        "extracted": {
            "cheque_type": "uk",
            "bank_name": "HSBC",
            "payee_name": "Jane Smith",
            "date": "10-03-2024",
            "amount_words": "two hundred pounds",
            "amount_digits": "200.00",
            "sort_code": "40-12-34",
            "account_number": "12345678",
            "amount_validation": True,
            "confidence": 0.9,
        },
        "time_seconds": 6.2,
    },
]


if __name__ == "__main__":
    print("=" * 50)
    print("CHEQUE OCR AGENT — PERFORMANCE METRICS")
    print("=" * 50)

    report = compute_agent_score(SAMPLE_TEST_RESULTS)

    print(f"\nTotal Score: {report['total_score']} / {report['max_possible']}")
    print(f"Tests Run: {report['test_count']}")
    print("\nBreakdown:")
    for k, v in report["breakdown"].items():
        print(f"  {k}: {v['points']}/{v['max']}")
    print(f"\nMethodology: {report['methodology']}")

    with open(METRICS_FILE, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {METRICS_FILE}")

"""
Cheque OCR Agent — Autonomous reasoning layer that:
1. Classifies cheque type (Indian/UK) from image features
2. Routes to the correct pipeline
3. Validates results with confidence scoring
4. Retries on low-confidence extractions
"""

import cv2
import numpy as np
import time
import json
import requests
from config import OLLAMA_URL, OCR_MODEL
from logger import get_logger

logger = get_logger("CHEQUE_AGENT")


def _encode_thumbnail(img, max_dim=512):
    h, w = img.shape[:2]
    scale = min(max_dim / w, max_dim / h, 1.0)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 70])
    import base64
    return base64.b64encode(buf).decode()


def classify_cheque_type(image_bgr: np.ndarray) -> dict:
    """Use LLM vision to classify cheque as indian or uk."""
    logger.info("Agent: classifying cheque type")
    t0 = time.time()
    b64 = _encode_thumbnail(image_bgr)

    prompt = """Look at this cheque image. Classify it as either "indian" or "uk".
Indian cheques have: Rupees, IFSC code, MICR band, Indian bank names (SBI, HDFC, ICICI, etc.)
UK cheques have: Pounds/Sterling, Sort Code, UK bank names (HSBC, Barclays, NatWest, Lloyds, etc.)

Respond with ONLY one word: indian or uk"""

    try:
        r = requests.post(OLLAMA_URL, json={
            "model": OCR_MODEL,
            "prompt": prompt,
            "images": [b64],
            "stream": False
        })
        r.raise_for_status()
        raw = r.json().get("response", "").strip().lower()
        cheque_type = "indian" if "indian" in raw else "uk" if "uk" in raw else "unknown"
        elapsed = time.time() - t0
        logger.info(f"Agent: classified as '{cheque_type}' in {elapsed:.2f}s (raw: '{raw}')")
        return {"type": cheque_type, "raw_response": raw, "time": elapsed}
    except Exception as e:
        logger.error(f"Agent: classification failed: {e}")
        return {"type": "unknown", "raw_response": str(e), "time": time.time() - t0}


def compute_confidence(result: dict) -> float:
    """Score extraction confidence 0.0–1.0 based on field completeness."""
    all_fields = [k for k in result if k not in ("error", "request_id", "status", "processing_time", "cheque_type", "amount_validation")]
    filled = sum(1 for k in all_fields if result.get(k))
    base = filled / max(len(all_fields), 1)
    if result.get("amount_validation"):
        base = min(base + 0.1, 1.0)
    if result.get("error"):
        base *= 0.5
    return round(base, 3)


def run_agent(
    front_img: np.ndarray,
    back_img_b64: str = None,
    cheque_type: str = None,
    max_retries: int = 1
) -> dict:
    """
    Autonomous agent that:
    - Auto-detects cheque type if not provided
    - Routes to correct pipeline
    - Scores confidence
    - Retries once on low confidence
    """
    agent_start = time.time()
    logger.info("=" * 60)
    logger.info("CHEQUE AGENT START")
    logger.info("=" * 60)

    reasoning_steps = []

    # Step 1: Classify
    if cheque_type and cheque_type in ("indian", "uk"):
        reasoning_steps.append(f"Cheque type provided by user: {cheque_type}")
    else:
        reasoning_steps.append("Cheque type not provided — running auto-classification")
        classification = classify_cheque_type(front_img)
        cheque_type = classification["type"]
        reasoning_steps.append(f"Classified as: {cheque_type} (raw: {classification['raw_response']})")

        if cheque_type == "unknown":
            reasoning_steps.append("Classification uncertain — defaulting to indian pipeline")
            cheque_type = "indian"

    # Step 2: Route to pipeline
    best_result = None
    for attempt in range(1, max_retries + 1):
        reasoning_steps.append(f"Attempt {attempt}: running {cheque_type} pipeline")
        try:
            if cheque_type == "indian":
                from INDIAN_CHEQUE_PROD import run_indian_cheque_pipeline, run_back_ocr, extract_back_details
                result = run_indian_cheque_pipeline(front_img)
                if back_img_b64:
                    reasoning_steps.append("Processing back image for account/mobile extraction")
                    try:
                        ocr_text = run_back_ocr(back_img_b64)
                        account_data = extract_back_details(ocr_text)
                        result["account_number"] = account_data.get("account_number")
                        result["mobile_number"] = account_data.get("mobile_number")
                    except Exception as e:
                        reasoning_steps.append(f"Back image processing failed: {e}")
                        result["account_number"] = None
                        result["mobile_number"] = None
            else:
                from UK_CHEQUE_PROD import run_uk_cheque_pipeline
                result = run_uk_cheque_pipeline(front_img)

            result["cheque_type"] = cheque_type
            confidence = compute_confidence(result)
            result["confidence"] = confidence
            reasoning_steps.append(f"Attempt {attempt} confidence: {confidence}")

            if best_result is None or confidence > best_result.get("confidence", 0):
                best_result = result

            if confidence >= 0.5:
                reasoning_steps.append("Confidence acceptable — stopping")
                break
            else:
                reasoning_steps.append("Low confidence — will retry" if attempt < max_retries else "Low confidence — no retries left")

        except Exception as e:
            reasoning_steps.append(f"Attempt {attempt} failed: {e}")
            logger.error(f"Agent pipeline attempt {attempt} failed: {e}")

    if best_result is None:
        best_result = {"error": "All pipeline attempts failed", "cheque_type": cheque_type, "confidence": 0.0}

    best_result["agent_reasoning"] = reasoning_steps
    best_result["agent_time"] = f"{time.time() - agent_start:.2f}s"

    logger.info(f"CHEQUE AGENT DONE | type={cheque_type} | confidence={best_result.get('confidence')} | {time.time()-agent_start:.2f}s")
    logger.info(f"Reasoning: {json.dumps(reasoning_steps)}")
    return best_result

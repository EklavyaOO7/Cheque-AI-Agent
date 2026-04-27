import requests
import base64
import re
import time
from .logger import get_logger
from config import OLLAMA_URL, OCR_MODEL

logger = get_logger("INDIAN_BACK")
MODEL = OCR_MODEL


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def run_ocr(image_base64):
    logger.info(f"Back OCR start (model={MODEL}, base64 len={len(image_base64)})")
    prompt = """
Extract all text from this image exactly as written.
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False
    }

    try:
        t0 = time.time()
        logger.debug(f"Sending back OCR request to {OLLAMA_URL}")
        response = requests.post(OLLAMA_URL, json=payload)
        elapsed = time.time() - t0
        response.raise_for_status()
        text = response.json()["response"]
        logger.info(f"Back OCR completed in {elapsed:.2f}s — {len(text)} chars extracted")
        logger.debug(f"Back OCR text: {text[:300]}{'...' if len(text)>300 else ''}")
        return text
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Back OCR connection failed (is Ollama running at {OLLAMA_URL}?): {e}")
        raise
    except Exception as e:
        logger.error(f"Back OCR request failed: {e}")
        raise


def extract_details(text):
    logger.info(f"Extracting account/mobile from back OCR ({len(text)} chars)")
    logger.debug(f"Back OCR input text: {text[:300]}{'...' if len(text)>300 else ''}")

    account_patterns = [
        r'(?:account\s*number|account\s*no|a/c\s*no|acc\s*no)\s*[:\-]?\s*(\d{6,18})'
    ]

    mobile_patterns = [
        r'(?:mobile\s*no|mob\s*no|phone\s*no|contact\s*no)\s*[:\-]?\s*([6-9]\d{9})'
    ]

    account_number = None
    mobile_number = None

    for p in account_patterns:
        match = re.search(p, text, re.IGNORECASE)
        if match:
            account_number = match.group(1)
            logger.debug(f"Account matched: pattern='{p}', value='{account_number}'")
            break
        else:
            logger.debug(f"Account pattern no match: '{p}'")

    for p in mobile_patterns:
        match = re.search(p, text, re.IGNORECASE)
        if match:
            mobile_number = match.group(1)
            logger.debug(f"Mobile matched: pattern='{p}', value='{mobile_number}'")
            break
        else:
            logger.debug(f"Mobile pattern no match: '{p}'")

    logger.info(f"Back extraction result: account={account_number}, mobile={mobile_number}")
    return {
        "account_number": account_number,
        "mobile_number": mobile_number
    }

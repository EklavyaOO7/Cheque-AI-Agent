# ========================= IMPORTS =========================
import os
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import json
import io
import re
import torch
import base64
import time
import numpy as np
from datetime import datetime

from PIL import Image
from word2number import w2n
from transformers import pipeline
import requests
from .logger import get_logger
from config import OLLAMA_URL, STRUCT_MODEL, OCR_MODEL, QA_MODEL

logger = get_logger("UK_CHEQUE")


# ========================= LOAD QA MODEL =========================
logger.info(f"Loading QA model: {QA_MODEL}")
t_model = time.time()
qa_nlp = pipeline(
    "question-answering",
    model="deepset/roberta-base-squad2",
    tokenizer="deepset/roberta-base-squad2"
)
logger.info(f"QA model loaded in {time.time()-t_model:.2f}s")

# ========================= BASE64 ENCODER =========================

def encode_image_from_array(arr):
    img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    buff = io.BytesIO()
    img.save(buff, format="JPEG")
    b64 = base64.b64encode(buff.getvalue()).decode()
    logger.debug(f"Encoded image ({arr.shape[1]}x{arr.shape[0]}) to base64 ({len(b64)} chars)")
    return b64

def clean_micr(data):
    return data

def parse_micr_details(micr_string):
    if not micr_string:
        logger.warning("MICR string is empty — cannot parse")
        return {"cheque_number": "", "micr_code": "", "transaction_id": ""}

    clean = re.sub(r"\D", "", micr_string)
    logger.debug(f"MICR parsing: input='{micr_string}', digits='{clean}', length={len(clean)}")

    if len(clean) < 15:
        logger.warning(f"MICR too short ({len(clean)} digits): {clean}")
        return {"cheque_number": "", "micr_code": clean, "transaction_id": ""}

    cheque_number = clean[:6]
    micr_code = clean[6:15]
    transaction_id = clean[-2:] if len(clean) >= 17 else ""

    if len(clean) != 17:
        logger.warning(f"MICR unexpected length ({len(clean)}): {clean} — parsed best-effort")

    logger.info(f"MICR parsed: cheque_number={cheque_number}, micr_code={micr_code}, transaction_id={transaction_id}")
    return {
        "cheque_number": cheque_number,
        "micr_code": micr_code,
        "transaction_id": transaction_id
    }

# ========================= OCR FUNCTION (BASE64 → OLLAMA) =========================

def ocr_image_array(arr):
    if arr is None or arr.size == 0:
        logger.warning("Empty or None image array received for OCR")
        return ""

    logger.info(f"OCR request: image size={arr.shape[1]}x{arr.shape[0]}")
    img_b64 = encode_image_from_array(arr)

    prompt = "Extract ALL text exactly as written in this cheque image. Output ONLY the extracted text with no explanation."

    payload = {
        "model": OCR_MODEL,
        "prompt": prompt,
        "images": [img_b64],
        "stream": False
    }

    try:
        t0 = time.time()
        logger.debug(f"Sending OCR request to {OLLAMA_URL} (model={OCR_MODEL})")
        r = requests.post(OLLAMA_URL, json=payload)
        elapsed = time.time() - t0
        r.raise_for_status()
        text = r.json().get("response", "").strip()
        logger.info(f"OCR completed in {elapsed:.2f}s — extracted {len(text)} chars")
        logger.debug(f"OCR text preview: {text[:300]}{'...' if len(text)>300 else ''}")
        return text
    except requests.exceptions.ConnectionError as e:
        logger.error(f"OCR connection failed (is Ollama running at {OLLAMA_URL}?): {e}")
        return ""
    except Exception as e:
        logger.error(f"Ollama OCR request failed: {e}")
        return ""

def run_extraction_model(ocr_json):
    logger.info(f"Running structured extraction (model={STRUCT_MODEL})")
    logger.debug(f"Extraction input keys: {list(ocr_json.keys())}, total text length: {sum(len(str(v)) for v in ocr_json.values())}")

    prompt = f"""
You are a precise cheque data extraction engine. You must be extremely strict.

From the OCR text of a UK bank cheque, extract ONLY the following JSON:

{{
  "bank_name": "",
  "date": "",
  "payee_name": "",
  "amount_words": "",
  "amount_digits": "",
  "cheque_number": "",
  "sort_code": "",
  "account_number": ""
}}

FIELD EXTRACTION RULES:

1. bank_name: The bank name printed on the cheque (e.g. HSBC, Barclays, NatWest, Lloyds). Usually appears at the top with a logo.

2. date: The HANDWRITTEN date on the cheque. Look for a date written by hand near "Date" label, typically top-right. If no handwritten date is present, return "". Output as DD-MM-YYYY.

3. payee_name: The HANDWRITTEN name on the "Pay" line. This is the person or company name written BY HAND after "Pay" or "Pay to the order of".
   - "A/C PAYEE" is a PRINTED crossing label, NOT a payee name. If only "A/C PAYEE" appears and no handwritten name, return "".
   - Do NOT include "or order", "or bearer", or any printed text.
   - If the Pay line is blank or has no handwritten name, return "".

4. amount_words: The HANDWRITTEN amount in words on the cheque. This appears on the line(s) after "Pay" and typically contains number words like "one", "two", "hundred", "thousand", "pounds", "pence", "only".
   - Must contain actual number words (e.g. "Two hundred and fifty pounds only").
   - URLs, website addresses, printed text, or random strings are NOT amount words. Return "" if no valid handwritten amount in words is found.

5. amount_digits: The HANDWRITTEN numeric amount in the box near the £ symbol. Output digits only with decimal (e.g. "250.00"). Remove £ sign. If the box is empty or no handwritten amount, return "".

6. cheque_number: The cheque serial number, typically the first 6 digits from the MICR line at the very bottom of the cheque.

7. sort_code: The 6-digit sort code from the MICR line. Format as XX-XX-XX with dashes.

8. account_number: The 8-digit account number from the MICR line, after the sort code.

CRITICAL RULES:
- ONLY extract HANDWRITTEN content for date, payee_name, amount_words, and amount_digits.
- Pre-printed labels like "Pay", "Date", "A/C PAYEE", "£", bank name, sort code text are NOT handwritten content.
- If a field has no handwritten value, return "" (empty string).
- Do NOT guess or infer. Do NOT hallucinate.
- Output ONLY raw JSON. No markdown, no explanation.

OCR_TEXT:
{json.dumps(ocr_json, ensure_ascii=False)}
"""

    payload = {
        "model": STRUCT_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        t0 = time.time()
        logger.debug(f"Sending extraction request to {OLLAMA_URL} (model={STRUCT_MODEL})")
        r = requests.post(OLLAMA_URL, json=payload)
        elapsed = time.time() - t0
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        logger.info(f"Extraction model responded in {elapsed:.2f}s ({len(raw)} chars)")
        logger.debug(f"Raw extraction response: {raw[:500]}{'...' if len(raw)>500 else ''}")
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Extraction connection failed (is Ollama running at {OLLAMA_URL}?): {e}")
        raise
    except Exception as e:
        logger.error(f"Ollama extraction request failed: {e}")
        raise

    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(raw)
        logger.info(f"Extraction parsed successfully: {json.dumps(parsed, ensure_ascii=False)}")
        return parsed
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode failed on extraction response: {e}")
        logger.debug(f"Failed JSON text: {raw}")
        return {
            "bank_name": "",
            "payee_name": "",
            "date": "",
            "amount_words": "",
            "amount_digits": "",
            "cheque_number": "",
            "sort_code": "",
            "account_number": ""
        }

# ========================= AMOUNT VALIDATION =========================

def replace_number_words(text):
    number_dict = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
        "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90
    }

    words = text.split()
    result = []
    temp_number = ""

    for word in words:
        if word in number_dict:
            temp_number += str(number_dict[word])
        else:
            if temp_number:
                result.append(temp_number)
                temp_number = ""
            result.append(word)

    if temp_number:
        result.append(temp_number)

    return " ".join(result)

def text_to_number_amount1(text):
    text = ' '.join(text.lower().split())
    text = re.sub(r'\bonly\b', '', text).strip()
    text = text.replace(',', '')
    words = text.split()
    logger.debug(f"UK amount word parsing: input='{text}'")

    pounds_keywords = {'pound', 'pounds', 'sterling', 'gbp', 'rupee', 'rupees', 'rs', 'rupaya'}
    pence_keywords = {'pence', 'penny', 'p', 'paisa', 'paise', 'pesa'}

    main_index = -1
    sub_index = -1

    for i, word in enumerate(words):
        if word in pounds_keywords:
            main_index = i
        elif word in pence_keywords:
            sub_index = i

    main_text = ' '.join(words[:main_index]) if main_index != -1 else text
    sub_text = ''
    if main_index != -1 and sub_index != -1:
        sub_text = ' '.join(words[main_index + 1:sub_index])
    elif sub_index != -1:
        sub_text = ' '.join(words[:sub_index])

    main_text = re.sub(r'\band\b', '', main_text).strip()
    sub_text = re.sub(r'\band\b', '', sub_text).strip()

    logger.debug(f"UK amount split: main='{main_text}', sub='{sub_text}'")

    try:
        main_val = w2n.word_to_num(main_text) if main_text else 0
    except ValueError:
        main_val = 0

    try:
        sub_val = w2n.word_to_num(sub_text) if sub_text else 0
    except ValueError:
        sub_val = 0

    if main_val or sub_val:
        result = float(f'{main_val}.{sub_val:02d}') if sub_val else float(main_val)
        logger.debug(f"UK amount result: main={main_val}, sub={sub_val}, total={result}")
        return result

    try:
        val = float(w2n.word_to_num(text))
        logger.debug(f"UK amount fallback w2n: {val}")
        return val
    except ValueError:
        new_str = replace_number_words(text)
        match = re.search(r'\d+', new_str)
        result = float(match.group()) if match else None
        logger.debug(f"UK amount fallback regex: '{text}' → '{new_str}' → {result}")
        return result

def convert_words_to_number(text):
    try:
        val = text_to_number_amount1(text)
        logger.debug(f"Words→Number: '{text}' → {val}")
        return float(val) if val is not None else None
    except Exception as e:
        logger.error(f"Words→Number conversion failed for '{text}': {e}")
        return None

def convert_digits_to_float(amount):
    if not amount:
        return None
    clean = re.sub(r'[^\d.]', '', amount)
    if not clean:
        return None
    try:
        val = float(clean)
        logger.debug(f"Digits→Float: '{amount}' → cleaned='{clean}' → {val}")
        return val
    except:
        logger.error(f"Digits→Float failed: '{amount}' → cleaned='{clean}'")
        return None


def verify_amount(parsed):
    digits_raw = parsed.get("amount_digits", "")
    words_raw = parsed.get("amount_words", "")
    logger.info(f"Amount validation: digits_raw='{digits_raw}', words_raw='{words_raw}'")

    if not digits_raw or not words_raw:
        logger.warning("Amount validation SKIPPED: missing digits or words")
        return False

    digit_val = convert_digits_to_float(digits_raw)
    word_val = convert_words_to_number(words_raw)

    if digit_val is None or word_val is None:
        logger.warning(f"Amount validation FAILED: could not convert — digits={digit_val}, words={word_val}")
        return False

    diff = abs(digit_val - word_val)
    is_valid = diff < 0.01
    logger.info(f"Amount validation: digit_val={digit_val}, word_val={word_val}, diff={diff:.4f}, valid={is_valid}")
    return is_valid

def get_formatted_date(date_string):
    if not date_string:
        logger.debug("Date formatting: empty input")
        return ""

    date_string = date_string.strip()

    for fmt in ("%d%m%Y", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            date_obj = datetime.strptime(date_string, fmt)
            formatted = date_obj.strftime("%d-%m-%Y")
            logger.debug(f"Date formatted: '{date_string}' → '{formatted}' (matched format: {fmt})")
            return formatted
        except:
            pass

    logger.warning(f"Date formatting: unknown format '{date_string}' — returning as-is")
    return date_string


# ========================= PAYEE REFINEMENT =========================

def refine_payee_name(parsed_data):
    payee_context = parsed_data.get("payee_name", "")
    logger.info(f"Payee refinement: raw input='{payee_context}'")

    if not payee_context:
        logger.info("Payee refinement: empty input — returning empty")
        return ""

    try:
        t0 = time.time()
        result = qa_nlp(
            question="What is the payee name?",
            context=payee_context
        )
        elapsed = time.time() - t0
        refined = result["answer"].strip()
        score = result.get("score", 0)
        logger.info(f"Payee refinement: '{payee_context}' → '{refined}' (score={score:.4f}, {elapsed:.2f}s)")
        return refined
    except Exception as e:
        logger.error(f"Payee QA extraction failed: {e} — returning raw value")
        return payee_context


# ========================= UK CHEQUE DOCUMENT VALIDATION =========================

def validate_uk_cheque(ocr_text: str, parsed: dict) -> list:
    missing = []
    combined = ocr_text.lower() if ocr_text else ""
    logger.debug(f"UK validation text ({len(combined)} chars): {combined[:200]}...")

    if "pay" not in combined:
        missing.append("pay")

    sort_code = parsed.get("sort_code", "").strip()
    if not sort_code and "sort" not in combined:
        missing.append("sort code")

    cheque_no = parsed.get("cheque_number", "").strip()
    if not cheque_no and "cheque" not in combined:
        missing.append("cheque number")

    if missing:
        logger.warning(f"UK cheque validation FAILED — missing: {missing}")
    else:
        logger.info("UK cheque validation PASSED")
    return missing

# ========================= MAIN PIPELINE =========================

def run_cheque_pipeline(image_bgr: np.ndarray) -> dict:
    pipeline_start = time.time()
    logger.info("=" * 60)
    logger.info("UK CHEQUE PIPELINE START")
    logger.info("=" * 60)

    try:
        H, W = image_bgr.shape[:2]
        logger.info(f"Input image: {W}x{H}, channels={image_bgr.shape[2] if len(image_bgr.shape)>2 else 1}")

        # --- Full image OCR ---
        logger.info("--- Full image OCR ---")
        t_ocr = time.time()
        ocr_text = ocr_image_array(image_bgr)
        logger.info(f"Full image OCR done in {time.time()-t_ocr:.2f}s, {len(ocr_text)} chars")
        logger.debug(f"Full OCR text: {ocr_text[:400]}{'...' if len(ocr_text)>400 else ''}")

        # --- Structured extraction ---
        logger.info("--- Structured extraction ---")
        t_extract = time.time()
        parsed = run_extraction_model({"full_ocr": ocr_text})
        logger.info(f"Extraction completed in {time.time()-t_extract:.2f}s")

        # --- Document validation ---
        logger.info("--- Document validation ---")
        t_val = time.time()
        missing_kw = validate_uk_cheque(ocr_text, parsed)
        logger.debug(f"Validation completed in {time.time()-t_val:.3f}s")

        # --- Payee refinement ---
        logger.info("--- Payee refinement ---")
        t_payee = time.time()
        refined_payee = refine_payee_name(parsed)
        logger.info(f"Payee refinement completed in {time.time()-t_payee:.2f}s")

        # --- Date formatting ---
        logger.info("--- Date formatting ---")
        formatted_date = get_formatted_date(parsed.get("date", ""))

        # --- Amount validation ---
        logger.info("--- Amount validation ---")
        t_amt = time.time()
        amount_valid = verify_amount(parsed)
        logger.debug(f"Amount validation completed in {time.time()-t_amt:.3f}s")

        result = {
            "bank_name": parsed.get("bank_name", ""),
            "payee_name": refined_payee,
            "date": formatted_date,
            "amount_words": parsed.get("amount_words", ""),
            "amount_digits": parsed.get("amount_digits", ""),
            "amount_validation": amount_valid,
            "cheque_number": parsed.get("cheque_number", ""),
            "sort_code": parsed.get("sort_code", ""),
            "account_number": parsed.get("account_number", "")
        }

        if missing_kw:
            result["error"] = f"Document is not correct — missing required items: {', '.join(missing_kw)}"
            logger.error(result["error"])

        total_time = time.time() - pipeline_start
        logger.info("=" * 60)
        logger.info(f"UK CHEQUE PIPELINE DONE in {total_time:.2f}s")
        logger.info(f"Result: {json.dumps(result, ensure_ascii=False)}")
        logger.info("=" * 60)

        return result

    except Exception as e:
        total_time = time.time() - pipeline_start
        logger.error(f"UK CHEQUE PIPELINE FAILED after {total_time:.2f}s: {e}")
        logger.debug(f"Full traceback:\n{__import__('traceback').format_exc()}")
        return {
            "error": f"UK cheque pipeline failed: {str(e)}",
            "bank_name": "",
            "payee_name": "",
            "date": "",
            "amount_words": "",
            "amount_digits": "",
            "amount_validation": False,
            "cheque_number": "",
            "sort_code": "",
            "account_number": ""
        }

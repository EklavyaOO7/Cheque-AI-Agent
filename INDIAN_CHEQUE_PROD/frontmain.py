# ========================= IMPORTS =========================
import cv2
import json
import io
import re
import os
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

logger = get_logger("INDIAN_FRONT")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "cheque_red_boxes.json")

# ========================= LOAD TEMPLATE =========================
logger.info(f"Loading template from {JSON_PATH}")
with open(JSON_PATH, "r") as f:
    template = json.load(f)
logger.info(f"Template loaded: {len(template.get('boxes', {}))} regions defined — {list(template.get('boxes', {}).keys())}")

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
    logger.debug(f"Encoded image array ({arr.shape[1]}x{arr.shape[0]}) to base64 ({len(b64)} chars)")
    return b64

def crop_from_template(img, box, sx, sy):
    x, y = int(box["x"] * sx), int(box["y"] * sy)
    w, h = int(box["w"] * sx), int(box["h"] * sy)
    crop = img[y:y+h, x:x+w]
    logger.debug(f"Cropped region: origin=({x},{y}), size={w}x{h}, crop_shape={crop.shape[:2] if crop.size else 'EMPTY'}")
    return crop

def clean_micr(data):
    raw = data.get("MICR", "")
    cleaned = re.sub(r"\D", "", raw)
    logger.debug(f"MICR clean: raw='{raw}' → cleaned='{cleaned}' ({len(cleaned)} digits)")
    data["MICR"] = cleaned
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

    prompt = """Extract ALL text from this image exactly as written.
Output ONLY valid text, no explanation."""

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
        logger.error(f"Ollama OCR request failed after {time.time()-t0:.2f}s: {e}")
        return ""

def run_extraction_model(ocr_json):
    logger.info(f"Running structured extraction (model={STRUCT_MODEL})")
    logger.debug(f"Extraction input keys: {list(ocr_json.keys())}, total text length: {sum(len(str(v)) for v in ocr_json.values())}")

    prompt = f"""
You are a strict JSON extraction engine for bank cheques.

Extract ONLY the following JSON:

{{
  "Bank_name": "",
  "payee_name": "",
  "ifsc_code": "",
  "date": "",
  "amount_words": "",
  "amount_digits": ""
}}

Strict Extraction Rules:
1. Do not infer or guess any value. If not found, leave it as empty string.
2. Payee name must only come from the PAY section (e.g., "Pay", "Pay to", "Payee").
3. IFSC may appear as IFSC / IFS / IFC — normalize and extract as IFSC code format.
5. amount_digits must be numeric only.
6. amount_words must match the written amount near "Rupees" or equivalent text.
7. please extract the data even if the 
example :
<table>
  <tr>
    <td>1</td>
    <td>5</td>
    <td>0</td>
    <td>2</td>
    <td>2</td>
    <td>0</td>
    <td>1</td>
    <td>6</td>
  </tr>
  <tr>
    <td>D</td>
    <td>D</td>
    <td>M</td>
    <td>M</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
</table>. GIve finale output in DD-MM-YYYY: 15-02-2016
8. No hallucination: Do NOT fill missing values using assumptions.
9. Output ONLY raw JSON. No markdown, no text, no explanation.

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
            "Bank_name": "",
            "payee_name": "",
            "ifsc_code": "",
            "date": "",
            "amount_words": "",
            "amount_digits": ""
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
    list1 = ['hundred','thousand','lac','lakh','crore']
    matching_words = [word for word in list1 if word in text.lower()]
    logger.debug(f"Amount word parsing: input='{text}', matched_keywords={matching_words}")

    if matching_words:
        lac_list = ["lakh", "lac","laksh"]
        crore_list = ["crore"]
        lac = ""
        crore = ""
        total = ""
        rupee_amount = ""
        paisa_amount = ""

        rupees_keywords = {'rupee', 'rupees', 'rs', 'rupaya','and'}
        paisa_keywords = {'paisa', 'paise', 'pesa'}

        text = ' '.join(text.lower().split())
        words = text.split()

        rupee_index = -1
        paisa_index = -1

        for i, word in enumerate(words):
            if word in rupees_keywords:
                rupee_index = i
            elif word in paisa_keywords:
                paisa_index = i

        if rupee_index != -1:
            rupee_amount = " ".join(words[:rupee_index])
        else:
            rupee_amount = text

        if rupee_index != -1 and paisa_index != -1:
            paisa_amount = " ".join(words[rupee_index + 1:paisa_index])
        elif paisa_index != -1:
            paisa_amount = " ".join(words[:paisa_index])

        logger.debug(f"Amount split: rupee_part='{rupee_amount}', paisa_part='{paisa_amount}'")

        for word in rupee_amount.split():
            if word in lac_list:
                lac = word
            elif word in crore_list:
                crore = word

        if crore:
            try:
                upto_crore = rupee_amount.split(crore)[0]
                crore_amount = w2n.word_to_num(upto_crore) * 10000000

                try:
                    upto_lac = rupee_amount.split(crore)[1].split(lac)[0]
                    lac_amount = w2n.word_to_num(upto_lac) * 100000
                except:
                    lac_amount = 0
                try:
                    upto_thousand = rupee_amount.split(crore)[1].split(lac)[1]
                    thousand_amount = w2n.word_to_num(upto_thousand)
                except:
                    thousand_amount = 0

                total = crore_amount + lac_amount + thousand_amount
                logger.debug(f"Crore path: crore={crore_amount}, lac={lac_amount}, thousand={thousand_amount}, total={total}")

            except ValueError:
                total = 0

        elif lac and crore == "":
            try:
                upto_lac = rupee_amount.split(lac)[0]
                lac_amount = w2n.word_to_num(upto_lac) * 100000

                try:
                    upto_thousand = rupee_amount.split(lac)[1]
                    thousand_amount = w2n.word_to_num(upto_thousand)
                except:
                    thousand_amount = 0

                total = lac_amount + thousand_amount
                logger.debug(f"Lac path: lac={lac_amount}, thousand={thousand_amount}, total={total}")
            except ValueError:
                total = 0

        else:
            try:
                total = w2n.word_to_num(rupee_amount)
                logger.debug(f"Simple w2n path: total={total}")
            except ValueError:
                total = 0

        if paisa_amount:
            result = float(f"{total}.{w2n.word_to_num(paisa_amount):02d}")
            logger.debug(f"Amount with paisa: {result}")
            return result
        elif total:
            return float(total)
        else:
            return None

    else:
        new_str = replace_number_words(text.lower())
        match = re.search(r'\d+', new_str)
        result = float(match.group()) if match else None
        logger.debug(f"Fallback number extraction: '{text}' → '{new_str}' → {result}")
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


# ========================= INDIAN CHEQUE DOCUMENT VALIDATION =========================

def validate_indian_cheque(ocr_data: dict) -> list:
    required_keywords = ["pay", "rupees"]
    combined_text = " ".join(str(v) for v in ocr_data.values()).lower()
    logger.debug(f"Validation text ({len(combined_text)} chars): {combined_text[:200]}...")
    missing = [kw for kw in required_keywords if kw not in combined_text]
    if missing:
        logger.warning(f"Indian cheque validation FAILED — missing keywords: {missing}")
    else:
        logger.info("Indian cheque validation PASSED — all required keywords found")
    return missing

# ========================= MAIN PIPELINE =========================

def run_cheque_pipeline(image_bgr: np.ndarray) -> dict:
    pipeline_start = time.time()
    logger.info("=" * 60)
    logger.info("INDIAN CHEQUE PIPELINE START")
    logger.info("=" * 60)

    try:
        H, W = image_bgr.shape[:2]
        logger.info(f"Input image: {W}x{H}, channels={image_bgr.shape[2] if len(image_bgr.shape)>2 else 1}")

        sx = W / template["image_width"]
        sy = H / template["image_height"]
        logger.debug(f"Scale factors: sx={sx:.4f}, sy={sy:.4f} (template: {template['image_width']}x{template['image_height']})")

        llm_ocr = {}
        micr_ocr = {}

        for field, box in template["boxes"].items():
            logger.info(f"--- Processing region: '{field}' (box_id={box.get('box_id')}) ---")
            t_region = time.time()

            crop = crop_from_template(image_bgr, box, sx, sy)

            t_ocr = time.time()
            text = ocr_image_array(crop)
            logger.info(f"Region '{field}': OCR done in {time.time()-t_ocr:.2f}s, {len(text)} chars")
            logger.debug(f"Region '{field}' text: {text[:200]}{'...' if len(text)>200 else ''}")

            if field.upper() == "MICR":
                micr_ocr["MICR"] = text
            else:
                llm_ocr[field] = text

            logger.info(f"Region '{field}' total: {time.time()-t_region:.2f}s")

        # --- Document validation ---
        logger.info("--- Document validation ---")
        t_val = time.time()
        missing_kw = validate_indian_cheque(llm_ocr)
        logger.debug(f"Validation completed in {time.time()-t_val:.3f}s")

        # --- Structured extraction ---
        logger.info("--- Structured extraction ---")
        t_extract = time.time()
        parsed = run_extraction_model(llm_ocr)
        logger.info(f"Extraction completed in {time.time()-t_extract:.2f}s")

        # --- MICR parsing ---
        logger.info("--- MICR parsing ---")
        micr_cleaned = clean_micr(micr_ocr)
        micr_details = parse_micr_details(micr_cleaned.get("MICR", ""))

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
            "Bank_name": parsed.get("Bank_name", ""),
            "payee_name": refined_payee,
            "ifsc_code": parsed.get("ifsc_code", ""),
            "cheque_number": micr_details.get("cheque_number", ""),
            "MICR_code": micr_details.get("micr_code", ""),
            "transaction_id": micr_details.get("transaction_id", ""),
            "date": formatted_date,
            "amount_words": parsed.get("amount_words", ""),
            "amount_digits": parsed.get("amount_digits", ""),
            "amount_validation": amount_valid
        }

        if missing_kw:
            result["error"] = f"Document is not correct — missing required keywords: {', '.join(missing_kw)}"
            logger.error(result["error"])

        total_time = time.time() - pipeline_start
        logger.info("=" * 60)
        logger.info(f"INDIAN CHEQUE PIPELINE DONE in {total_time:.2f}s")
        logger.info(f"Result: {json.dumps(result, ensure_ascii=False)}")
        logger.info("=" * 60)

        return result

    except Exception as e:
        total_time = time.time() - pipeline_start
        logger.error(f"INDIAN CHEQUE PIPELINE FAILED after {total_time:.2f}s: {e}")
        logger.debug(f"Full traceback:\n{__import__('traceback').format_exc()}")
        return {
            "error": f"Cheque pipeline failed: {str(e)}",
            "Bank_name": "",
            "payee_name": "",
            "ifsc_code": "",
            "cheque_number": "",
            "MICR_code": "",
            "transaction_id": "",
            "date": "",
            "amount_words": "",
            "amount_digits": "",
            "amount_validation": False
        }

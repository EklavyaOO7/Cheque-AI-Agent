from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import numpy as np
import cv2
import base64
import time
import uuid
import os
import json
import traceback

from config import CORS_ORIGINS, API_HOST, API_PORT
from INDIAN_CHEQUE_PROD import run_indian_cheque_pipeline, run_back_ocr, extract_back_details
from UK_CHEQUE_PROD import run_uk_cheque_pipeline
from agent import run_agent
from logger import get_logger

logger = get_logger("CHEQUE_API")

# ================= APP =================
app = FastAPI(
    title="Cheque OCR Agent API",
    description="AI Agent for autonomous cheque data extraction — Indian and UK cheques via file upload or base64",
    version="3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ================= GLOBAL ERROR HANDLER =================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"[UNHANDLED] {request.method} {request.url.path} | Error: {exc}")
    logger.debug(f"[UNHANDLED] Full traceback:\n{traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "status": "failed"
        }
    )


# ================= CONFIG =================
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)


# ================= SHARED UTILS =================
def generate_request_id():
    return str(uuid.uuid4())


def save_result(request_id, result):
    try:
        path = os.path.join(RESULT_DIR, f"{request_id}.json")
        with open(path, "w") as f:
            json.dump(result, f, indent=4)
        logger.debug(f"[{request_id}] Result saved → {path} ({os.path.getsize(path)} bytes)")
    except Exception as e:
        logger.error(f"[{request_id}] Failed to save result: {e}")


def decode_image(file_bytes):
    try:
        img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imdecode returned None")
        h, w = img.shape[:2]
        logger.debug(f"Image decoded: {w}x{h}, {len(file_bytes)} bytes")
        return img
    except Exception as e:
        logger.error(f"Image decode failed: {e}")
        return None


def base64_to_image(b64):
    try:
        raw = base64.b64decode(b64)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imdecode returned None from base64")
        h, w = img.shape[:2]
        logger.debug(f"Base64 image decoded: {w}x{h}, base64 len={len(b64)}, raw bytes={len(raw)}")
        return img
    except Exception as e:
        logger.error(f"Base64 image decode failed: {e}")
        return None


def image_to_base64(img):
    _, buffer = cv2.imencode(".jpg", img)
    b64 = base64.b64encode(buffer).decode()
    logger.debug(f"Image encoded to base64: {len(b64)} chars")
    return b64


def build_error_response(request_id, message, status_code=400):
    logger.warning(f"[{request_id}] Error response ({status_code}): {message}")
    return JSONResponse(
        status_code=status_code,
        content={
            "error": message,
            "request_id": request_id,
            "status": "failed"
        }
    )


# ================= HEARTBEAT =================
@app.get("/heartbeat")
def heartbeat():
    logger.info("Heartbeat check")
    try:
        return {
            "status": "alive",
            "cheque_types": ["indian", "uk"],
            "endpoints": {
                "agent_file_upload": "/agent/extract/file",
                "agent_base64": "/agent/extract/base64",
                "indian_file_upload": "/INcheque_extract/file",
                "indian_base64": "/INcheque_extract/base64",
                "uk_file_upload": "/UKcheque_extract/file",
                "uk_base64": "/UKcheque_extract/base64",
                "heartbeat": "/heartbeat"
            },
            "version": "3.0"
        }
    except Exception as e:
        logger.error(f"Heartbeat error: {e}")
        return JSONResponse(status_code=500, content={"status": "error", "detail": str(e)})


# ==========================================================================
# AGENT — AUTO-DETECT & EXTRACT (FILE UPLOAD)
# ==========================================================================
@app.post("/agent/extract/file")
async def agent_extract_file(
    front_image: UploadFile = File(..., description="Cheque front image (any type — agent auto-detects)"),
    back_image: UploadFile = File(None, description="Back side image (optional, used for Indian cheques)"),
    cheque_type: Optional[str] = None,
):
    start = time.time()
    request_id = generate_request_id()
    logger.info(f"[{request_id}] ===== AGENT FILE UPLOAD START =====")

    try:
        front_bytes = await front_image.read()
        if not front_bytes:
            return build_error_response(request_id, "Front image is empty")
        front_img = decode_image(front_bytes)
        if front_img is None:
            return build_error_response(request_id, "Invalid front image — could not decode")
    except Exception as e:
        return build_error_response(request_id, f"Front image error: {str(e)}")

    back_b64 = None
    if back_image is not None:
        try:
            back_bytes = await back_image.read()
            if back_bytes:
                back_img = decode_image(back_bytes)
                if back_img is not None:
                    back_b64 = image_to_base64(back_img)
        except Exception as e:
            logger.warning(f"[{request_id}] Back image error: {e} — skipping")

    try:
        result = run_agent(front_img, back_img_b64=back_b64, cheque_type=cheque_type)
    except Exception as e:
        logger.error(f"[{request_id}] Agent error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Agent failed: {str(e)}", 500)

    total_time = time.time() - start
    result["request_id"] = request_id
    result["status"] = "success" if "error" not in result else "warning"
    result["processing_time"] = f"{total_time:.2f}s"
    save_result(request_id, result)
    logger.info(f"[{request_id}] ===== AGENT FILE UPLOAD DONE | {total_time:.2f}s =====")
    return result


# ==========================================================================
# AGENT — AUTO-DETECT & EXTRACT (BASE64)
# ==========================================================================
class AgentBase64Request(BaseModel):
    front_image_base64: str
    back_image_base64: Optional[str] = None
    cheque_type: Optional[str] = None


@app.post("/agent/extract/base64")
def agent_extract_base64(payload: AgentBase64Request):
    start = time.time()
    request_id = generate_request_id()
    logger.info(f"[{request_id}] ===== AGENT BASE64 START =====")

    if not payload.front_image_base64:
        return build_error_response(request_id, "front_image_base64 is required")

    front_img = base64_to_image(payload.front_image_base64)
    if front_img is None:
        return build_error_response(request_id, "Invalid front_image_base64 — could not decode")

    back_b64 = None
    if payload.back_image_base64:
        test_img = base64_to_image(payload.back_image_base64)
        if test_img is not None:
            back_b64 = payload.back_image_base64

    try:
        result = run_agent(front_img, back_img_b64=back_b64, cheque_type=payload.cheque_type)
    except Exception as e:
        logger.error(f"[{request_id}] Agent error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Agent failed: {str(e)}", 500)

    total_time = time.time() - start
    result["request_id"] = request_id
    result["status"] = "success" if "error" not in result else "warning"
    result["processing_time"] = f"{total_time:.2f}s"
    save_result(request_id, result)
    logger.info(f"[{request_id}] ===== AGENT BASE64 DONE | {total_time:.2f}s =====")
    return result


# ==========================================================================
# INDIAN CHEQUE — FILE UPLOAD (front compulsory, back optional)
# ==========================================================================
@app.post("/INcheque_extract/file")
async def in_extract_file(
    front_image: UploadFile = File(..., description="Front side cheque image (compulsory)"),
    back_image: UploadFile = File(None, description="Back side cheque image (optional)"),
):
    start = time.time()
    request_id = generate_request_id()
    logger.info(f"[{request_id}] ===== INDIAN CHEQUE FILE UPLOAD START =====")
    logger.info(f"[{request_id}] Front file: name={front_image.filename}, content_type={front_image.content_type}")
    if back_image:
        logger.info(f"[{request_id}] Back file: name={back_image.filename}, content_type={back_image.content_type}")
    else:
        logger.info(f"[{request_id}] Back file: not provided")

    # Front image — compulsory
    try:
        t0 = time.time()
        front_bytes = await front_image.read()
        logger.debug(f"[{request_id}] Front image read: {len(front_bytes)} bytes in {time.time()-t0:.3f}s")
        if not front_bytes:
            return build_error_response(request_id, "Front image is empty")
        front_img = decode_image(front_bytes)
        if front_img is None:
            return build_error_response(request_id, "Invalid front image — could not decode")
        logger.info(f"[{request_id}] Front image ready: {front_img.shape[1]}x{front_img.shape[0]}")
    except Exception as e:
        logger.error(f"[{request_id}] Front image error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Front image error: {str(e)}")

    # Back image — optional
    back_b64 = None
    if back_image is not None:
        try:
            t0 = time.time()
            back_bytes = await back_image.read()
            logger.debug(f"[{request_id}] Back image read: {len(back_bytes)} bytes in {time.time()-t0:.3f}s")
            if back_bytes:
                back_img = decode_image(back_bytes)
                if back_img is not None:
                    back_b64 = image_to_base64(back_img)
                    logger.info(f"[{request_id}] Back image ready: {back_img.shape[1]}x{back_img.shape[0]}")
                else:
                    logger.warning(f"[{request_id}] Back image decode failed — skipping")
            else:
                logger.warning(f"[{request_id}] Back image empty — skipping")
        except Exception as e:
            logger.warning(f"[{request_id}] Back image error: {e} — skipping")

    # Run pipeline
    try:
        logger.info(f"[{request_id}] --- Starting Indian front pipeline ---")
        t_pipe = time.time()
        cheque_data = run_indian_cheque_pipeline(front_img)
        logger.info(f"[{request_id}] Front pipeline completed in {time.time()-t_pipe:.2f}s")
        logger.debug(f"[{request_id}] Front pipeline result keys: {list(cheque_data.keys())}")

        account_data = {}
        if back_b64:
            logger.info(f"[{request_id}] --- Starting back OCR ---")
            try:
                t_back = time.time()
                ocr_text = run_back_ocr(back_b64)
                logger.debug(f"[{request_id}] Back OCR text ({len(ocr_text)} chars): {ocr_text[:200]}...")
                account_data = extract_back_details(ocr_text)
                logger.info(f"[{request_id}] Back extraction done in {time.time()-t_back:.2f}s | account={account_data.get('account_number')}, mobile={account_data.get('mobile_number')}")
            except Exception as e:
                logger.error(f"[{request_id}] Back image processing failed: {e}\n{traceback.format_exc()}")
                account_data = {"account_number": None, "mobile_number": None}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Pipeline error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Pipeline failed: {str(e)}", 500)

    total_time = time.time() - start
    result = {
        "cheque_type": "indian",
        **cheque_data,
        "account_number": account_data.get("account_number"),
        "mobile_number": account_data.get("mobile_number"),
        "request_id": request_id,
        "status": "success" if "error" not in cheque_data else "warning",
        "processing_time": f"{total_time:.2f}s"
    }
    save_result(request_id, result)
    logger.info(f"[{request_id}] ===== INDIAN CHEQUE FILE UPLOAD DONE | status={result['status']} | {total_time:.2f}s =====")
    return result


# ==========================================================================
# INDIAN CHEQUE — BASE64 (front compulsory, back optional)
# ==========================================================================
class IndianChequeBase64Request(BaseModel):
    front_image_base64: str
    back_image_base64: Optional[str] = None


@app.post("/INcheque_extract/base64")
def in_extract_base64(payload: IndianChequeBase64Request):
    start = time.time()
    request_id = generate_request_id()
    logger.info(f"[{request_id}] ===== INDIAN CHEQUE BASE64 START =====")
    logger.debug(f"[{request_id}] front_image_base64 length={len(payload.front_image_base64)}, back_image_base64={'provided ('+str(len(payload.back_image_base64))+' chars)' if payload.back_image_base64 else 'not provided'}")

    if not payload.front_image_base64:
        return build_error_response(request_id, "front_image_base64 is required")

    front_img = base64_to_image(payload.front_image_base64)
    if front_img is None:
        return build_error_response(request_id, "Invalid front_image_base64 — could not decode")
    logger.info(f"[{request_id}] Front image decoded: {front_img.shape[1]}x{front_img.shape[0]}")

    # Back image — optional
    back_b64 = None
    if payload.back_image_base64:
        test_img = base64_to_image(payload.back_image_base64)
        if test_img is not None:
            back_b64 = payload.back_image_base64
            logger.info(f"[{request_id}] Back image decoded: {test_img.shape[1]}x{test_img.shape[0]}")
        else:
            logger.warning(f"[{request_id}] Back base64 invalid — skipping")

    # Run pipeline
    try:
        logger.info(f"[{request_id}] --- Starting Indian front pipeline ---")
        t_pipe = time.time()
        cheque_data = run_indian_cheque_pipeline(front_img)
        logger.info(f"[{request_id}] Front pipeline completed in {time.time()-t_pipe:.2f}s")
        logger.debug(f"[{request_id}] Front pipeline result keys: {list(cheque_data.keys())}")

        account_data = {}
        if back_b64:
            logger.info(f"[{request_id}] --- Starting back OCR ---")
            try:
                t_back = time.time()
                ocr_text = run_back_ocr(back_b64)
                logger.debug(f"[{request_id}] Back OCR text ({len(ocr_text)} chars): {ocr_text[:200]}...")
                account_data = extract_back_details(ocr_text)
                logger.info(f"[{request_id}] Back extraction done in {time.time()-t_back:.2f}s | account={account_data.get('account_number')}, mobile={account_data.get('mobile_number')}")
            except Exception as e:
                logger.error(f"[{request_id}] Back image processing failed: {e}\n{traceback.format_exc()}")
                account_data = {"account_number": None, "mobile_number": None}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Pipeline error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Pipeline failed: {str(e)}", 500)

    total_time = time.time() - start
    result = {
        "cheque_type": "indian",
        **cheque_data,
        "account_number": account_data.get("account_number"),
        "mobile_number": account_data.get("mobile_number"),
        "request_id": request_id,
        "status": "success" if "error" not in cheque_data else "warning",
        "processing_time": f"{total_time:.2f}s"
    }
    save_result(request_id, result)
    logger.info(f"[{request_id}] ===== INDIAN CHEQUE BASE64 DONE | status={result['status']} | {total_time:.2f}s =====")
    return result


# ==========================================================================
# UK CHEQUE — FILE UPLOAD (front only)
# ==========================================================================
@app.post("/UKcheque_extract/file")
async def uk_extract_file(
    front_image: UploadFile = File(..., description="UK cheque front image (compulsory)"),
):
    start = time.time()
    request_id = generate_request_id()
    logger.info(f"[{request_id}] ===== UK CHEQUE FILE UPLOAD START =====")
    logger.info(f"[{request_id}] Front file: name={front_image.filename}, content_type={front_image.content_type}")

    # Front image — compulsory
    try:
        t0 = time.time()
        front_bytes = await front_image.read()
        logger.debug(f"[{request_id}] Front image read: {len(front_bytes)} bytes in {time.time()-t0:.3f}s")
        if not front_bytes:
            return build_error_response(request_id, "Front image is empty")
        front_img = decode_image(front_bytes)
        if front_img is None:
            return build_error_response(request_id, "Invalid front image — could not decode")
        logger.info(f"[{request_id}] Front image ready: {front_img.shape[1]}x{front_img.shape[0]}")
    except Exception as e:
        logger.error(f"[{request_id}] Front image error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Front image error: {str(e)}")

    # Run pipeline
    try:
        logger.info(f"[{request_id}] --- Starting UK pipeline ---")
        t_pipe = time.time()
        cheque_data = run_uk_cheque_pipeline(front_img)
        logger.info(f"[{request_id}] UK pipeline completed in {time.time()-t_pipe:.2f}s")
        logger.debug(f"[{request_id}] UK pipeline result keys: {list(cheque_data.keys())}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Pipeline error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Pipeline failed: {str(e)}", 500)

    total_time = time.time() - start
    result = {
        "cheque_type": "uk",
        **cheque_data,
        "request_id": request_id,
        "status": "success" if "error" not in cheque_data else "warning",
        "processing_time": f"{total_time:.2f}s"
    }
    save_result(request_id, result)
    logger.info(f"[{request_id}] ===== UK CHEQUE FILE UPLOAD DONE | status={result['status']} | {total_time:.2f}s =====")
    return result


# ==========================================================================
# UK CHEQUE — BASE64 (front only)
# ==========================================================================
class UKChequeBase64Request(BaseModel):
    front_image_base64: str


@app.post("/UKcheque_extract/base64")
def uk_extract_base64(payload: UKChequeBase64Request):
    start = time.time()
    request_id = generate_request_id()
    logger.info(f"[{request_id}] ===== UK CHEQUE BASE64 START =====")
    logger.debug(f"[{request_id}] front_image_base64 length={len(payload.front_image_base64)}")

    if not payload.front_image_base64:
        return build_error_response(request_id, "front_image_base64 is required")

    front_img = base64_to_image(payload.front_image_base64)
    if front_img is None:
        return build_error_response(request_id, "Invalid front_image_base64 — could not decode")
    logger.info(f"[{request_id}] Front image decoded: {front_img.shape[1]}x{front_img.shape[0]}")

    # Run pipeline
    try:
        logger.info(f"[{request_id}] --- Starting UK pipeline ---")
        t_pipe = time.time()
        cheque_data = run_uk_cheque_pipeline(front_img)
        logger.info(f"[{request_id}] UK pipeline completed in {time.time()-t_pipe:.2f}s")
        logger.debug(f"[{request_id}] UK pipeline result keys: {list(cheque_data.keys())}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Pipeline error: {e}\n{traceback.format_exc()}")
        return build_error_response(request_id, f"Pipeline failed: {str(e)}", 500)

    total_time = time.time() - start
    result = {
        "cheque_type": "uk",
        **cheque_data,
        "request_id": request_id,
        "status": "success" if "error" not in cheque_data else "warning",
        "processing_time": f"{total_time:.2f}s"
    }
    save_result(request_id, result)
    logger.info(f"[{request_id}] ===== UK CHEQUE BASE64 DONE | status={result['status']} | {total_time:.2f}s =====")
    return result


# ================= MAIN =================
if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting Cheque OCR Agent API on {API_HOST}:{API_PORT}")
    uvicorn.run(app, host=API_HOST, port=API_PORT)

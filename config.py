import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OCR_MODEL = os.getenv("OCR_MODEL", "qwen3.5:4b")
STRUCT_MODEL = os.getenv("STRUCT_MODEL", "gemma2:9b")
QA_MODEL = os.getenv("QA_MODEL", "deepset/roberta-base-squad2")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "2141"))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")

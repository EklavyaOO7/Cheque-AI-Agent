# 🏦 Cheque OCR Agent

An **AI-native autonomous agent** that classifies and extracts structured data from Indian and UK bank cheques — fully offline, using local LLMs.

---

## Problem Specialization

### What problem does this solve?
Bank cheque processing is still heavily manual in most financial institutions. OCR tools exist, but they:
- Can't distinguish Indian vs UK cheque formats
- Don't validate extracted amounts (words vs digits cross-check)
- Return noisy payee names with printed labels mixed in
- Can't parse MICR lines into structured fields
- Require cloud APIs, exposing sensitive financial documents

### Why was this problem #1 priority?
1. **Financial fraud prevention** — Amount mismatch detection catches errors/fraud that generic OCR misses
2. **Privacy** — Cheque images contain bank accounts, signatures, personal info. Cloud OCR is a compliance risk. This runs 100% locally
3. **India + UK coverage** — These two markets have the highest cheque volume globally with completely different formats
4. **AI-native approach** — Instead of rule-based OCR, this uses LLM vision models that adapt to handwriting variations, poor scans, and non-standard layouts

---

## Architecture

```
┌─────────────────────────────────────────────┐
│                  FastAPI                     │
│  /agent/extract/file   (auto-detect)        │
│  /agent/extract/base64 (auto-detect)        │
│  /INcheque_extract/*   (direct Indian)      │
│  /UKcheque_extract/*   (direct UK)          │
└──────────────┬──────────────────────────────┘
               │
       ┌───────▼────────┐
       │   Agent Layer   │  ← Autonomous reasoning
       │  (agent.py)     │     - Classifies cheque type
       │                 │     - Routes to pipeline
       │                 │     - Confidence scoring
       │                 │     - Retry on low confidence
       └───┬─────────┬──┘
           │         │
    ┌──────▼──┐  ┌───▼──────┐
    │ Indian  │  │   UK     │
    │Pipeline │  │ Pipeline │
    │ - MICR  │  │ - Full   │
    │ - Crop  │  │   OCR    │
    │ - OCR   │  │ - Sort   │
    │ - IFSC  │  │   Code   │
    └────┬────┘  └────┬─────┘
         │            │
    ┌────▼────────────▼─────┐
    │   Shared Components    │
    │ - Ollama OCR (qwen)   │
    │ - Ollama Extract      │
    │   (gemma2)            │
    │ - QA Payee Refine     │
    │   (roberta)           │
    │ - Amount Validation   │
    │ - Date Formatting     │
    └───────────────────────┘
```

### Key Components

| File | Purpose |
|---|---|
| `agent.py` | Autonomous agent — classifies, routes, scores confidence, retries |
| `api.py` | FastAPI REST endpoints |
| `config.py` | Centralized env-var configuration |
| `metrics.py` | Performance evaluation (1–10,000 scale) |
| `INDIAN_CHEQUE_PROD/` | Indian cheque pipeline (template-based region cropping) |
| `UK_CHEQUE_PROD/` | UK cheque pipeline (full-image OCR) |
| `logger.py` | Rotating file + console logging |

---

## Agent Capabilities

### Autonomous Reasoning
The agent doesn't just run a pipeline — it **thinks**:
1. **Classifies** cheque type using LLM vision (if not provided by user)
2. **Routes** to the correct specialized pipeline
3. **Scores confidence** based on field completeness and validation
4. **Retries** on low confidence scores
5. **Returns reasoning trace** so you can see its decision process

### Extracted Fields

**Indian Cheques:**
- Bank name, Payee name, IFSC code, Date
- Amount (words + digits + cross-validation)
- MICR: Cheque number, MICR code, Transaction ID
- Back side: Account number, Mobile number

**UK Cheques:**
- Bank name, Payee name, Date
- Amount (words + digits + cross-validation)
- Cheque number, Sort code, Account number

---

## Setup

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) installed and running
- Required Ollama models pulled:
  ```bash
  ollama pull qwen3.5:4b
  ollama pull gemma2:9b
  ```

### Installation
```bash
cd CHEQUEE_BUILD
pip install -r requirements.txt
cp .env.example .env   # Edit .env with your config
```

### Run
```bash
python api.py
```
API starts at `http://localhost:2141`

---

## Usage

### Agent Endpoint (Recommended — Auto-Detects Cheque Type)
```bash
# File upload
curl -X POST http://localhost:2141/agent/extract/file \
  -F "front_image=@cheque.jpg"

# With back image and type hint
curl -X POST http://localhost:2141/agent/extract/file \
  -F "front_image=@front.jpg" \
  -F "back_image=@back.jpg" \
  -F "cheque_type=indian"

# Base64
curl -X POST http://localhost:2141/agent/extract/base64 \
  -H "Content-Type: application/json" \
  -d '{"front_image_base64": "<base64_string>"}'
```

### Direct Endpoints
```bash
# Indian cheque
curl -X POST http://localhost:2141/INcheque_extract/file -F "front_image=@cheque.jpg"

# UK cheque
curl -X POST http://localhost:2141/UKcheque_extract/file -F "front_image=@cheque.jpg"
```

### Response Example (Agent)
```json
{
  "cheque_type": "indian",
  "Bank_name": "State Bank of India",
  "payee_name": "Rajesh Kumar",
  "ifsc_code": "SBIN0001234",
  "cheque_number": "123456",
  "MICR_code": "789012345",
  "date": "15-02-2024",
  "amount_words": "Fifty Thousand Rupees",
  "amount_digits": "50000",
  "amount_validation": true,
  "confidence": 0.85,
  "agent_reasoning": [
    "Cheque type not provided — running auto-classification",
    "Classified as: indian",
    "Attempt 1: running indian pipeline",
    "Attempt 1 confidence: 0.85",
    "Confidence acceptable — stopping"
  ],
  "agent_time": "12.34s",
  "request_id": "uuid-here",
  "status": "success",
  "processing_time": "12.50s"
}
```

---

## Performance Metrics

**Scale: 1 — 10,000**

| Component | Weight | Max Points | Description |
|---|---|---|---|
| Field Extraction Accuracy | 40% | 4,000 | Per-field exact/partial match vs ground truth |
| Amount Validation Rate | 15% | 1,500 | % where words↔digits match |
| Classification Accuracy | 15% | 1,500 | Correct Indian/UK detection |
| Pipeline Success Rate | 15% | 1,500 | % completing without error |
| Response Time | 10% | 1,000 | <5s = full, >30s = zero |
| Confidence Calibration | 5% | 500 | Confidence predicts actual accuracy |

### Run Metrics
```bash
python metrics.py
```

See [BENCHMARK.md](BENCHMARK.md) for detailed comparison with default Cursor/Claude.

---

## Design Decisions

1. **Local LLMs over Cloud APIs** — Cheques contain PII (bank accounts, signatures). Privacy-first.
2. **Agent layer over direct pipeline** — Autonomous classification eliminates user error in selecting cheque type.
3. **Template-based cropping for Indian cheques** — Indian cheques have standardized layouts. Cropping MICR/header regions before OCR dramatically improves accuracy vs full-image OCR.
4. **Full-image OCR for UK cheques** — UK cheques vary more in layout. Full-image approach is more robust.
5. **QA model for payee refinement** — OCR returns noisy text ("Pay to John Smith or bearer"). RoBERTa QA extracts just the name.
6. **Amount cross-validation** — Converting words→number and digits→number independently, then comparing, catches OCR errors and potential fraud.
7. **Confidence scoring** — Enables downstream systems to flag low-confidence extractions for human review.

---

## Security

- All config via environment variables (`.env` file, never committed)
- CORS restricted to configured origins (not `*`)
- No credentials in source code
- `.gitignore` excludes `.env`, logs, results
- Fully offline — no data leaves the machine

---

## License

MIT

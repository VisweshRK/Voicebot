# Furniture AI Voice Assistant

AI-powered furniture e-commerce sales assistant prototype supporting **Tamil, English, and Tanglish** queries, **session-based conversation memory**, **Langflow v2 RAG catalogue retrieval**, **strict deterministic product filtering**, and clean HTTP integration points for **STT**, **LLM**, and **TTS** services.

> **Note:** `data/synthetic_furniture_catalogue.csv` contains **synthetic** data for development and prototyping only. In-memory sessions clear when the FastAPI server restarts.

## Main Features

- **FastAPI Backend** with `/health`, `/chat`, `/voice`, `/session/new`, `/session/{session_id}` (GET & DELETE).
- **Langflow v2 RAG Integration** (`POST /api/v2/workflows`, non-streaming) extracting `output.text`, ignoring Langflow metadata, parsing inline & JSON product blocks, and preserving original image URLs.
- **Strict Deterministic Product Filtering** (`max_price`, `category`, `colour`, `material`, `seating_capacity`, `dimensions`, `availability`) with safe handling of missing/invalid prices and structured output (`products`, `retrieved_product_context`, `filters_applied`, `no_matching_products`).
- **Session Management & Contextual Follow-ups** — remembers category, budget, colour, material, seating, displayed/previous/current products, and handles follow-ups (`"vera colour irukka?"`, `"show me another one"`, `"idha vida cheaper ah irukka?"`, `"what about a wooden one?"`, `"show me the previous product"`, `"remove the budget restriction"`).
- **React (Vite) Frontend** with chat thread, product cards (with unavailable-image fallback), side-by-side comparison table, voice record/stop button, and audio playback.

## Architecture Overview

```text
Customer (Text / Voice via Frontend)
  → STT service (external module in `stt/`)
  → FastAPI Backend (`backend/app/`)
      → Session & Conversation Context (`session_service.py`)
      → Langflow v2 RAG Retrieval (`catalogue_client.py`)
      → Strict Product Filtering (`product_filter.py`)
      → Conversational LLM (`llm_client.py` / external module in `llm and voice response/`)
  → TTS service (external)
  → Frontend displays text, product cards, comparison view & audio
```

## Technologies Used

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, Requests, HTTPX, python-dotenv, Pytest
- **Frontend:** React 18, Vite 6
- **RAG:** Langflow v2 (Docker) + Astra DB + Gemini Embeddings (configured separately in Langflow)
- **Other repo modules:** `stt/` (local speech recognition), `llm and voice response/` (LLM & TTS)

## Project Folder Structure

```text
furniture-ai-assistant/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI entrypoint
│   │   ├── api/routes.py                # API endpoints
│   │   ├── core/config.py               # Environment config
│   │   ├── core/logging_config.py
│   │   ├── models/request_models.py
│   │   ├── models/response_models.py
│   │   └── services/
│   │       ├── conversation_service.py  # Unified /chat & /voice pipeline
│   │       ├── session_service.py       # In-memory dict session store
│   │       ├── product_filter.py        # Strict deterministic filtering
│   │       ├── catalogue_client.py      # Langflow v2 API client
│   │       ├── stt_client.py            # Configurable HTTP STT client
│   │       ├── llm_client.py            # Configurable OpenAI-compatible LLM client
│   │       └── tts_client.py            # Configurable HTTP TTS client
│   ├── tests/
│   │   ├── test_api_and_services.py     # API, session, failure & v2 parser tests
│   │   ├── test_product_filter.py       # 10 strict filtering tests (CSV fixture)
│   │   └── test_session_context.py      # 10 session & follow-up tests
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ProductCard.jsx
│   │   │   ├── ComparisonView.jsx
│   │   │   └── VoiceButton.jsx
│   │   ├── services/api.js
│   │   ├── App.jsx
│   │   └── styles.css
│   ├── package.json
│   └── vite.config.js
├── data/
│   └── synthetic_furniture_catalogue.csv
├── test_langflow.py                     # Standalone Langflow v2 connection test
├── .env.example                         # Safe environment variable template
└── README.md
```

## Installation & Configuration

### 1. Environment Variables
Copy `.env.example` to `.env` (never commit `.env`) and fill in your local values:

```powershell
Copy-Item .env.example .env
```

Key variables:
- `LANGFLOW_BASE_URL` (e.g. `http://localhost:7860`)
- `LANGFLOW_FLOW_ID`
- `LANGFLOW_API_KEY`
- `USE_MOCK_CATALOGUE` (keep `false` for actual demo)
- `STT_API_URL`, `STT_API_KEY`, `STT_TEXT_FIELD`, `STT_LANGUAGE_FIELD`, `STT_STATUS_FIELD`
- `LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL`
- `TTS_API_URL`, `TTS_API_KEY`

### 2. Install & Run Backend

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
```

API docs: http://localhost:8001/docs

### 3. Install & Run Frontend

```powershell
cd frontend
npm install
npm run dev
```

UI: http://localhost:5173

## Connecting to Langflow RAG

Ensure Docker Desktop and your Langflow container are running on port `7860`, then run the standalone connection test:

```powershell
python test_langflow.py
```

The test reads `LANGFLOW_BASE_URL`, `LANGFLOW_FLOW_ID`, and `LANGFLOW_API_KEY` from `.env`, sends `"Show me a sofa"` to `POST /api/v2/workflows`, and prints the retrieved `output.text` and parsed products without exposing your API key.

## Automated Tests

```powershell
python -m pytest backend\tests -v
```

Latest verified result: **36 passed** (`test_api_and_services.py`, `test_product_filter.py`, `test_session_context.py`).

## Current Status

**Completed & Verified**
- FastAPI backend endpoints (`/health`, `/chat`, `/voice`, `/session/new`, `/session/{session_id}`).
- Live Langflow v2 RAG connection (`POST /api/v2/workflows`) and response parsing.
- Strict deterministic product filtering module with 10 automated tests.
- In-memory session management and contextual follow-up resolution with 10 automated tests.
- React (Vite) frontend build (`npm run build`).
- Standalone `test_langflow.py` verification script.

**Still Awaiting Integration**
- Wiring the live **STT** HTTP service URL/API key from `stt/` into `.env`.
- Wiring the live **LLM** and **TTS** HTTP service URLs/API keys from `llm and voice response/` into `.env`.
- Deduplicating/expanding Astra DB records so Langflow returns a broader set of distinct candidates per query (currently limited to retrieved chunks).
- Testing Roman-script Tanglish pronunciation once the live TTS service is connected.

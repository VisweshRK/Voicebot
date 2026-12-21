# Demo Readiness Guide — AI Furniture Sales Assistant

## Current Readiness Classification
**`READY WITH LIMITATIONS` (Text + Langflow RAG Demo)** / **`NOT READY` (Full Local Voice + Qwen3 Demo until external URLs/weights are configured)**

## Active Startup Procedure

### 1. Langflow RAG (Docker — port `7860`)
```powershell
docker compose up -d
```
Verify: `python test_langflow.py`

### 2. FastAPI Backend (port `8001`)
```powershell
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```
Health check: `http://localhost:8001/health`

### 3. React Frontend (port `5173`)
```powershell
cd frontend
npm.cmd run dev
```
Open: `http://localhost:5173`

*(Optional — Voice STT service, port `8002` to avoid colliding with backend `8001`):*
```powershell
cd stt
python -m uvicorn service:app --host 0.0.0.0 --port 8002
```

## Required `.env` Variables
See `.env.example` (never commit `.env`):
- **Already configured:** `LANGFLOW_BASE_URL`, `LANGFLOW_FLOW_ID`, `LANGFLOW_API_KEY`, `LANGFLOW_SUPERUSER_PASSWORD`
- **To enable LLM replies:** `LLM_API_FORMAT` (`openai` or `llm_tts`), `LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL`
- **To enable Voice:** `STT_API_URL=http://localhost:8002/transcribe`, `STT_TEXT_FIELD=normalized_text`, `TTS_API_URL`, `TTS_API_KEY`
- **Optional Demo CSV Supplement (synthetic data only!):** `USE_LOCAL_CATALOGUE_FALLBACK=true` *(set `false` once Astra DB duplicates are removed)*

## Working Features
- Text chat in **English, Tanglish, and Tamil script** with typo/slang normalization.
- Session-based memory (category, budget, colour, negated colours, material, seating, dimensions, previous/current products, comparison).
- Exact deterministic filtering (never returns over-budget or unavailable items).
- Safety handling (out-of-scope redirect, calm rude-input response, prompt-injection refusal).
- LLM response grounding guard + 1 corrective retry + deterministic fallback.
- Frontend per-service health pills (`API`, `RAG`, `LLM`, `STT`, `TTS`), product cards, comparison table, and voice button UI.
- 61/61 automated tests passing + clean Vite production build.

## Known Limitations
1. Live Astra DB currently returns duplicate `SF004` chunks until re-ingested/deduplicated (toggle `USE_LOCAL_CATALOGUE_FALLBACK=true` only if you want full synthetic CSV coverage during the demo, and clearly state it is **demonstration data**).
2. `STT_API_URL`, `LLM_API_URL`, and `TTS_API_URL` are currently unset — until configured, the frontend badges accurately show `OFF` and backend uses deterministic grounded replies.
3. In-memory session state resets when FastAPI restarts.

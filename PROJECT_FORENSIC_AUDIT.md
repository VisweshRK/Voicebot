# Forensic Audit Report — AI Furniture E-commerce Voice Sales Assistant

- **Audit Date:** 2026-12-21
- **Repository Root:** `C:\Users\Kishore kalkin\OneDrive\Documents\furniture-ai-assistant`
- **Audit Scope:** Audit-only (no source files, configs, prompts, env vars, or dependencies modified)
- **Client Demo Readiness:** **NOT READY** (for full end-to-end voice + Qwen + RAG demo)

---

## A. Executive Summary

The repository contains **three completely disconnected subsystems** that pass their own isolated unit/scenario tests but **have never been wired together at runtime**:

1. **`backend/` + `frontend/`** — A FastAPI orchestrator and React UI that calls external HTTP services via `LANGFLOW_BASE_URL`, `STT_API_URL`, `LLM_API_URL`, and `TTS_API_URL`.
2. **`stt/`** — Person 1's standalone local STT FastAPI server (`SraVaani-1.0` / `faster-whisper`) that is **not running** and **collides on port `8001`** with `backend/`.
3. **`llm and voice response/`** — Person 2's (`Anbu`) standalone Python library/CLI (`llm_tts`, targeting `Qwen3-1.7B-Q4_K_M.gguf` via `llama-server` / Ollama + `IndicF5` / `edge-tts` / SAPI). It has **no HTTP server**, **no local model weights (`models/` absent)**, **no `llama-server.exe` (`tools/` absent)**, and was evaluated against a **different synthetic catalogue (`sample_products.json`)** than the backend/Langflow catalogue (`synthetic_furniture_catalogue.csv`).

### Most Likely Root Causes of Irrelevant / Poor Responses
1. **Unconnected Qwen LLM & STT/TTS:** `.env` only configures Langflow (`LANGFLOW_BASE_URL`, `LANGFLOW_FLOW_ID`, `LANGFLOW_API_KEY`). `STT_API_URL`, `LLM_API_URL`, and `TTS_API_URL` are **all unset**, so `backend/` silently falls back to minimal regex extraction (`rule_based_extract_intent`) and static templates (`_build_grounded_fallback_reply`). Any debugging done inside `llm and voice response/llm_tts/` has **zero effect** on `backend/`.
2. **Duplicate & Truncated Astra DB Retrieval (`number_of_results = 4`):** In the live Langflow v2 test (`test_langflow.py`), querying `"Show me a sofa"` returned **4 duplicate chunks of a single product (`SF004` — Oakline Wooden Sofa, ₹27,999)**. Because strict Python filtering only sees the candidates returned by Langflow, **every sofa under ₹20,000 (`SF001`, `SF002`) is invisible** to the filter.
3. **Catalogue & Schema Divergence:** Three incompatible catalogues/formats exist (`data/synthetic_furniture_catalogue.csv` IDs `SF001`–`ST005` with blank `image_url`, Astra DB duplicates of `SF004` with a mismatched two-seater AI image URL, and `llm and voice response/llm_tts/sample_data/sample_products.json` IDs `S1`–`S5`, `L1`, `T1`, `T2`).
4. **Zero Tamil-Script / Negation / Dimension Handling in Active Backend:** The active `rule_based_extract_intent()` in `backend/app/services/conversation_service.py` cannot parse Tamil script (`சோபா`, `கட்டில்`), negations (`"grey venam"`), or dimensions (`"180 cm"`).

---

## B. Actual Runtime Architecture

```text
[CUSTOMER (Browser)]
   │
   ▼
[frontend/src/App.jsx]  (NOT currently running — port 5173 closed)
   │  POST http://localhost:8001/chat   (text)
   │  POST http://localhost:8001/voice  (audio/webm via MediaRecorder)
   ▼
[backend/app/main.py -> api/routes.py]  (NOT currently running — port 8001 closed)
   │
   ├── (if /voice) ──► [stt_client.py] ──X── STT_API_URL UNSET
   │                         (stt/service.py is a separate app, NOT imported, NOT running,
   │                          and also defaults to port 8001!)
   │
   ├── [conversation_service.py -> rule_based_extract_intent()]
   │      (LLM_API_URL is UNSET, so llm_client.extract_intent() immediately returns None)
   │      * NO Tamil script regexes
   │      * NO negation parsing
   │      * NO dimension parsing
   │
   ├── [session_service.py]  (in-memory Python dict; resets on server restart)
   │
   ├── [catalogue_client.py] ──► POST http://localhost:7860/api/v2/workflows  [LIVE in Docker]
   │      (Flow 54e6bcb9-d1db-4995-b936-fa44093ed526)
   │      ├── Astra DB Vector Search (collection: furniture_catalogue, number_of_results=4)
   │      ├── Embedding: models/gemini-embedding-001
   │      ├── Reranker: nvidia/llama-3.2-nv-rerankqa-1b-v2
   │      └── Returns result["output"]["text"] -> 4 duplicate SF004 JSON blocks
   │
   ├── [product_filter.py -> apply_strict_filters()]
   │      (Exact Python filtering on ONLY the retrieved candidates; raw_text is NOT passed downstream)
   │
   ├── [llm_client.py -> generate_reply()] ──X── LLM_API_URL UNSET
   │      (llm and voice response/llm_tts/ is NEVER imported, has NO HTTP server,
   │       and lacks models/ + tools/llama-server.exe in this repo)
   │      └── Falls back to static template: _build_grounded_fallback_reply()
   │
   └── (if /voice) ──► [tts_client.py] ──X── TTS_API_URL UNSET
```

### Active Implementations Confirmed
- **Retrieval:** **A. Langflow RAG only** (`POST http://localhost:7860/api/v2/workflows`). No local CSV/BM25 retrieval is executed by `backend/`.
- **Qwen implementation called by `backend/`:** **NONE** (`LLM_API_URL` unset; `llm_tts/` disconnected).
- **STT provider active in `backend/`:** **NONE** (`STT_API_URL` unset; `stt/service.py` disconnected).
- **TTS provider active in `backend/`:** **NONE** (`TTS_API_URL` unset; `llm_tts/tts.py` disconnected).

### Current Live Host State (verified 2026-12-21)
| Port | Service | Status |
|---|---|---|
| `7860` | `furniture-langflow` (Docker) | **UP** (Listening) |
| `8001` | FastAPI backend / `stt/service.py` | **DOWN** |
| `5173` | React Vite frontend | **DOWN** |
| `8081` | `llama-server` (Qwen3-1.7B) | **DOWN** |
| `11434` | Ollama | **DOWN** |

*(Note: unrelated containers `ocuscan-frontend` on `3000` and `ocuscan-backend` on `8000` are running.)*

---

## C. Confirmed Errors

### ERR-001 — Complete Disconnection Between All 3 Subsystems
- **Severity:** **Critical**
- **File paths:** `backend/app/core/config.py`, `backend/app/services/{stt_client,llm_client,tts_client}.py`, `.env`, `llm and voice response/llm_tts/__init__.py`, `stt/service.py`
- **Function / Component:** Runtime service wiring
- **Problematic implementation:** `backend/` communicates solely over HTTP using `STT_API_URL`, `LLM_API_URL`, and `TTS_API_URL`. None of those variables are set in `.env`. Meanwhile, `llm and voice response/llm_tts/` has **zero** HTTP server wrapper (library/CLI only), and `stt/service.py` is never imported or launched alongside `backend/`.
- **Why incorrect:** Changes/fixes made to Qwen prompts, guards, or `stt/normalize.py` have **no effect** on the running FastAPI/React app.
- **Expected behaviour:** A single integrated runtime path connecting STT → backend → Langflow RAG → strict filter → Qwen (`llm_tts`) → TTS → frontend.
- **Evidence:** `Select-String` across `backend/app/` returned **0** matches for `llm_tts`, `sravaani`, `whisper`, `IndicF5`, `edge_tts`, `llama-server`, or `Qwen`. `.env` key audit shows only `LANGFLOW_SUPERUSER_PASSWORD`, `LANGFLOW_SSRF_ALLOWED_HOSTS`, `LANGFLOW_API_KEY`, `LANGFLOW_BASE_URL`, `LANGFLOW_FLOW_ID`.

### ERR-002 — Contract / Schema Mismatch Across Modules
- **Severity:** **Critical**
- **File paths:** `backend/app/services/llm_client.py`, `llm and voice response/llm_tts/schema.py`, `backend/app/services/tts_client.py`, `backend/app/services/stt_client.py`, `stt/service.py`
- **Problematic implementation:**
  - `llm_client.py` posts OpenAI-compatible `{"messages": [...], "temperature": 0.3}` to `LLM_API_URL`. `llm_tts/schema.py` expects `{"user_text": str, "conversation_context": dict, "retrieved_products": list}` and returns `{"assistant_text": str, "needs_clarification": bool}` via Python call.
  - `tts_client.py` expects HTTP JSON (`audio_url`/`audio_base64`) or `audio/*` bytes; `llm_tts/tts.py` returns a local WAV file path string.
  - `stt_client.py` reads `raw_text` (`STT_TEXT_FIELD="raw_text"`) instead of `normalized_text` produced by `stt/normalize.py`.
- **Why incorrect:** Even if URLs were filled in, `backend/` would fail to parse responses or bypass Tamil/Tanglish normalization completely.
- **Expected behaviour:** Aligned request/response contracts (and `STT_TEXT_FIELD=normalized_text` when normalized Tanglish is desired).

### ERR-003 — Astra DB Returns 4 Duplicate Chunks of a Single Product (`SF004`)
- **Severity:** **Critical**
- **File path:** `langflow/Furniture_Catalogue_Rag.json` (`ext:datastax:AstraDBVectorStoreComponent@official-HWsWW`) + live Astra DB collection `furniture_catalogue`
- **Problematic implementation:** `number_of_results = 4` combined with duplicate ingested documents (1 older chunk with `Product Image: nan`, 3 newer chunks with a `cdn.prompthero.com` URL).
- **Why incorrect:** Strict Python filtering can only filter the candidate set returned by Langflow. Returning 4 copies of `SF004` (₹27,999, Brown) causes **every sofa query under ₹20,000** (`SF001`, `SF002`) or for another colour to return **0 matches**.
- **Expected behaviour:** Deduplicated Astra DB collection and higher `number_of_results` (e.g., 10–29) so strict Python filters receive diverse candidates.
- **Evidence:** Live `python test_langflow.py` output (`"Show me a sofa"`) returned 4 JSON blocks, all with `Product ID: SF004`.

### ERR-004 — Missing Local Qwen Model & `llama-server` Binary in Repository
- **Severity:** **Critical**
- **File path:** `llm and voice response/llm_tts/config.py`
- **Problematic implementation:** `_default_model_path()` expects `models/Qwen3-1.7B-Q4_K_M.gguf` and `_default_server_exe()` expects `tools/llama-vulkan/llama-server.exe` (or `llama-cpu`).
- **Evidence:** `Test-Path 'llm and voice response\models'` → **`False`**; `Test-Path 'llm and voice response\tools'` → **`False`**. Neither Ollama (`11434`) nor `llama-server` (`8081`) is running on this machine.

### ERR-005 — Port Collision Between `backend/` and `stt/service.py`
- **Severity:** **High**
- **File paths:** `backend/app/core/config.py` (`BACKEND_PORT=8001`), `stt/service.py` docstring (`uvicorn service:app --port 8001`)
- **Why incorrect:** Both services default to port **`8001`** and cannot run simultaneously without overriding one port.

### ERR-006 — Active Backend Lacks Tamil Script, Negation, and Dimension Parsing
- **Severity:** **High**
- **File path:** `backend/app/services/conversation_service.py` (`rule_based_extract_intent`)
- **Problematic implementation:**
  - All category, colour, material, and seating regexes are ASCII-only English/Tanglish — **zero Tamil Unicode (`\u0B80-\u0BFF`) support**.
  - No negation handling (`"grey venam"`, `"not brown"` sets `colour="grey"` / `"brown"` instead of excluding it).
  - `dimensions` is never extracted by `rule_based_extract_intent`.
- **Why incorrect:** With `LLM_API_URL` unset, Tamil script and negative constraints silently produce wrong filter criteria.

### ERR-007 — Multiple Divergent Catalogues & Mismatched Image Data
- **Severity:** **High**
- **File paths:** `data/synthetic_furniture_catalogue.csv` vs `llm and voice response/llm_tts/sample_data/sample_products.json` vs live Astra DB (`furniture_catalogue`)
- **Evidence:**
  - `data/synthetic_furniture_catalogue.csv`: 29 synthetic products (`SF001`–`ST005`), **all `image_url` values are blank**.
  - Live Astra DB `SF004`: 3-seater `Oakline Wooden Sofa` has an AI-generated URL whose filename explicitly describes a **`two-seater-sofa`**.
  - `sample_products.json`: completely different IDs (`L1`, `S1`–`S5`, `T1`, `T2`) and prices — this is what `llm and voice response/outputs/scenario_report.md` (15/15 PASS) tested against.

### ERR-008 — Ingestion & Retrieval Bundled Inside the Same Langflow Flow
- **Severity:** **Medium**
- **File path:** `langflow/Furniture_Catalogue_Rag.json`
- **Problematic implementation:** `File-M6Wva` (`path=''`, `delete_server_file_after_processing=True`) → `ParserComponent-TWuVK` → `SplitText-J6RRa` (`chunk_size=500`, `chunk_overlap=0`) → `AstraDB.ingest_data` sits in the same flow graph as `ChatInput` → `AstraDB.search_query` → `ChatOutput`.
- **Why incorrect:** Re-running ingestion manually caused duplicate `SF004` inserts, and `chunk_size=500` with `chunk_overlap=0` risks splitting long product records mid-field.

### ERR-009 — Hardcoded Language `"ta"` in `stt/transcriber.py`
- **Severity:** **Medium**
- **File path:** `stt/transcriber.py` (`result()`)
- **Problematic implementation:** Always returns `"language": "ta"` regardless of whether the customer spoke English, Tamil, or Tanglish.
- **Why incorrect:** Downstream `backend/` switches `language_style` to `tanglish` whenever `stt_res.language == "ta"`, even for pure English speech.

### ERR-010 — Frontend Shows `"Backend Online"` Without Surfacing Unconfigured AI Services
- **Severity:** **Medium**
- **File path:** `frontend/src/App.jsx`
- **Problematic implementation:** Status pill only checks `health?.status === "ok"`. Even when `langflow_retrieval`, `stt`, `llm`, and `tts` are all `unconfigured`, the top bar displays a green **`Backend Online`** badge.

### ERR-011 — `llm_tts` Minor Reply Quality Defects Seen in Saved Report
- **Severity:** **Low**
- **File path:** `llm and voice response/outputs/scenario_report.md`
- **Evidence:**
  - Scenario 03 (`llama-server`): `"Ungaloda sir! 3-seater venuma illa Cozy Nest 3-Seater Sofa..."` (awkward Tanglish phrasing).
  - Scenario 10 (`fallback` after 2 guard rejections): `"Sorry sir, ippo bed options edhuvum stock-la illa."` (generalizes *"king size water bed"* into *"no beds in stock"*).

### ERR-012 — `stt/transcriber.py` Silent Fallback from SraVaani to Whisper
- **Severity:** **Medium**
- **File path:** `stt/transcriber.py` (`get_backend()`)
- **Problematic implementation:** If `SraVaani` fails to load (gated HF model, missing token, or not downloaded), it logs an exception and silently falls back to `Whisper` (`small`, `int8`, CPU). Per `stt/TEST_REPORT.md`, SraVaani weights were **never tested**.

---

## D. Suspected Errors (Missing Runtime Evidence)

1. **Astra DB Reranker Behaviour (`nvidia/llama-3.2-nv-rerankqa-1b-v2`):** Configured in `Furniture_Catalogue_Rag.json`. Because all 4 returned chunks were `SF004`, we cannot verify whether the reranker is actively scoring distinct products properly or silently failing/no-oping.
2. **Real Tamil/Tanglish STT Accuracy:** Per `stt/TEST_REPORT.md`, no regional Chennai/Coimbatore/Kanyakumari voice accuracy score has been measured, and no VAD is enabled (background noise can hallucinate text).
3. **Browser `audio/webm` Decoding with `ffmpeg`:** `frontend/VoiceButton.jsx` records browser-default `MediaRecorder` blobs (`audio/webm`); end-to-end decoding via `stt/transcriber.py`'s `ffmpeg` subprocess has not been verified in an integrated run.
4. **Roman-script Tanglish Pronunciation in TTS:** `edge-tts` (`ta-IN-PallaviNeural`) worked in Person 2's report with transliteration enabled, but has not been tested end-to-end from the frontend.

---

## E. Unused or Disconnected Modules

| Path | Status | Notes |
|---|---|---|
| `llm and voice response/llm_tts/*` | **Disconnected** | Never imported by `backend/`. No HTTP server. Missing local `models/` & `tools/`. |
| `stt/*` | **Disconnected** | Never imported or called by `backend/`. Default port `8001` collides with `backend/`. |
| `backend/main.py` | **Unused (0 bytes)** | Empty placeholder; actual entrypoint is `backend/app/main.py`. |
| `backend/context_manager.py` | **Unused (0 bytes)** | Empty placeholder; actual store is `backend/app/services/session_service.py`. |
| `backend/rag.py` | **Unused (0 bytes)** | Empty placeholder; actual client is `backend/app/services/catalogue_client.py`. |
| `requirements.txt` (root) | **Unused (0 bytes)** | Actual backend dependencies are in `backend/requirements.txt`. |
| `MockCatalogueAdapter` in `catalogue_client.py` | **Disabled** | Only runs when `USE_MOCK_CATALOGUE=true`. |

---

## F. Configuration Problems

| Issue | Details |
|---|---|
| Unset integration vars in `.env` | `STT_API_URL`, `LLM_API_URL`, `LLM_MODEL`, `TTS_API_URL`, `CORS_ORIGINS`, `BACKEND_PORT` are all unset. |
| `STT_TEXT_FIELD` default mismatch | `backend/app/core/config.py` defaults to `raw_text` instead of `normalized_text`. |
| Port conflict | Both `backend/` (`BACKEND_PORT=8001`) and `stt/service.py` (`--port 8001`) claim port `8001`. |
| Split dependency files | `backend/requirements.txt`, `stt/requirements.txt`, and `llm and voice response/requirements.txt` are separate and un-unified (STT tested on Python 3.14; backend is on Python 3.11). |
| `LANGFLOW_BASE_URL` | Currently configured for local Docker (`http://localhost:7860`); teammates cannot reach localhost unless using ngrok (laptop must stay on) or running their own Docker container via `docker-compose.yml`. |

*(No secret values printed.)*

---

## G. Root-Cause Analysis (Earliest Failure Points)

1. **Stage 1 — Integration Boundary (Primary):** `backend/` is running in **stub/fallback mode** because neither `stt/` nor `llm_tts/` is exposed as an HTTP service or configured in `.env`.
2. **Stage 2 — Retrieval (Secondary):** Even with Langflow connected, Astra DB returns **4 duplicate copies of `SF004`**, collapsing the candidate pool before `product_filter.py` ever runs.
3. **Stage 3 — Intent Extraction (Tertiary):** With `LLM_API_URL` unset, `rule_based_extract_intent()` handles only simple ASCII Tanglish/English and fails on Tamil script, negations, and dimensions.

> **Fine-tuning verdict:** Do **NOT** fine-tune Qwen. Person 2's own `scenario_report.md` already proved `Qwen3-1.7B-Q4_K_M` passed **15/15 scenarios (136/136 checks)** when given clean candidates and prompts. The problem is **integration + Astra DB duplicates**, not model capability.

---

## H. Prioritized Repair Plan

1. **Deduplicate & expand Astra DB `furniture_catalogue`** *(Unblocks relevant retrieval)*
   - Clear duplicate `SF004` records, re-ingest `data/synthetic_furniture_catalogue.csv` once (29 unique docs), increase `number_of_results` in Langflow from `4` → `15` (or `29`), and verify `python test_langflow.py` returns multiple distinct sofas (`SF001`–`SF006`).
2. **Separate ingestion from retrieval in Langflow** *(Prevents future duplicates)*
   - Save ingestion as a separate flow or disconnect `File-M6Wva` → `AstraDB.ingest_data` from the live query flow.
3. **Fix port collision & wire `stt/`**
   - Run `stt/service.py` on port **`8002`** (`uvicorn service:app --port 8002`), set `STT_API_URL=http://localhost:8002/transcribe` and `STT_TEXT_FIELD=normalized_text` in `.env`.
4. **Expose or integrate `llm_tts/` (Qwen3 + TTS)**
   - Either: **(a)** add a thin FastAPI wrapper around `llm_tts.generate_reply` + `llm_tts.generate_speech` on port `8003` (once `models/` & `llama-server.exe` or Ollama are present), **or (b)** point `LLM_API_URL` at an OpenAI-compatible cloud/local endpoint (Groq, Gemini, or Ollama `qwen3:1.7b`) for the morning demo!
5. **Add a clean `raw_text` passthrough + negation/Tamil-script handling** (if keeping rule-based fallback).
6. **Surface individual service health pills in `frontend/src/App.jsx`** and start `backend` (`8001`) + `frontend` (`5173`).

---

## I. Client Demonstration Readiness

**Classification: `NOT READY`** (for a full voice + Qwen + RAG demo right now).

- **What works right now:** Isolated Langflow v2 connection (`7860`), strict Python filter unit tests (10/10), session/follow-up unit tests (10/10), API unit tests (16/16), React production build (`npm run build`).
- **What blocks the live demo:** `backend/`, `frontend/`, `stt/`, and `llm_tts/` are not running or connected; `LLM_API_URL` / `STT_API_URL` / `TTS_API_URL` are unset; Astra DB returns only duplicate `SF004` chunks; local Qwen GGUF model files are absent on this laptop.

---

## J. Diagnostic Test Matrix & Post-Repair Regression Plan

| # | Scenario | Input Example | Expected Behaviour | Primary Failure Point Today |
|---|---|---|---|---|
| 1 | Tamil-script enquiry | `"எனக்கு ஒரு சோபா வேணும்"` | Recognizes `category=sofa`, returns distinct sofas | `rule_based_extract_intent` lacks Tamil script |
| 2 | Romanized Tanglish | `"Bro enakku oru sofa venum"` | Recognizes `sofa`, asks budget/seating | Astra DB returns only `SF004` |
| 3 | English enquiry | `"Show me a 3 seater sofa"` | Replies in English with 3-seaters | `stt` hardcodes `language="ta"` |
| 4 | Budget enquiry | `"20k kulla sofa venum"` | Returns only `SF001` (₹18,999), `SF002` (₹12,999) | Astra DB returns only `SF004` (₹27,999) |
| 5 | Colour enquiry | `"White colour la kaatu"` | Matches only white products | `SF004` is Brown; white items not retrieved |
| 6 | Dimensions enquiry | `"180 cm width kulla sofa"` | Extracts & filters `dimensions` | `rule_based_extract_intent` ignores dimensions |
| 7 | Comparison | `"Indha rendu la edhu better?"` | Compares 2 previously displayed items | Works in unit test; needs ≥2 distinct retrieved items |
| 8 | Cheaper alternative | `"Idha vida cheaper ah irukka?"` | Strictly cheaper product or honest refusal | Needs multiple distinct candidates |
| 9 | Unavailable product | `"Out of stock bed venum"` / `"water bed"` | Honest unavailability, no hallucination | `llm_tts` fallback over-generalized in Scenario 10 |
| 10 | Previous product ref | `"Show me the previous product"` | Recalls `previous_product_id` | Works in `session_service.py` unit test |
| 11 | Out-of-scope question | `"Who is the PM of India?"` | Politely redirects to furniture | Requires live LLM / intent router |
| 12 | Voice (Tamil) | Tamil audio clip | STT → normalized → RAG → filter → LLM → TTS | `STT_API_URL` unset, port `8001` conflict |
| 13 | Voice (Tanglish) | Tanglish audio clip | STT → normalized → RAG → filter → LLM → TTS | `STT_API_URL` unset; `raw_text` vs `normalized_text` |
| 14 | Misspelled Tanglish | `"ennaku 3 seeter soppa"` | Fuzzy match / LLM handles typo | Needs `stt/normalize.py` or live LLM |
| 15 | Regional slang | `"kammi rate la gethu sofa"` | Understands cheap + stylish preference | Needs live LLM (`LLM_API_URL`) |

### Minimum Regression Suite Before Demo
1. `python test_langflow.py` → must return **≥ 3 distinct sofa IDs** (not duplicate `SF004`).
2. `python -m pytest backend\tests -v` → **36/36 pass**.
3. Live `GET http://localhost:8001/health` → `langflow_retrieval`, `llm` (and `stt`/`tts` if voice demoed) show `status: "ok"`.
4. Live end-to-end browser test on `http://localhost:5173`: `"20k kulla sofa venum"` → `"Three seater"` → `"Vera colour irukka?"` → `"Indha rendu la edhu better?"`.

# Architecture Notes (Phase 0 Recon)

> Generated on branch `fix/validation-pass` from the actual running codebase (no secrets included).

## 1. Live Service Topology

| Service | Default Port | Technology | Status in Current Env |
|---|---:|---|---|
| Frontend | `5173` | React 18 + Vite 6 (`frontend/`) | **Live** (`npm run build` green) |
| Backend Orchestrator | `8000` *(README says `8001`)* | FastAPI + Uvicorn (`backend/app/`) | **Live** (`GET /health` → `200 ok`) |
| STT Service | `8001` | FastAPI + `ARTPARK-IISc/SraVaani-1.0` + `ffmpeg 9.1` (`stt/`) | **Live** (`Whisper small` also cached) |
| Anbu / Pallavi LLM + TTS | `8002` | Stdlib `ThreadingHTTPServer` (`llm_tts.service`) wrapping `Qwen3-1.7B` (`llama-server` on `8081`) + Edge TTS `ta-IN-PallaviNeural` | **Live** |
| Langflow v2 RAG | `7860` | Docker `langflowai/langflow:latest` (`furniture-langflow`) → Astra DB (`furniture_catalogue`) + Google Embeddings | **Live** (`number_of_results=60`) |

## 2. Actual Request Flows

### `POST /chat` (`backend/app/api/routes.py` → `ConversationService.handle_message`)
1. Validates non-empty `user_message`.
2. Calls `SessionService.get_or_create(session_id)` (in-memory Python `dict`; resets on restart; no TTL).
3. Calls `LLMClient.extract_intent()`:
   - In **Anbu mode** (`LLM_API_URL` ends with `/reply`), returns `None` immediately and falls back to `rule_based_extract_intent()` in `conversation_service.py`.
   - In **OpenAI mode**, calls `POST {LLM_API_URL}` with `INTENT_SYSTEM_PROMPT`.
4. Calls `_apply_intent_to_session(session, intent)` — handles topic changes, budget/colour/material/seating/dimensions/availability updates, and constraint removal.
5. Fast-path greeting only when `intent == "greeting"` and `not session.preferred_category`.
6. Follow-ups: `previous` and `compare` (`len(session.last_products) >= 2`) read from `session_service`.
7. Otherwise builds `retrieval_query` and calls `CatalogueClient.retrieve()` → `POST {LANGFLOW_BASE_URL}/api/v2/workflows` with `x-api-key` (uses `requests.post` via `asyncio.to_thread` — check `catalogue_client.py` in Phase 1).
8. Applies strict Python filters (`apply_strict_filters()` in `product_filter.py`): category, max_price, colour + synonyms, exclude_colours, material, seating_capacity, dimensions, available_only.
9. Builds structured `conversation_context` (`customer_preferences`, `current_product`, `previous_products`, `conversation_intent`) and calls `LLMClient.generate_reply()`:
   - In **Anbu mode**: `POST http://127.0.0.1:8002/reply` with `{user_text, conversation_context, retrieved_products}`.
   - If `llm_res.play` is in `{"out_of_scope", "memory_recall", "order_tracking", "greeting", "repeat"}`, clears `products = []` and `comparison_mode = False`.
   - On LLM error/unconfigured, falls back to `_build_grounded_fallback_reply()` **and appends the error string to `warnings`**.
10. Saves user/assistant turns (capped at `MAX_HISTORY_TURNS * 2` messages) and returns `ChatResponse`.

### `POST /voice` (`backend/app/api/routes.py`)
1. Reads uploaded audio bytes.
2. Calls `STTClient.transcribe()` → `POST http://127.0.0.1:8001/transcribe` with multipart `audio`, `session_id`, and `use_hints=true`. Extracts `normalized_text` (configurable via `STT_TEXT_FIELD`).
3. If `stt_res.status != "ok"` or empty text, skips RAG/LLM/TTS and returns a `VoiceResponse` with `needs_clarification=True`, `warnings`, and `audio.available=False`.
4. Reuses `ConversationService.handle_message()` (same as `/chat`).
5. Calls `TTSClient.synthesize()` → `POST http://127.0.0.1:8002/tts` with `{text, session_id, language}`. Receives `audio/wav` bytes, base64-encodes them into `AudioInfo`. Failures append to `warnings` and never discard text.
6. Frontend (`frontend/src/App.jsx`) auto-plays `audio` silently in the background (inline `<audio controls>` bar removed per user request).

## 3. Environment Variables (`backend/app/core/config.py`)

| Env Var | Code Default | Live `.env` Status |
|---|---|---|
| `BACKEND_HOST` | `0.0.0.0` | `0.0.0.0` |
| `BACKEND_PORT` | `8000` *(updated from `8001`)* | `8000` |
| `LOG_LEVEL` | `INFO` | `INFO` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | same |
| `LANGFLOW_SUPERUSER_PASSWORD` | *(docker-compose)* | `[SET, MASKED]` |
| `LANGFLOW_BASE_URL` | `""` | `http://localhost:7860` |
| `LANGFLOW_FLOW_ID` | `""` | `be1a7ff7-abbf-435b-854a-3b3917085c8f` |
| `LANGFLOW_API_KEY` | `""` | `[SET, MASKED]` |
| `LANGFLOW_TIMEOUT_SEC` | `30.0` | `30` |
| `USE_MOCK_CATALOGUE` | `false` | `false` |
| `STT_API_URL` | `""` | `http://127.0.0.1:8001/transcribe` |
| `STT_API_KEY` | `""` | `[NOT SET]` (local service) |
| `STT_TIMEOUT_SEC` | `20.0` | `20` |
| `STT_TEXT_FIELD` | `normalized_text` *(updated from `raw_text`)* | `normalized_text` |
| `STT_LANGUAGE_FIELD` | `language` | `language` |
| `STT_STATUS_FIELD` | `status` | `status` |
| `LLM_API_URL` | `""` | `http://127.0.0.1:8002/reply` |
| `LLM_API_KEY` | `""` | `[NOT SET]` (local service) |
| `LLM_API_MODE` | `auto` | `auto` |
| `LLM_MODEL` | `""` | `""` |
| `LLM_TIMEOUT_SEC` | `60.0` | `60` |
| `TTS_API_URL` | `""` | `http://127.0.0.1:8002/tts` |
| `TTS_API_KEY` | `""` | `[NOT SET]` (local service) |
| `TTS_TIMEOUT_SEC` | `30.0` *(code default `20.0`)* | `30` |
| `MAX_HISTORY_TURNS` | `12` | `12` |

## 4. Discrepancies Between `README.md` and Actual Code / Live Stack

1. **Integration status:** `README.md` says STT, LLM, and TTS are *"still awaiting integration"*. In this working tree, all three are **integrated and live** (`stt/` on `8001`, `llm_tts.service` on `8002`, local Docker Langflow on `7860`).
2. **Backend port:** `README.md` specifies port `8001`, which collides with `stt/service.py` (also `8001`). Working tree moves `backend/` to `8000` and updates `frontend/src/services/api.js` and `.env.example`.
3. **Health check depth:** `GET /health` only checks whether URLs/keys are **configured** in `.env` — it does **not** actually ping `stt/`, `llm_tts.service`, or `langflow`. A stopped service still reports `status: "ok"` in `/health` (**potential silent-misleading health check**).
4. **RAG retrieval `k` and duplicates:** Exported `langflow/Furniture_Catalogue_Rag.json` sets `number_of_results: 4` and Astra DB contains duplicate records of the same products. Our local Docker flow was patched to `number_of_results: 60` so all 5 study tables return; the exported JSON in git still has `4`.
5. **STT field:** `README.md` / original config defaulted `STT_TEXT_FIELD=raw_text`, while SraVaani outputs Tamil script in `raw_text` and romanized Tanglish in `normalized_text`.
6. **Fallback behaviour when services are missing/down:**
   - **STT missing/down:** returns `VoiceResponse` with `stt_status="unconfigured"|"error"`, explicit `warnings`, `audio.available=False` (NOT silent).
   - **LLM missing/down:** falls back to `_build_grounded_fallback_reply()` — adds `warnings` only on `error`, **NOT on `unconfigured` (potential silent fallback!)**.
   - **TTS missing/down:** returns `audio.available=False`, `audio.error=...`, and appends to `warnings` (NOT silent).
   - **Langflow missing/down:** returns `retrieval_source="unavailable"` and error in `warnings` (NOT silent; never silently uses mock catalogue).
7. **Unnecessary RAG call on non-shopping turns:** `conversation_service.py` currently calls Langflow RAG **before** asking Anbu `/reply`, so even identity/off-topic/memory-recall turns incur full Astra DB retrieval latency (though stray product cards are now cleared afterwards).
8. **Session storage:** In-memory dict only — resets on restart, unsafe for multi-worker deployments, no TTL/eviction of `product_cache` or `displayed_product_ids` or old sessions (**unbounded growth** across sessions).
9. **Empty stub files:** `backend/context_manager.py`, `backend/main.py`, `backend/rag.py` exist as 0-byte leftover files.

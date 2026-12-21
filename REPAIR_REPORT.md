# Repair Report — AI Furniture E-commerce Voice Sales Assistant

- **Date:** 2026-12-21
- **Reference:** `PROJECT_FORENSIC_AUDIT.md`
- **Strategy:** Minimal, traceable repairs preserving existing architecture, data, and Git history. No fine-tuning performed.

## Defects Repaired

| Audit ID | Defect | Fix Applied | File(s) Modified |
|---|---|---|---|
| **ERR-002** | `STT_TEXT_FIELD` defaulted to `raw_text`, bypassing `stt/normalize.py` | Changed default to `normalized_text` with fallback to `raw_text` / `text` | `backend/app/core/config.py`, `backend/app/services/stt_client.py` |
| **ERR-002** | `llm_client.py` only supported OpenAI `/chat/completions`, incompatible with Person 2's `llm_tts` contract | Added `LLM_API_FORMAT` (`openai` \| `llm_tts`) support + `_post_llm_tts_contract()` | `backend/app/core/config.py`, `backend/app/services/llm_client.py` |
| **ERR-003 / ERR-008** | Langflow export used `number_of_results=4` and `chunk_size=500` (causing duplicate `SF004` starvation) | Raised `number_of_results` to `20` and `chunk_size` to `1200` in repo export; added opt-in `USE_LOCAL_CATALOGUE_FALLBACK=false` synthetic demo CSV supplement (clearly tagged `langflow+local_demo_csv`, never silent) | `langflow/Furniture_Catalogue_Rag.json`, `backend/app/services/catalogue_client.py`, `backend/app/core/config.py` |
| **ERR-005** | Port collision: `stt/service.py` and `backend/` both defaulted to `8001` | Updated `stt/service.py` run target to `--port 8002` | `stt/service.py` |
| **ERR-006** | `rule_based_extract_intent` lacked Tamil script, negation, dimension, typo/slang, out-of-scope, rude, and prompt-injection handling | Added `normalize_tamil_tanglish()` (reusing `stt/furniture_lexicon.json` terms), negation-aware colour exclusion (`grey venam`, `not brown`), dimension extraction (`under 180 cm`), polite out-of-scope/rude/security guards, and forwarded `original` + `normalized` + `extracted_intent` + `max_price` to `llm_client.generate_reply()` | `backend/app/services/conversation_service.py` |
| **ERR-009** | `stt/transcriber.py` hardcoded `"language": "ta"` even for English speech | Added `_detect_language()` checking Tamil Unicode range (`\u0B80-\u0BFF`) | `stt/transcriber.py` |
| **ERR-010** | Frontend only displayed `"Backend Online"` even when RAG/LLM/STT/TTS were unconfigured | Added compact `API`, `RAG`, `LLM`, `STT`, `TTS` status pills with hover details | `frontend/src/App.jsx`, `frontend/src/styles.css` |
| **Guard** | No hard-constraint validation on LLM output inside `backend/` | Added `validate_llm_reply()` (prompt leakage, over-budget/ungrounded prices, false availability on `Out of Stock` items) + 1 controlled corrective retry before deterministic fallback | `backend/app/services/llm_client.py` |
| **Config** | `.env.example` lacked new safe config keys | Updated root and `backend/.env.example` with `USE_LOCAL_CATALOGUE_FALLBACK`, `LLM_API_FORMAT`, `STT_TEXT_FIELD=normalized_text`, and `STT_API_URL=http://localhost:8002/transcribe` | `.env.example`, `backend/.env.example` |

## Remaining Defects / External Dependencies (Cannot Be Fixed in Code Alone)

1. **Live Astra DB duplicate `SF004` chunks:** Re-importing `langflow/Furniture_Catalogue_Rag.json` and deduplicating the Astra DB collection `furniture_catalogue` must be performed inside Astra DB / Langflow UI.
2. **Local Qwen3 GGUF weights & `llama-server.exe` absent:** `llm and voice response/models/` and `tools/` are not present in this repository. Either copy them onto the demo machine or configure `LLM_API_URL` to an OpenAI-compatible cloud/local endpoint (Groq, Gemini, or Ollama `qwen3:1.7b`).
3. **Live STT / TTS services not yet running:** `STT_API_URL` and `TTS_API_URL` are unset in `.env`.
4. **SraVaani gated weights untested:** Per `stt/TEST_REPORT.md`, `ARTPARK-IISc/SraVaani-1.0` was not downloaded or accuracy-tested.
5. **Mismatched `SF004` image URL in Astra DB:** Live Astra DB stores a `cdn.prompthero.com` URL referencing a two-seater sofa for a 3-seater product; CSV rows have blank `image_url`.

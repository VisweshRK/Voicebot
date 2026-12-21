# Repository reconnaissance

## Real failure recordings

No real speaker transcripts or audio were supplied. No real failures are available to quote. Collect consented examples with the spoken reference, raw and normalized STT, and the assistant response before interpreting regional accuracy.

## Observed flow before changes

The React client posts `{"session_id":"…","user_message":"…","language":null}` to `/chat`. It posts multipart `session_id` and `audio` to `/voice`. The backend sends multipart `audio`, `session_id`, and `use_hints=true` to STT. STT returns an object shaped like `{"raw_text":"…","normalized_text":"…","language":"ta","duration_ms":1200,"latency_ms":850,"status":"ok"}`. The numbers here illustrate the schema only.

The original STT client selected `STT_TEXT_FIELD`, default `normalized_text`, and the route passed that value to the conversation service. It could fall back to `text`. The updated client retains raw and normalized values separately and sends the selected normalized value into the conversation.

Originally the conversation service attempted LLM intent extraction first, retrieved Langflow v2 output with `{"flow_id":"…","input_value":"…"}`, parsed `output.text`, applied Python filters, then generated a reply. The OpenAI-compatible request uses `{"model":"…","messages":[{"role":"system","content":"…"},{"role":"user","content":"…"}],"temperature":0.3}`. The optional Anbu `/reply` adapter uses `{"user_text":"…","conversation_context":{},"retrieved_products":[]}`. TTS receives `{"text":"…","session_id":"…","language":"ta"}` and accepts audio bytes or a JSON audio response. `/voice` returns the chat response plus `recognized_text`, `detected_language`, `stt_status`, and `audio`.

The original root environment advertised backend 8000, STT 8001 and Anbu 8002. The frontend API defaulted to 8000. The new example uses backend 8001, STT 8002, TTS 8003, Ollama 11434, frontend 5173 and optional Langflow 7860. The Anbu bridge exposes both `/reply` and `/tts`; the local default uses Ollama directly for the LLM and the bridge for TTS.

## Wiring and dependencies

The default retriever now reads the catalogue CSV and ranks filtered records with BM25. Langflow remains an optional adapter and its Astra/Gemini workflow requires external setup. The local path uses no embedding model. The existing STT implementation loads cached SraVaani or Whisper; only Whisper was loaded during this work. Windows SAPI was exercised locally. SAPI voice quality and Tamil pronunciation require a human listener. The bridge's Edge backend requires internet and is excluded by `TTS_BACKEND=sapi-only`.

## Measurements

The original backend suite passed 41 tests. A synthetic Windows SAPI clip saying “Show me a sofa” produced normalized text `show me a sofa` with cached Whisper. The first call took 5,101 ms including model loading and conversion. A full local voice turn on alternate ports returned five products and WAV audio. This is one synthetic English clip and cannot establish Tamil recognition accuracy.

The original Langflow path had no measured live retrieval baseline. The first local 40-query run scored recall@5 0.967, precision@5 0.395 and zero constraint violations. The query “white dining chair” was classified as dining table. The final local run scored 0.992, 0.400 and zero violations. Typed filter checks passed 25 of 25 scripts. The evaluation does not measure live LLM quality or real speaker STT.

## Remaining work

Customer onboarding, order creation, WhatsApp handoff and tracking are not integrated. Privacy enforcement and its text/voice tests remain unimplemented. Live Qwen 1.7B and 4B comparisons and local E5 inference were completed. No real WhatsApp provider or real-speaker pronunciation evaluation was verified.

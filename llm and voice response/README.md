# AI Furniture Voice Sales Assistant — Person 2 deliverable (`llm_tts`)

Person 2 (LLM & Voice Response Engineer) module for the **AI Furniture Voice Sales Assistant** project.
It turns a customer's Tanglish message (plus conversation context and retrieved products) into a short,
polite Roman-script Tanglish sales reply using a **local Qwen3-1.7B** model, and speaks that reply as a
playable **WAV** file (IndicF5 when available → Edge TTS Tamil neural voice → Windows SAPI → text-only fallback).

Everything is importable as a Python package (`import llm_tts`) and runnable as a CLI
(`python -m llm_tts ...`). STT (Person 1) and RAG / session backend / website (Person 3) plug in through the
frozen contracts described below.

| Check | Result |
|---|---|
| Unit + integration tests (`pytest -q`) | **503 passed, 5 skipped** (live LLM tests are opt-in; 1 edge-tts network test included) |
| Live scenario run (`python -m llm_tts scenarios`) | **15/15 scenarios, 16/16 turns, 136/136 checks**, 16/16 WAV replies via Edge TTS |
| Live LLM first-pass acceptance | **11/14** model turns accepted on the first attempt in the saved run (12 repaired by the guard retry / 2 replaced by the rule-based fallback; this varies roughly 11–13/14 between runs because of sampling) |
| Live latency (Qwen3-1.7B Q4_K_M, Vulkan, integrated GPU) | avg **2.05 s**/LLM reply (max 3.62 s; cold start ~10–15 s) — see [`outputs/scenario_report.md`](outputs/scenario_report.md) |
| Offline rule-based fallback run | 15/15 scenarios, 16/16 turns, 120/120 checks, 0 LLM calls |
| IndicF5 (`ai4bharat/IndicF5`) | Adapter implemented + auto-detected; **not run live here** (gated HF model, no token, `torch`/`transformers` not installed, no Tamil reference clip). Edge TTS is the working default. |

---

## 1. Folder layout

```
llm_tts/                    Person 2 package (this deliverable)
  __init__.py               public API + __version__
  __main__.py               CLI: status | ask | speak | chat | scenarios
  config.py                 all settings, overridable through environment variables
  schema.py                 LLMReply / LLMResult (contract objects)
  formatting.py             INR price formatting, text helpers
  prompt.py                 system prompt + few-shot examples + context/history formatting
  sales_play.py             deterministic per-turn sales reasoning ("SALES NOTE", 18 play kinds)
  fallback.py               deterministic rule-based Tanglish replies (safety net)
  guard.py                  grounding / style guard that validates and repairs LLM output
  llm.py                    backends (llama-server, Ollama, rule fallback), SalesLLM, streaming
  tanglish.py               Roman Tanglish -> Tamil script transliteration for TTS
  tts.py                    TTS backends (IndicF5, Edge TTS, SAPI), TTSService, cache
  streaming.py              SentenceSplitter, merge_wavs, StreamingVoicePipeline (text + voice)
  demo_session.py           demo-only stand-in for Person 3: SampleCatalogue + ConversationSession
  scenario_runner.py        10 roadmap scenarios + 5 bonus scenarios, report writer
  sample_data/sample_products.json   12-product demo catalogue
tests/                      pytest suite (503 tests + 5 opt-in live tests)
outputs/
  scenario_report.md/.json  latest live scenario report
  audio/scenarios/          16 scenario WAV files (generated)
  audio/tts_cache/          TTS cache (generated)
  logs/                     llama-server logs
models/                     local GGUF weights (not committed)
tools/llama-vulkan, tools/llama-cpu   bundled llama.cpp b13542 server binaries (not committed)
requirements.txt            runtime + dev dependencies
pytest.ini                  testpaths, markers (live, network)
.gitignore
```

> `demo_session.py` is **only a stand-in** so the CLI, scenario runner and tests can work without Person 3.
> It is not a real retriever. Person 3 should pass their own `conversation_context` and `retrieved_products`
> into the contracts below.

---

## 2. Quick start (Windows PowerShell)

```powershell
$env:PYTHONUTF8 = "1"          # needed for Tamil script in the console

# What is configured / available right now?
.venv\Scripts\python.exe -m llm_tts status

# One turn (text only; real Qwen3-1.7B via the bundled llama-server, auto-started)
.venv\Scripts\python.exe -m llm_tts ask "Oru sofa venum"

# One turn with context + products, speaking the WAV reply
.venv\Scripts\python.exe -m llm_tts ask "Three seater venum" `
    --context '{\"category\":\"sofa\",\"budget\":20000}' `
    --products @llm_tts\sample_data\sample_products.json `
    --speak --out outputs\audio\output_audio.wav

# Text -> WAV only (uses the TTS fallback chain, default output: outputs\audio\output_audio.wav)
.venv\Scripts\python.exe -m llm_tts speak "Vanakkam sir! Ungalukku enna furniture venum?"

# Interactive demo chat with the sample catalogue (/help, /reset, /context, /speak on|off)
.venv\Scripts\python.exe -m llm_tts chat
.venv\Scripts\python.exe -m llm_tts chat --speak

# Roadmap scenarios -> outputs\scenario_report.md/.json + 16 WAVs
.venv\Scripts\python.exe -m llm_tts scenarios
.venv\Scripts\python.exe -m llm_tts scenarios --no-speak --only 5,8,10   # fast subset, text only

# Tests (offline, deterministic; the one real Edge TTS test is the only one using the network)
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest -q -m "not network"     # skip the live Edge TTS network test
$env:LLM_TTS_LIVE = "1"; .venv\Scripts\python.exe -m pytest -m live -q   # opt-in live Qwen3 tests
```

Without activating the environment, use `.venv\Scripts\python.exe`; if the venv is activated, `python` works.
The CLI also reconfigures its stdout/stderr to UTF-8, but `PYTHONUTF8=1` is recommended for ad-hoc scripts
that print Tamil script or Tanglish quotes on Windows.

---

## 3. Frozen contracts (roadmap §8)

### 3.1 LLM contract

```python
from llm_tts import generate_reply, stream_reply

# Input
reply: dict = generate_reply(user_text, conversation_context, retrieved_products)
# Output is EXACTLY:
# {"assistant_text": str, "needs_clarification": bool}
```

| Field | Type | Meaning |
|---|---|---|
| `user_text` | `str` | Customer message (Tanglish Roman script; may be empty/unclear from STT) |
| `conversation_context` | `dict` | Session state from Person 3, e.g. `budget`, `category`, `seating`, `colour`, `style`, `current_product`, `previous_products`, `history` |
| `retrieved_products` | `list[dict]` | Products returned by Person 3's RAG/retriever. Typical keys: `id`, `name`, `category`, `description`, `price`, `colour`, `material`, `dimensions`, `seating_capacity`/`seating`, `availability` |
| `assistant_text` | `str` | Short (1–3 sentences) polite casual Tanglish reply, calls the customer "sir" |
| `needs_clarification` | `bool` | `True` → the assistant is asking the customer for missing info / confirmation / to repeat |

`stream_reply(...)` yields the same reply as a stream of events and **always ends with a `final` event**:

| Event | Shape | Meaning |
|---|---|---|
| `token` | `{"type": "token", "text": "..."}` | Incremental reply text (safe to display immediately) |
| `reset` | `{"type": "reset", "text": "..."}` | Discard all text/audio shown so far and replace it with `text` (the guard rejected the draft) |
| `final` | `{"type": "final", "assistant_text": str, "needs_clarification": bool, "backend": str, "latency_s": float, "first_token_s": float\|None, "used_fallback": bool, "error": str\|None, "play": str, ...}` | Authoritative reply. May also include `attempts`, `repaired`, `guard_fallback`, `rejected` |

`backend` is one of `llama-server`, `ollama`, `guard` (unclear-speech reply, no LLM call, `attempts=0`), or
`fallback` (deterministic rule-based reply). Extra diagnostic keys never appear in `generate_reply()`'s
contract output — use `SalesLLM.generate_reply_detailed()` if you want backend/latency metadata in-process.

### 3.2 TTS contract

```python
from llm_tts import generate_speech

audio_path: str = generate_speech(text)   # -> "outputs/audio/output_audio.wav" (or a cached WAV); "" if TTS failed
```

* Returns a **playable WAV** path (mono 16-bit PCM). If every TTS backend fails, returns `""` — the caller
  must keep showing the text reply (text fallback). It never raises for TTS failures.
* Optional keyword arguments: `voice=...`, `output_path=...`.
* More control: `TTSService().synthesize(text, voice=None, output_path=None, force_backend=None, use_cache=None)`
  returns a `TTSResult` (`text`, `spoken_text`, `audio_path`, `backend`, `voice`, `sample_rate`, `duration_s`,
  `latency_s`, `cached`, `transliterated`, `error`, `ok`) without raising.
* With caching on (default) a repeat of the same text/voice returns the cached WAV path instantly
  (`outputs/audio/tts_cache/<key>.wav` + `.json`); a fresh synthesis is written to `output_path`
  (default `outputs/audio/output_audio.wav`).

### 3.3 Streaming voice pipeline (token streaming + overlapped TTS)

```python
from llm_tts import StreamingVoicePipeline

pipeline = StreamingVoicePipeline()            # default LLM + default TTS (voice="", output_path=None)
for event in pipeline.run(user_text, context, products, output_path="outputs/audio/output_audio.wav"):
    ...
```

Events yielded by `run()` (and `reply_with_voice()` which consumes the whole stream and returns only `final`):

| Event | Shape |
|---|---|
| `token` | `{"type": "token", "text": "..."}` — pass through to the UI as it arrives |
| `sentence` | `{"type": "sentence", "index": int, "epoch": int, "text": str, "audio_path": str, "backend": str, "duration_s": float, "latency_s": float, "cached": bool, "error": str\|None}` |
| `reset` | `{"type": "reset", "text": "..."}` — discard all text and audio produced so far; audio from the old epoch is dropped |
| `final` | `{"type": "final", "assistant_text": str, "needs_clarification": bool, "backend": str, "audio_path": str, "audio_backend": str, "audio_duration_s": float, "audio_sample_rate": int, "audio_error": str\|None, "merged": bool, "voice": str, "sentences": [...], ...}` plus the LLM final keys (`latency_s`, `first_token_s`, `used_fallback`, `error`, `play`, …) |

How it behaves:

* LLM tokens are forwarded immediately. Each completed sentence is sent to a **single background TTS
  worker** while the LLM is still generating the rest of the reply, so voice latency overlaps generation.
* Sentence splitting is abbreviation/decimal aware (`Rs. 18,999`, `1.5k`, `Mr.`, `approx.`) — see
  `SentenceSplitter`.
* `audio_path` in `final` is **one merged WAV** for the whole reply (sentence WAVs resampled to the highest
  sample rate, mixed to mono 16-bit PCM, 0.12 s silence between sentences). It is `""` when TTS is disabled or
  failed; `audio_error` explains why and the text reply stays valid.
* **Text-only mode**: pass `tts=None` (or `StreamingVoicePipeline(llm=llm, tts=None)`); silent `sentence`
  events with `backend="none"` are still emitted and `final.audio_path == ""`.
* A guard reset (`reset` event) increments the epoch, so late audio from the rejected draft is discarded and
  the corrected text is synthesized instead.
* One `StreamingVoicePipeline` may be reused for successive turns; each `run()` spawns and joins its own
  single-thread TTS worker.

---

## 4. How the LLM layer works

### 4.1 Runtime and model choice

`LLM_BACKEND` selects the backend; default `auto` resolves in this order:

1. **`llama-server`** — the bundled `llama.cpp` **b13542** server (`tools/llama-vulkan/llama-server.exe`,
   falling back to `tools/llama-cpu/`), auto-started on `http://127.0.0.1:8081` with `--jinja` when nothing
   is listening and `LLM_SERVER_AUTOSTART=1`. On this machine the Vulkan build runs Qwen3-1.7B Q4_K_M at
   roughly 50–65 tok/s on the integrated GPU. A server that `SalesLLM` started itself is stopped again by
   `SalesLLM.backend.stop_server()`, the module-level `llm_tts.shutdown()`, the CLI, and an `atexit` hook;
   an already-running external server is left alone.
2. **`ollama`** — `OLLAMA_HOST` + `OLLAMA_MODEL` (default `qwen3:1.7b`), thinking disabled (`think: False`).
3. **rule-based fallback** — if neither is reachable and `LLM_ALLOW_FALLBACK=1` (default), every reply comes
   from `llm_tts.fallback.rule_based_reply`. This is also the safety net when a backend call fails at runtime.

Model: **`models/Qwen3-1.7B-Q4_K_M.gguf`** (default, first existing candidate in `config._default_model_path`).
Qwen2.5-1.5B-Instruct was tried and rejected: it answered in English and parroted the customer. Qwen3's
"thinking" mode is **disabled** (`chat_template_kwargs: {"enable_thinking": false}`; Ollama `think: False`),
which keeps replies to ~1–2 s. Override the weights with `LLM_MODEL_PATH`.

### 4.2 Per-turn play + grounding guard (why the replies stay honest)

A 1.7B model cannot be trusted to do budget/colour/size arithmetic and product grounding on its own. So each
turn is handled in three deterministic steps:

1. **`sales_play.analyse_turn(user_text, ctx, products)`** computes a `Play`:
   `kind`, a `SALES NOTE` (facts + which product(s) may be mentioned, exact prices, rules), `must_mention`,
   `allowed_products`, `require_price`, `needs_clarification`, and guard expectations.
   Play kinds: `greeting, clarify, recommend, over_budget, cheaper, no_cheaper, larger, larger_clarify,
   no_larger, colour, colour_clarify, colour_none, recall, recall_none, compare, compare_unavailable,
   unavailable, repeat`.
   Examples: follow-ups such as "idhu" / "adhu" / "second one" / "munnadi kaamicha model" / "vera colour" /
   "idha vida perusa" are resolved against `current_product` and `previous_products` / history.
2. **Prompt** (`prompt.py`): system prompt with the sales persona ("Anbu", calls the customer "sir", 1–3
   short sentences, polite casual Roman-script Tanglish, never invents catalogue facts, uses only the
   supplied `retrieved_products`, resolves follow-ups, asks a clarifying question when needed, asks to repeat
   on unclear speech, never copies offensive slang) + few-shot examples (`final` variant, 5 examples; the
   6-example `with_unavailable` variant is kept only for A/B via `LLM_PROMPT_VARIANT`) + the customer's
   message, conversation context/history, the retrieved product block, and the SALES NOTE. The model only
   has to phrase the note as Tanglish.
3. **Guard** (`guard.py`) validates the generated text: non-empty, Roman script only (`tamil_script`),
   length (`too_long`), no prompt/SALES NOTE leak (`leak`), Tanglish style (`not_tanglish`), required
   questions / refusals / greeting offer, exact price and product grounding, no numbers or product names
   that are not in the supplied data (`invented_number`, `missing_product`, `missing_price`,
   `too_few_products`), never presents a costlier product as cheap (`forbidden_cheaper`), etc. On failure it
   retries **once** with a corrective message; if that also fails, the deterministic `rule_based_reply` is
   used. `needs_clarification` is taken from the play when the play defines it, otherwise from the model.
   Unclear/empty speech (`repeat`) is answered immediately with fixed Tanglish text and **no model call**.

This is why the guard retry / rule fallback appears in the reports: it is the mechanism that keeps a small
local model reliable for prices, budgets and "we don't have that" answers.

---

## 5. TTS layer

### 5.1 Fallback chain

`TTS_BACKEND=auto` (default) tries, in order, skipping any unavailable backend:

| # | Backend | Availability | Output | Notes |
|---|---|---|---|---|
| 1 | **IndicF5** (`ai4bharat/IndicF5`) | Gated HF model + `torch` + `transformers` + reference clip | WAV (24 kHz) | Complete adapter; auto-enabled when requirements are met |
| 2 | **Edge TTS** (`edge-tts`) | Needs internet | MP3 decoded to 24 kHz mono 16-bit PCM WAV via `soundfile` | Default working voice: `ta-IN-PallaviNeural` (Tamil female); `EDGE_TTS_VOICE=ta-IN-ValluvarNeural` (Tamil male); rate/pitch/volume env vars |
| 3 | **Windows SAPI** (`System.Speech` via PowerShell) | Windows only, offline | ~22 kHz mono 16-bit PCM WAV | Only installed **English** voices; Roman Tanglish is read as English (no Tamil SAPI voice installed) |
| 4 | **none** | — | `""` + error | Text reply is kept; `TTS_BACKEND=none` disables speech explicitly |

`TTS_BACKEND` can force the first backend (`indicf5`, `edge-tts`, `sapi`) while still falling back to the
rest, or be `none` to disable speech. The CLI `speak --backend ...` and `TTSService.synthesize(force_backend=...)`
do the same per call. Any backend failure (exception, missing file, zero-length audio) moves on to the next
backend and is recorded; `TTSResult.backend` names the one that succeeded.

`python -m llm_tts status` prints each backend, whether it is available, the voice, and the **exact** reason
when it is not (e.g. `missing Python packages: torch, transformers`, `Hugging Face token missing: ...`,
`no reference clip configured: ...`).

### 5.2 IndicF5 spirit — evaluation and status

* The adapter (`IndicF5Backend` in `tts.py`) is complete: it checks `torch`/`transformers` importability, a
  Hugging Face token (`HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`), a reference clip
  (`INDICF5_REF_AUDIO` + `INDICF5_REF_TEXT`), loads `ai4bharat/IndicF5` lazily, passes the Tamil-script text
  and reference prompt, and writes the returned waveform as 16-bit WAV at the model's sample rate.
* **Why it was not run live on this machine:** `ai4bharat/IndicF5` is a gated Hugging Face repository
  (HTTP 401 without an accepted licence/token), there is no token configured in this environment,
  `torch`/`transformers` are not installed (the venv is CPU-only and `torch` would be a multi-hundred-MB
  download), and no Tamil reference speaker clip was provided. It is therefore auto-skipped and Edge TTS
  serves as the working backend. The adapter logic is covered by tests that inject a fake model.
* **To enable it:**
  1. Accept the model licence on Hugging Face and set `HF_TOKEN=hf_...`.
  2. Install the optional packages: `uv pip install torch transformers` (CPU build is fine; synthesis is slow).
  3. Provide a clean 3–8 s Tamil WAV clip of the desired speaker (mono, 16 kHz or higher, no background noise)
     and its exact Tamil transcript:

     ```powershell
     $env:INDICF5_REF_AUDIO = "C:\path\to\tamil_speaker.wav"
     $env:INDICF5_REF_TEXT  = "இங்கே அந்த கிளிப்பின் சரியான தமிழ் எழுத்து"
     .venv\Scripts\python.exe -m llm_tts status          # IndicF5 should now say "ready (model ai4bharat/IndicF5)"
     .venv\Scripts\python.exe -m llm_tts speak "Vanakkam sir!" --backend indicf5
     ```
  4. The adapter automatically receives **Tamil-script text** (via `tanglish.py`), which is what IndicF5 expects.
* **Caveats:** IndicF5 is a research model; on CPU it can take tens of seconds per sentence and needs several
  GB of RAM; prosody/pronunciation of English loanwords in Tanglish is unverified; it is best treated as an
  optional upgrade, not a dependency. Edge TTS needs internet; SAPI is offline but English-only.

### 5.3 Tanglish → Tamil script transliteration (`tanglish.py`)

Tamil voices (Edge TTS Tamil, IndicF5) read Tamil script far better than Roman Tanglish, so before synthesis
the text is transliterated with a rule-based heuristic (`TTS_TRANSLITERATE=auto` → on for IndicF5 and for
Edge TTS only when the chosen voice is Tamil; off for SAPI and English Edge voices; `always` / `never` force it):

* Common Tanglish words map to Tamil script: `vanakkam → வணக்கம்`, `venum → வேணும்`, `irukanum → இருகனும்`,
  `nalla → நல்ல`, `illa → இல்ல`, `puriyala → புரியல`, `konjam → கொஞ்சம்`, `edhavadhu → ஏதாவது`, `munnadi → முன்னாடி`,
  `kaamicha → காமிச்ச`, `idhu → இது`, `adhu → அது`, `perusa → பெருச`, `sir`/`modern` etc. kept in English.
* English words and brand/product names are kept as-is (`sofa`, `furniture`, `budget`, `fabric`, `Metro Modern 3-Seater Sofa`),
  because Tamil voices pronounce these acceptably.
* Numbers and money are spoken in Tamil words (when `TTS_NUMBER_WORDS=1`, default): `18,999 rupees` →
  `பதினெட்டு ஆயிரம் தொள்ளாயிரம் தொண்ணூறு ஒன்பது ரூபாய்`; `20k kulla` → `இருபது ஆயிரம் ரூபாய்க்குள்`;
  `% → சதவீதம்`, `2-seater → இரண்டு இருக்கை`; product names containing digits (`3-Seater`) are protected from
  number rewriting.
* Unit-tested examples: `"Vanakkam sir! Ungalukku enna furniture venum?"` →
  `"வணக்கம் sir! உங்களுக்கு என்ன furniture வேணும்?"`.

**Limitations:** it is a best-effort phonetic mapping, not a linguistic transliteration engine. Unknown Tanglish
words fall back to a character-level Tamil mapping (readable but sometimes imperfect), English loanwords are
kept in Latin letters, and dialect/spelling variants (`irukku`/`iruku`, `venum`/`vendum`) are only covered if
they are in the mapping table. Always listen to the generated audio before a live demo; if a sentence sounds
wrong, adjust the mapping or set `TTS_TRANSLITERATE=never` (Tamil voice then reads Roman letters poorly, which
is why `auto` exists).

### 5.4 Caching

`outputs/audio/tts_cache/<sha1[:20]>.wav` plus a `.json` sidecar (`text`, `spoken_text`, timings, backend,
voice). The key covers the backend chain, voice settings, transliteration/number-word settings, and the
normalised text, so changing `EDGE_TTS_VOICE` or `TTS_TRANSLITERATE` does not reuse stale audio. Disable with
`TTS_CACHE=0` or `use_cache=False`. Scenario WAVs are written to `outputs/audio/scenarios/scenario_XX_turn_Y.wav`.

---

## 6. Configuration (environment variables)

### LLM

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BACKEND` | `auto` | `auto` (server → ollama → fallback), `server`, `ollama`, `fallback` |
| `LLM_SERVER_URL` | `http://127.0.0.1:8081` | OpenAI-compatible llama-server endpoint |
| `LLM_SERVER_EXE` | bundled Vulkan, then CPU | llama-server binary used for auto-start |
| `LLM_SERVER_AUTOSTART` | `1` | Start llama-server automatically if not running |
| `LLM_SERVER_START_TIMEOUT` | `90` | Seconds to wait for server health |
| `LLM_MODEL_PATH` | `models/Qwen3-1.7B-Q4_K_M.gguf` | GGUF weights passed to llama-server |
| `LLM_N_CTX` / `LLM_N_GPU_LAYERS` / `LLM_THREADS` / `LLM_PARALLEL_SLOTS` | `4096` / `99` / `4` / `1` | llama-server flags |
| `OLLAMA_HOST` / `OLLAMA_MODEL` | `http://127.0.0.1:11434` / `qwen3:1.7b` | Ollama alternative |
| `LLM_TEMPERATURE` / `LLM_TOP_P` / `LLM_REPEAT_PENALTY` / `LLM_MAX_TOKENS` | `0.3` / `0.9` / `1.08` / `200` | Sampling + reply length cap |
| `LLM_REQUEST_TIMEOUT` | `120` | Per-call timeout (seconds) |
| `LLM_ENABLE_THINKING` | `0` | Qwen3 thinking mode (off = fast) |
| `LLM_ALLOW_FALLBACK` | `1` | Rule-based reply on runtime failure |
| `LLM_PROMPT_VARIANT` | `final` | `final` (5 examples) or `with_unavailable` (A/B only) |
| `LLM_GUARD` / `LLM_GUARD_RETRIES` | `1` / `1` | Grounding guard + corrective retries |
| `LLM_MAX_PRODUCTS` / `LLM_MAX_HISTORY` / `LLM_MAX_DESCRIPTION_CHARS` | `8` / `8` / `220` | Prompt budget |

### TTS

| Variable | Default | Purpose |
|---|---|---|
| `TTS_BACKEND` | `auto` | `auto`, `indicf5`, `edge-tts`, `sapi`, `none` |
| `TTS_OUTPUT_DIR` | `outputs/audio` | Output + cache directory |
| `TTS_CACHE` | `1` | Reuse cached WAVs |
| `INDICF5_MODEL_ID` | `ai4bharat/IndicF5` | HF model id |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | *(empty)* | HF token for the gated IndicF5 repo |
| `INDICF5_REF_AUDIO` / `INDICF5_REF_TEXT` | *(empty)* | Tamil reference clip path + exact transcript |
| `EDGE_TTS_VOICE` | `ta-IN-PallaviNeural` | Tamil female; `ta-IN-ValluvarNeural` = Tamil male |
| `EDGE_TTS_RATE` / `EDGE_TTS_PITCH` / `EDGE_TTS_VOLUME` | `+0%` / `+0Hz` / `+0%` | Edge TTS prosody |
| `SAPI_VOICE` | *(empty → default installed voice)* | Windows SAPI voice name |
| `TTS_TRANSLITERATE` | `auto` | `auto`, `always`, `never` (Roman Tanglish → Tamil script) |
| `TTS_NUMBER_WORDS` | `1` | Speak numbers/prices as Tamil words |
| `TTS_SAMPLE_RATE` | `24000` | IndicF5 output sample rate setting |

---

## 7. CLI reference

```
python -m llm_tts status [--json]
python -m llm_tts ask "TEXT" [--context JSON|@file] [--products JSON|@file] [--speak] [--stream]
                            [--voice VOICE] [--out WAV] [--play] [--json]
python -m llm_tts speak "TEXT" [--out WAV] [--voice VOICE] [--backend indicf5|edge-tts|sapi|auto] [--play] [--json]
python -m llm_tts chat [--speak] [--voice VOICE] [--play]
python -m llm_tts scenarios [--no-speak] [--only 1,9,10] [--report MD] [--json-report JSON] [--audio-dir DIR]
python -m llm_tts --version | --help
```

* `status` resolves the backend chain without starting llama-server or synthesizing anything; `--json` is
  machine-readable.
* `ask` without `--stream/--speak` returns `{assistant_text, needs_clarification}` plus diagnostics
  (`backend`, `play`, `latency_s`, `used_fallback`, …) when `--json` is used. With `--stream` it prints tokens
  as they arrive and the final diagnostics line; `--speak` additionally produces a WAV and reports its path
  (or `audio: none (...)` while keeping the text). Invalid `--context`/`--products` JSON exits non-zero with
  `--context is not valid JSON: ...`.
* `speak` exits `0` with the WAV path, or exits `1` printing `TTS failed: <reason>` and
  `Text reply (kept as fallback): <text>` when TTS is unavailable (`TTS_BACKEND=none` does this by design).
* `chat` is a small interactive demo using the sample catalogue: `/speak on|off`, `/reset`, `/context`,
  `/help`, `/exit`. It prints `[retrieved: ...]`, streams the reply as `Anbu: ...`, then a diagnostics line
  `[backend: ... | play: ... | ...]`.
* `scenarios` runs the roadmap + bonus scenarios, prints a summary, writes the Markdown/JSON reports and
  exits `1` if any scenario fails (otherwise `0`).

---

## 8. Scenario results

`SCENARIOS` in `scenario_runner.py` contains the **10 roadmap scenarios** (ids 01–10) plus **5 bonus
regressions** (ids 11–15):

| # | Scenario | Customer says |
|---|---|---|
| 01 | Vague request → gather requirements | "Oru sofa venum" |
| 02 | Budget → recommend within 20k | "20k kulla irukanum" (ctx: sofa) |
| 03 | Seating preference → 3-seaters only | "Three seater venum" (ctx: sofa, budget 20k) |
| 04 | Style preference → modern sofas | "Konjam modern-ah irukanum" (ctx: sofa, 20k, 3-seater, current Metro S1) |
| 05 | Too costly → genuine cheaper alternative | "Idhu romba costly-ah irukku. Vera edhavadhu irukka?" (current Metro S1) |
| 06 | Another colour → product reference resolved | "Idhu grey-la dhaan irukka? Vera colour la irukka?" (current Metro S1) |
| 07 | Bigger than current → larger option | "Idha vida perusa edhavadhu irukka?" (current Snug L1) |
| 08 | Recall earlier product | "Adhu venam, munnadi kaamicha model nalla irundhuchu." (shown S1, S2) |
| 09 | Unclear speech → ask to repeat | "uhmm ... ka ... th ..." and empty string (2 turns, no LLM call) |
| 10 | Product not found → honest unavailability | "Enakku oru king size water bed venum. Irukka?" |
| 11 | Too costly but NO cheaper option (bonus) | current Cozy Nest already cheapest → honest "no cheaper option" |
| 12 | Budget below every option (bonus) | "12k kulla three seater sofa venum" → Cozy Nest 15,499 is above budget |
| 13 | Compare two dining tables (bonus) | "Indha rendu dining table-um compare pannunga." |
| 14 | Greeting (bonus) | "Vanakkam" |
| 15 | Specific variant that exists (bonus) | "6 seater dining table venum" → Sheesham Wood 6-Seater Dining Table 32,999 |

Each turn is checked for: guard acceptance, non-empty reply, no fabricated catalogue product (outside the
allowed set), exact required price, roadmap-specific checks (budget limits, no 2-seater offer, no costlier
product labelled cheap, other-colour offer, larger offer, recall, asks to repeat with zero LLM calls, honest
refusal, no invented price, no parroting, follow-up question), `play` and `needs_clarification` expectations,
and, when speaking, a real WAV file longer than 0.2 s.

**Latest live run** (Qwen3-1.7B Q4_K_M via llama-server; Edge TTS `ta-IN-PallaviNeural`; full details and every
reply in [`outputs/scenario_report.md`](outputs/scenario_report.md) and `.json`):

* Scenarios passed **15/15**, turns **16/16**, checks **136/136**.
* LLM turns accepted on first attempt **11/14**; 1 repaired by the guard retry, 2 replaced by the rule-based
  fallback (scenario 10's unavailable reply and scenario 14's greeting — the guard is strict, and the
  fallback reply is a valid, on-message Tanglish answer). Scenario 09 made no model call (`backend=guard`,
  `attempts=0`).
* Latency: LLM avg **2.05 s** (max 3.62 s); avg end-to-end turn including voice **2.96 s** for the whole
  scenario set; WAVs **16/16**, all produced by `edge-tts` (IndicF5 auto-skipped as unavailable).
* First-pass and repair counts move by ±1–2 between runs because Qwen3 samples at temperature 0.3; every
  check still passes because rejected drafts are repaired or replaced deterministically.

**Offline fallback run** (`LLM_BACKEND=fallback`, no network, no model): 15/15 scenarios, 16/16 turns,
120/120 checks, `llm_turns 14`, `llm_first_pass 0`, `audio_files 0` — this is the deterministic safety net
and what the scenario unit tests assert.

---

## 9. Tests

* `tests/` — **503 tests passed, 5 skipped** in ~40 s (Windows, Python 3.12, offline except one Edge TTS
  network test). Coverage by area:
  * `test_contract.py` — frozen LLM/TTS contracts, exact keys/types, package exports.
  * `test_prompt.py` — persona/rules, examples, context/history/product formatting, prompt budgets.
  * `test_sales_play.py` — every play kind, follow-up resolution (idhu/adhu/colour/cheaper/larger/recall/compare).
  * `test_fallback.py` — deterministic rule replies for each play.
  * `test_guard.py` — every guard rule (invented numbers, missing prices/products, leaks, Tamil script, parroting,
    forbidden cheaper claims, negations, product-name awareness).
  * `test_llm.py` — SalesLLM with a fake backend: generate/stream, JSON extraction across arbitrary chunk
    boundaries, guard retry, runtime fallback, `stream_reply` event invariants, server management.
  * `test_streaming.py` — `SentenceSplitter` edge cases, WAV merging/resampling, pipeline token/sentence/reset/final
    events, stale audio dropped on reset, TTS failure isolation.
  * `test_tts.py` — backend chain/fallback order, cache keys/hits, transliteration routing, fake-model IndicF5,
    real SAPI synthesis (Windows) and a real Edge TTS Tamil synthesis (`@pytest.mark.network`).
  * `test_tanglish.py` — transliteration examples, number/rupee/percent/seater handling, protected product names.
  * `test_demo_session.py` — sample catalogue retrieval and conversation memory (demo stand-in).
  * `test_scenarios.py` — offline scenario totals, filtering, fake-voice speaking, report round-trip, first-pass
    logic, helper functions.
  * `test_cli.py` — real subprocess runs of every CLI command with `LLM_BACKEND=fallback`, `TTS_BACKEND=none`.
  * `test_live_llm.py` — 5 opt-in tests against the real Qwen3 server (`LLM_TTS_LIVE=1`, `pytest -m live`).
* Markers: `live` (real LLM; skipped unless `LLM_TTS_LIVE=1`), `network` (real Edge TTS call; skip with `-m "not network"`).
* Live tests passed in 19 s from cold (including auto-starting and stopping llama-server).

---

## 10. Integration notes for Person 1 (STT) and Person 3 (RAG/backend/website)

### With Person 1 (STT)

* Feed the STT transcript as `user_text` (Roman Tanglish as produced by STT; empty string allowed).
* Noisy / empty / meaningless transcripts are detected by the play analyser (`repeat`): the module replies
  "Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?" with `needs_clarification=True`,
  without calling the LLM and without inventing anything. Offensive slang in the input is never copied into
  the reply (the prompt forbids it and the guard/fallback never echo the customer's words).

### With Person 3 (RAG, conversation memory, central backend, website)

* **What to send:** `conversation_context` = Person 3's session memory. Keys the play analyser understands:
  `budget` (int rupees), `category` (e.g. `"sofa"`, `"dining table"`, `"bed"`), `seating` (int),
  `colour`, `style`, `current_product` (dict of the product currently being discussed),
  `previous_products` (list of product dicts shown earlier, oldest first), `history` (list of
  `{"role": "user"|"assistant", "content": str}`; tool/system entries are ignored in the prompt).
  `retrieved_products` = list of product dicts; the prompt shows `id`, `name`, `category`, `price`,
  `colour`, `material`, `seating`/`seating_capacity`, `availability`, `dimensions`, and a truncated
  `description`, and the guard only allows numbers/prices from what you send plus the play's computed facts.
  Unknown extra keys are ignored; missing keys are fine.
* **What comes back:** `assistant_text` + `needs_clarification` (show/keep slot-filling when `True`).
  Update your session state from the customer's new utterance and the reply (the demo `ConversationSession`
  in `demo_session.py` shows one simple way: absorb budget/category/seating/colour/style from the user text,
  and detect which product the reply mentions to set `current_product` and append to `shown_products`).
* **Replacing the demo stand-in:** the package functions/classes never import `demo_session`; only the CLI
  and `scenario_runner` do. In your backend, instantiate `SalesLLM` (or use `set_default_llm`) with your
  own retriever and session, pass their outputs to `generate_reply` / `StreamingVoicePipeline`.

Minimal FastAPI-style hook (illustrative):

```python
from llm_tts import SalesLLM, StreamingVoicePipeline, TTSService

llm = SalesLLM()                 # auto: llama-server (auto-start) -> Ollama -> rule fallback
tts = TTSService()               # auto: IndicF5 -> Edge TTS -> SAPI -> none

pipeline = StreamingVoicePipeline(llm=llm, tts=tts)

def handle_turn(user_text: str, session, retriever):
    ctx, products = session.context_for(user_text), retriever.search(user_text, session)  # Person 3
    final = pipeline.reply_with_voice(user_text, ctx, products)   # or iterate pipeline.run(...) for SSE
    session.record(user_text, final["assistant_text"], final)      # Person 3
    return {
        "assistant_text": final["assistant_text"],
        "needs_clarification": final["needs_clarification"],
        "audio_url": f"/audio/{Path(final['audio_path']).name}" if final["audio_path"] else None,
        "play": final.get("play"),
        "backend": final.get("backend"),
    }
```

* **Streaming to the website:** iterate `pipeline.run(...)`; forward `token` text immediately, on `reset`
  clear the shown text and replace it with `event["text"]` (and discard queued audio for that turn), and on
  `final` publish the authoritative text + the merged WAV path (`final["audio_path"]`, possibly `""`).
  If your transport cannot stream audio, call `generate_speech(final["assistant_text"])` or use
  `reply_with_voice()` and serve the WAV.
* **Process lifecycle:** call `llm_tts.shutdown()` on backend shutdown to stop a llama-server that this
  module started. `SalesLLM` is stateless per turn (safe to share); `TTSService` is thread-safe for concurrent
  synthesis (cache writes use temp files + replace); `StreamingVoicePipeline` can be shared or created per
  request (a fresh one per request is simplest if you stream concurrently with different voices).
* **Latency expectations on this machine:** ~1–5 s per LLM reply once the server is warm; the first call
  after a cold start also waits for model load (~10–15 s, inside the same call). Edge TTS takes roughly 1–3 s
  for a short sentence and is overlapped with generation by the pipeline, so first audio arrives after the
  first sentence is ready. Cached TTS is instant.

---

## 11. Known limitations

* **IndicF5 not verified live** (gated model, no HF token, `torch`/`transformers` absent, no Tamil reference
  clip). The adapter is complete and auto-enabled when those are provided; Edge TTS is the working voice.
* **Edge TTS needs internet** and is a Microsoft cloud service; offline speech falls back to Windows SAPI,
  which on this machine has only **English** voices and reads Tanglish as English (clearly robotic).
* **Tanglish → Tamil transliteration is heuristic** (dictionary + character mapping): best-effort
  pronunciation for Tamil voices, English loanwords kept as Latin text, unusual spellings may be misread.
* **Qwen3-1.7B is small:** without the play/guard/fallback layer it drifts (English answers, invented
  prices, parroting). With it, every scenario passes, but first-pass acceptance is ~75–90% and the remaining
  turns are repaired by one guard retry or replaced by the rule-based reply; phrasing can be slightly awkward
  ("Ungaloda sir! ..."). Greeting and "product not found" turns sometimes need the fallback.
* **Demo retrieval is not Person 3's RAG:** `SampleCatalogue` is a tiny 12-product heuristic retriever used
  only for the CLI demo/scenario runner; real product data and retrieval come from Person 3.
* **Latency/quality depend on the machine:** the bundled llama.cpp Vulkan build works on the integrated GPU
  here; on machines without Vulkan the CPU binary is used (`LLM_SERVER_EXE`), which is slower.
* **No GPU-grade IndicF5 performance:** even when enabled, CPU-only IndicF5 synthesis is slow; consider it
  optional and keep Edge TTS as the demo voice.
* **Scenario 12 nuance:** the accepted reply after a guard retry mentions the cheapest 3-seater (15,499) as
  above the 12k budget and asks about increasing the budget; its wording is honest about the budget but starts
  with a somewhat generic sentence. Deterministic checks and exact price are correct.
* **Not in this module (per roadmap split):** STT (Person 1), RAG/vector DB, website frontend, Redis/K8s
  (Person 3). `pyexasol` is not installed and not needed by this module; product data arrives as dicts.

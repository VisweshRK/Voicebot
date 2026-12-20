# Local speech recognition

This service accepts one push-to-talk clip per request. It converts audio with ffmpeg, runs a local model, and normalizes furniture words and budgets for search. Clips under 500 ms return `too_short`. Clips over 60 seconds return `error`. Uploads are limited to 32 MiB.

## Installation

Use Python 3.11 in a dedicated virtual environment. Install ffmpeg and ensure `ffmpeg -version` works from your terminal. On Windows, ffmpeg can be installed with WinGet. On Linux, use your distribution's package manager.

From this directory, create and activate a virtual environment. The commands below use its Python directly.

~~~text
python -m venv .venv
~~~

On Windows, use `.venv\Scripts\python.exe` in place of `python` below. On Linux, use `.venv/bin/python`.

Install CPU PyTorch first, then the pinned dependencies.

~~~text
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python hardware_check.py
~~~

## Download models while online

Visit [SraVaani 1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0), sign in, and accept the access conditions. Set `HF_TOKEN` to a read token in your environment or use `hf auth login`. Never commit a token. The model uses remote Python code from its repository, so review the repository before running it.

~~~text
python download_models.py --backend sravaani
python download_models.py --backend whisper --whisper-size small
~~~

Whisper is the automatic fallback if SraVaani cannot load. Download both checkpoints before the demo. The service forces Hugging Face offline mode and loads only cached files. Downloads and service must use the same cache location. If using `HF_HOME`, set it consistently for both commands. The default cache is the Hugging Face user cache.

## Run

Open `http://127.0.0.1:8001/` for the microphone test page. It displays the
raw model transcript without normalization or vocabulary hints.

~~~text
uvicorn service:app --host 127.0.0.1 --port 8001
curl -F "audio=@sample.ogg" -F "session_id=demo" http://127.0.0.1:8001/transcribe
~~~

Startup attempts to load and warm the model. Warm-up errors are logged and requests retry loading. `GET /health` reports that the HTTP process is running; check startup logs and a real transcription to verify model readiness.

Environment variables

- `STT_BACKEND` defaults to `sravaani`. Set to `whisper` to select the fallback directly.
- `WHISPER_SIZE` defaults to `small`. Download the matching size first.
- `STT_LANG` defaults to `ta` for Whisper. Set to an empty string for automatic language detection.
- `HF_TOKEN` supplies the gated model token during download. Cached offline inference can use the existing cache without a token.
- `HF_HUB_OFFLINE=1` is enforced by the runtime.

## Response contract

`POST /transcribe` accepts multipart `audio` and optional `session_id`. The response contains `session_id` (string or null), `raw_text` (string), `normalized_text` (string), `language` (always `ta`), `duration_ms` (integer), `latency_ms` (integer), and `status` (`ok`, `too_short`, `empty`, or `error`). Only errors include `error` (string). Latency includes conversion, inference and normalization. The language field identifies the target language, including when Whisper uses automatic detection.

Set the optional form field `raw_only=true` to skip normalization. In that
mode `normalized_text` is an empty string. The optional `use_hints=true`
enables furniture vocabulary hints for Whisper and can bias recognition.

For Python callers, import `transcribe_audio` from `stt.transcriber` when running from the repository root, or from `transcriber` when running inside `stt/`.

An example response follows.

~~~json
{
  "session_id": "demo",
  "raw_text": "Oru sofa venum",
  "normalized_text": "oru sofa venum",
  "language": "ta",
  "duration_ms": 1200,
  "latency_ms": 850,
  "status": "ok"
}
~~~

For `status` equal to `error`, the response also includes an `error` string. The example timing values are illustrative. See [TEST_REPORT.md](TEST_REPORT.md) for measurements on this machine.

## Tests and evaluation

~~~text
python -m pytest -q
python eval_stt.py
python eval_stt.py --synthetic --fake
~~~

Put recordings in `tests/audio/` and update `tests/scenarios.csv` with filenames and speaker regions. Any ffmpeg-readable format works. Separate required keyword groups with semicolons and alternatives within a group with pipes. Missing clips are skipped. Results are written to `results.csv`. The fake synthetic run checks the pipeline only and provides no recognition accuracy estimate. Manually review noisy and non-furniture transcripts for invented words.

The editable `furniture_lexicon.json` maps canonical words to spoken variants. Restart the process after editing it. Normalization is heuristic and may miss slang or incorrectly match unfamiliar words.

`spoken_english.json` adds Tamil-script spellings of English words such as
round and square. The normalized result retains English terms and romanizes
Tamil words. For example, `எனக்கு ஒரு ரவுண்ட் சோபா வேணும்` becomes
`enakku oru round sofa venum`. Raw model output remains available separately.

The browser captures 700 ms after a manual stop to retain the final syllable.
It stops automatically at 59 seconds. Whisper uses its native windowing for
longer clips and decodes without the previous 128-token limit. The wider beam
can take longer. Recognition can still omit or mishear words.

## Message for teammates

The local STT endpoint is `http://127.0.0.1:8001/transcribe`. Send multipart `audio` and optional `session_id`. Check `status` before processing. Use `raw_text` for the unmodified model transcript, or `normalized_text` when the agreed integration requires it.

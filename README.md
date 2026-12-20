# Furniture AI Voice Assistant

This branch extends the existing FastAPI and React prototype with local catalogue retrieval, persisted sessions, structured sales replies, evaluation tools and Windows startup scripts. **Onboarding, order closing, WhatsApp handoff and order tracking are still incomplete.** Do not use this branch for real customer order enquiries.

## Windows setup

Install 64-bit Python 3.14, Node.js with npm, and ffmpeg. The local setup was tested with Python 3.14.9. The original SraVaani environment has separate version requirements.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
Copy-Item .env.example .env
Set-Location frontend
npm.cmd ci
Set-Location ..
.\scripts\download_models.ps1 -IncludeComparisonModels
```

The download step needs internet and several GB of disk space. It retrieves Whisper small, Qwen3 1.7B Q4 and the Windows CPU llama.cpp runtime. The optional switch also downloads Qwen3 4B Q4 and multilingual E5. Model files live in `.models` and the Hugging Face cache. Neither is committed. The local demo can run offline after installation and downloads.

```powershell
.\scripts\start_all.ps1
.\.venv\Scripts\python.exe scripts/check_all.py --audio C:\path\to\consented-clip.wav
.\scripts\stop_all.ps1
```

Open http://127.0.0.1:5173. Logs and process state are under `.run`. The check requires a real audio file and reports failure when one is absent. Ports can be changed in `.env`, along with their corresponding URLs and CORS origins. Port 8001 was already occupied during testing, so the complete startup was verified using alternate ports.

| Service | Default |
| --- | --- |
| Backend | 8001 |
| STT | 8002 |
| TTS bridge | 8003 |
| llama.cpp | 8081 |
| Frontend | 5173 |
| Optional Langflow | 7860 |

## Configuration

`.env.example` lists the default URLs and flags. `RETRIEVER=local` uses the CSV. `RETRIEVAL_RANKER=bm25` is the measured default. `hybrid` adds the local quantized multilingual E5 encoder and requires its downloaded files. The hybrid experiment had identical quality metrics and higher runtime on the 48-query set. `RETRIEVER=langflow` selects the existing optional adapter and requires its separate configuration.

`LLM_MODEL_PATH` overrides the default Qwen 1.7B GGUF path. The 4B file can be tried with that variable. `LLM_RUNTIME=ollama` is also supported if `LLM_API_URL` and `LLM_MODEL` are set for a locally installed Ollama model. `TTS_BACKEND=sapi-only` uses installed Windows voices without cloud fallback. SAPI pronunciation depends on the installed voice. `STT_BACKEND=whisper` uses cached local weights. SraVaani requires its gated weights and separate dependencies and was not loaded in this environment.

Model references include [Qwen 1.7B GGUF](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF), [Qwen 4B GGUF](https://huggingface.co/ggml-org/Qwen3-4B-GGUF), [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small), and the [llama.cpp server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Tests and evaluations

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
.\.venv\Scripts\python.exe -m evals.run_all
.\.venv\Scripts\python.exe -m evals.retrieval --ranker hybrid
.\.venv\Scripts\python.exe scripts/make_synthetic_orders.py
```

`evals.run_all` runs typed filter checks and retrieval checks. STT is unmeasured without recordings. For a consented CSV manifest, run `python -m evals.stt path\manifest.csv`. Columns are `audio`, `reference`, `region`, `condition`, and `entities`, with entities separated by `|`. The recording path is relative to the manifest. Use normalized reference text. `evals.llm_benchmark` requires a running local server on port 8081 and measures eight synthetic replies.

The generated `data/synthetic_orders.csv` contains 60 deterministic fictional records. Customer 01 has no orders, 02 has one active order, 03 has three, 04 has delivered orders, 05 has cancelled and returned orders, and 06 has two active orders. Placeholder phone numbers must never receive messages. Regenerate with seed 42 using the command above.

Sessions are stored in `data/sessions.sqlite` by default. Local session files, customer files, logs, outbox files and recordings are excluded from Git. Session history may contain personal information. Keep the demo local and avoid entering real customer details. The requested order privacy controls and verification flow are not implemented, so the application must not be treated as ready for real order data.

See [reconnaissance](docs/RECON.md) and [change measurements](CHANGELOG.md) for results and limitations.

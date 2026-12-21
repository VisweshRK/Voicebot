"""Run with uvicorn service:app --port 8002 from stt/ (avoids collision with backend on 8001)."""
import logging
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

if __package__:
    from . import transcriber
else:
    import transcriber

logging.basicConfig(level=logging.INFO)
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
log = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app):
    try:
        transcriber.warm_up()
    except Exception:
        log.exception("STT warm-up failed; service remains available for retries")
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/", response_class=HTMLResponse)
def test_page():
    return Path(__file__).with_name("test_page.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"ok": True}

@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({"session_id": None, **transcriber.result("error", error="Invalid multipart request")}, status_code=422)

@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...), session_id: str | None = Form(None),
               use_hints: bool = Form(False), raw_only: bool = Form(False)):
    try:
        with tempfile.TemporaryDirectory(prefix="stt-upload-") as tmp:
            path = Path(tmp) / "upload"
            size = 0
            with path.open("wb") as output:
                while chunk := audio.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 32 * 1024 * 1024:
                        return {"session_id": session_id, **transcriber.result("error", error="Upload exceeds 32 MiB")}
                    output.write(chunk)
            return {"session_id": session_id, **transcriber.transcribe_audio(
                str(path), use_hints=use_hints, raw_only=raw_only)}
    except Exception:
        log.exception("Upload processing failed")
        return {"session_id": session_id, **transcriber.result("error", error="Upload processing failed")}

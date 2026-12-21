"""Lightweight FastAPI HTTP adapter for the existing `llm and voice response/llm_tts` package.

Exposes Person 2's existing `SalesLLM` and `TTSService` over HTTP without rewriting them.

Run from project root:
    python -m uvicorn app.adapters.llm_tts_service:app --app-dir backend --host 0.0.0.0 --port 8003
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Load root .env and backend/.env so llm_tts sees LLM_BACKEND / TTS_BACKEND / etc.
_ROOT_DIR = Path(__file__).resolve().parents[3]
_BACKEND_DIR = Path(__file__).resolve().parents[2]
_LLM_TTS_PARENT = _ROOT_DIR / "llm and voice response"

load_dotenv(_ROOT_DIR / ".env", override=False)
load_dotenv(_BACKEND_DIR / ".env", override=False)

if str(_LLM_TTS_PARENT) not in sys.path:
    sys.path.insert(0, str(_LLM_TTS_PARENT))

from llm_tts.config import LLMSettings, TTSSettings  # noqa: E402
from llm_tts.llm import SalesLLM  # noqa: E402
from llm_tts.tts import TTSService  # noqa: E402


class LLMGenerateRequest(BaseModel):
    user_text: str = Field(..., min_length=1, max_length=2000)
    conversation_context: dict[str, Any] = Field(default_factory=dict)
    retrieved_products: list[dict[str, Any]] = Field(default_factory=list)


class TTSSynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None
    language: Optional[str] = "ta"


def _detect_llm_readiness(llm_settings: LLMSettings) -> dict[str, Any]:
    """Check whether a real LLM model/runtime is available vs fallback-only."""
    backend = (llm_settings.backend or "auto").lower()
    model_exists = bool(llm_settings.model_path and Path(llm_settings.model_path).is_file())
    server_exe_exists = bool(llm_settings.server_exe and Path(llm_settings.server_exe).is_file())

    if backend == "fallback":
        return {
            "status": "fallback_only",
            "configured_backend": backend,
            "model_present": model_exists,
            "server_binary_present": server_exe_exists,
            "detail": "LLM_BACKEND=fallback (deterministic rule-based replies only)",
        }

    if backend in {"auto", "server"} and model_exists and server_exe_exists:
        return {
            "status": "ok",
            "configured_backend": backend,
            "model_present": True,
            "server_binary_present": True,
            "detail": f"Local model ready: {Path(llm_settings.model_path).name}",
        }

    if backend == "ollama":
        return {
            "status": "ok",
            "configured_backend": backend,
            "model_present": False,
            "server_binary_present": False,
            "detail": f"Configured for Ollama model '{llm_settings.ollama_model}'",
        }

    return {
        "status": "fallback_only",
        "configured_backend": backend,
        "model_present": model_exists,
        "server_binary_present": server_exe_exists,
        "detail": "Local Qwen GGUF / llama-server missing; will use rule-based fallback or Ollama if running.",
    }


def _detect_tts_readiness(tts_service: TTSService) -> dict[str, Any]:
    try:
        st = tts_service.status()
        available = bool(st.get("available")) if isinstance(st, dict) else tts_service.is_available()
        selected = st.get("selected_backend") or st.get("backend") if isinstance(st, dict) else None
        return {
            "status": "ok" if available else "unavailable",
            "backend": selected or "unknown",
            "detail": "TTS backend ready" if available else "No TTS backend currently available",
        }
    except Exception as exc:
        logger.warning("TTS readiness check failed: %s", exc)
        return {"status": "error", "backend": "unknown", "detail": str(exc)[:180]}


def create_adapter_app(
    llm_service: Optional[SalesLLM] = None,
    tts_service: Optional[TTSService] = None,
    llm_settings: Optional[LLMSettings] = None,
    tts_settings: Optional[TTSSettings] = None,
) -> FastAPI:
    l_settings = llm_settings or LLMSettings.from_env()
    t_settings = tts_settings or TTSSettings.from_env()

    app = FastAPI(
        title="Furniture AI — LLM & TTS Adapter",
        version="0.1.0",
        description="Thin HTTP wrapper around the existing llm_tts package (SalesLLM + TTSService).",
    )
    app.state.llm_settings = l_settings
    app.state.tts_settings = t_settings
    app.state.llm_service = llm_service or SalesLLM(settings=l_settings)
    app.state.tts_service = tts_service or TTSService(t_settings)

    @app.get("/health", tags=["Health"])
    def health() -> dict[str, Any]:
        llm_info = _detect_llm_readiness(app.state.llm_settings)
        tts_info = _detect_tts_readiness(app.state.tts_service)
        overall = "ok" if llm_info["status"] == "ok" else llm_info["status"]
        return {
            "status": overall,
            "llm": llm_info,
            "tts": tts_info,
        }

    @app.post("/llm/generate", tags=["LLM"])
    def generate_llm(payload: LLMGenerateRequest) -> dict[str, Any]:
        user_text = payload.user_text.strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="user_text cannot be empty.")

        try:
            detailed = app.state.llm_service.generate_reply_detailed(
                user_text=user_text,
                conversation_context=payload.conversation_context,
                retrieved_products=payload.retrieved_products,
            )
            return {
                "assistant_text": detailed.reply.assistant_text,
                "needs_clarification": bool(detailed.reply.needs_clarification),
                "backend": detailed.backend,
                "used_fallback": bool(detailed.used_fallback),
            }
        except Exception as exc:
            logger.exception("SalesLLM generation failed")
            return JSONResponse(
                status_code=500,
                content={
                    "detail": "LLM generation failed.",
                    "error": type(exc).__name__,
                },
            )

    @app.post("/tts/synthesize", tags=["TTS"])
    def synthesize_tts(payload: TTSSynthesizeRequest) -> Response:
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="text cannot be empty.")

        try:
            result = app.state.tts_service.synthesize(text=text)
        except Exception as exc:
            logger.exception("TTS synthesis raised an exception")
            return JSONResponse(
                status_code=503,
                content={"detail": f"TTS synthesis error: {type(exc).__name__}"},
            )

        if not result.ok or not result.audio_path:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": result.error or "TTS backend could not synthesize audio.",
                    "backend": result.backend,
                },
            )

        wav_path = Path(result.audio_path)
        if not wav_path.is_file():
            return JSONResponse(
                status_code=503,
                content={"detail": "Generated WAV file was not found on disk."},
            )

        # Read bytes without deleting the file so TTSService caching stays intact.
        audio_bytes = wav_path.read_bytes()
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "X-TTS-Backend": str(result.backend or "unknown"),
                "X-TTS-Cached": str(bool(result.cached)).lower(),
            },
        )

    return app


app = create_adapter_app()

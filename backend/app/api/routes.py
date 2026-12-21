"""FastAPI route definitions for the AI Furniture Sales Assistant."""

import logging
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.models.request_models import ChatRequest
from app.models.response_models import (
    AudioInfo,
    ChatResponse,
    HealthResponse,
    NewSessionResponse,
    ServiceStatus,
    SessionStateResponse,
    VoiceResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _base_health_url(endpoint_url: str) -> Optional[str]:
    if not endpoint_url:
        return None
    parts = urlsplit(endpoint_url)
    if not parts.scheme or not parts.netloc:
        return None
    return urlunsplit((parts.scheme, parts.netloc, "/health", "", ""))


async def _probe_service_health(
    *,
    configured: bool,
    static_status: str,
    static_detail: str,
    endpoint_url: str,
    component_key: Optional[str] = None,
) -> ServiceStatus:
    """Fast non-blocking readiness probe (1.5s timeout). Never exposes secrets."""
    if not configured or static_status in {"unconfigured", "mock_dev"}:
        return ServiceStatus(configured=configured, status=static_status, detail=static_detail)

    probe_url = _base_health_url(endpoint_url)
    if not probe_url:
        return ServiceStatus(configured=True, status=static_status, detail=static_detail)

    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(probe_url)
            if not resp.is_success:
                return ServiceStatus(
                    configured=True,
                    status="unreachable",
                    detail=f"Health probe returned HTTP {resp.status_code}",
                )
            data = resp.json() if "application/json" in resp.headers.get("content-type", "") else {}
            if component_key and isinstance(data.get(component_key), dict):
                sub = data[component_key]
                return ServiceStatus(
                    configured=True,
                    status=str(sub.get("status") or "ok"),
                    detail=str(sub.get("detail") or static_detail),
                )
            top_status = str(data.get("status") or "ok")
            return ServiceStatus(configured=True, status=top_status, detail=static_detail)
    except httpx.TimeoutException:
        return ServiceStatus(configured=True, status="unreachable", detail="Health probe timed out")
    except httpx.HTTPError:
        return ServiceStatus(configured=True, status="unreachable", detail="Configured service unreachable")
    except ValueError:
        return ServiceStatus(configured=True, status="ok", detail=static_detail)


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    state = request.app.state
    cfg = state.settings

    cat_cfg, cat_status, cat_detail = state.catalogue_client.status()
    stt_cfg, stt_status, stt_detail = state.stt_client.status()
    llm_cfg, llm_status, llm_detail = state.llm_client.status()
    tts_cfg, tts_status, tts_detail = state.tts_client.status()

    langflow_url = f"{cfg.langflow_base_url}/health" if cfg.langflow_base_url else cfg.langflow_api_url

    services = {
        "langflow_retrieval": await _probe_service_health(
            configured=cat_cfg,
            static_status=cat_status,
            static_detail=cat_detail,
            endpoint_url=langflow_url,
        ),
        "stt": await _probe_service_health(
            configured=stt_cfg,
            static_status=stt_status,
            static_detail=stt_detail,
            endpoint_url=cfg.stt_api_url,
        ),
        "llm": await _probe_service_health(
            configured=llm_cfg,
            static_status=llm_status,
            static_detail=llm_detail,
            endpoint_url=cfg.llm_api_url,
            component_key="llm" if cfg.llm_api_format == "llm_tts" else None,
        ),
        "tts": await _probe_service_health(
            configured=tts_cfg,
            static_status=tts_status,
            static_detail=tts_detail,
            endpoint_url=cfg.tts_api_url,
            component_key="tts" if "/tts/" in (cfg.tts_api_url or "") else None,
        ),
    }

    return HealthResponse(
        status="ok",
        app_name=cfg.app_name,
        services=services,
    )


@router.post("/chat", response_model=ChatResponse, tags=["Conversation"])
async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    if not payload.user_message.strip():
        raise HTTPException(status_code=400, detail="user_message cannot be empty.")

    logger.info("POST /chat session_id=%s", payload.session_id)
    return await request.app.state.conversation_service.handle_message(
        session_id=payload.session_id.strip(),
        user_message=payload.user_message.strip(),
        language=payload.language,
        metadata=payload.metadata,
    )


@router.post("/voice", response_model=VoiceResponse, tags=["Conversation"])
async def voice_endpoint(
    request: Request,
    session_id: str = Form(..., min_length=1, max_length=128),
    audio: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
) -> VoiceResponse:
    state = request.app.state
    audio_bytes = await audio.read()
    logger.info(
        "POST /voice session_id=%s filename=%s bytes=%d",
        session_id,
        audio.filename,
        len(audio_bytes),
    )

    # 1. Transcribe audio via STT service
    stt_res = await state.stt_client.transcribe(
        audio_bytes=audio_bytes,
        filename=audio.filename or "recording.webm",
        content_type=audio.content_type or "audio/webm",
        session_id=session_id.strip(),
    )

    if stt_res.status != "ok" or not stt_res.conversation_text:
        msg = stt_res.error or "Sorry, I couldn't catch that. Could you please repeat or type your message?"
        return VoiceResponse(
            session_id=session_id.strip(),
            assistant_message=msg,
            recognized_text=stt_res.conversation_text,
            raw_text=stt_res.original_raw_text or stt_res.raw_text,
            normalized_text=stt_res.normalized_text,
            detected_language=stt_res.language,
            stt_status=stt_res.status,
            stt_engine=stt_res.engine,
            stt_fallback_used=stt_res.fallback_used,
            warnings=[msg] if stt_res.error else [],
            needs_clarification=True,
            audio=AudioInfo(available=False, error="Skipped TTS because transcription was empty or unavailable."),
        )

    # 2. Reuse the exact same conversation pipeline as /chat
    chat_res = await state.conversation_service.handle_message(
        session_id=session_id.strip(),
        user_message=stt_res.conversation_text,
        language=language or stt_res.language,
        metadata={"source": "voice", "detected_language": stt_res.language},
    )

    # 3. Generate TTS audio (failures never lose the text response)
    audio_info = await state.tts_client.synthesize(
        text=chat_res.assistant_message,
        session_id=session_id.strip(),
        language=stt_res.language or language or "ta",
    )
    warnings = list(chat_res.warnings)
    if not audio_info.available and audio_info.error:
        warnings.append(f"Audio playback unavailable: {audio_info.error}")

    # Debug-only transcript visibility (never logged at INFO in production)
    logger.debug(
        "Voice debug session_id=%s stt_engine=%s stt_fb=%s tts_backend=%s tts_cached=%s",
        session_id.strip(),
        stt_res.engine,
        stt_res.fallback_used,
        audio_info.backend,
        audio_info.cached,
    )

    return VoiceResponse(
        **chat_res.model_dump(exclude={"warnings"}),
        warnings=warnings,
        recognized_text=stt_res.conversation_text,
        raw_text=stt_res.original_raw_text or stt_res.raw_text,
        normalized_text=stt_res.normalized_text,
        detected_language=stt_res.language,
        stt_status=stt_res.status,
        stt_engine=stt_res.engine,
        stt_fallback_used=stt_res.fallback_used,
        audio=audio_info,
    )


@router.post("/session/new", response_model=NewSessionResponse, tags=["Session"])
async def create_new_session(request: Request) -> NewSessionResponse:
    session = request.app.state.session_service.create_new()
    return NewSessionResponse(session_id=session.session_id, message="New session created.")


@router.get("/session/{session_id}", response_model=SessionStateResponse, tags=["Session"])
async def get_session(session_id: str, request: Request) -> SessionStateResponse:
    session = request.app.state.session_service.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return session.to_response()


@router.delete("/session/{session_id}", tags=["Session"])
async def reset_session(session_id: str, request: Request) -> dict:
    existed = request.app.state.session_service.reset(session_id)
    return {
        "session_id": session_id,
        "reset": True,
        "existed": existed,
        "message": "Session context cleared.",
    }

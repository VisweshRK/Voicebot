"""FastAPI route definitions for the AI Furniture Sales Assistant."""

import logging
from typing import Optional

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


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    state = request.app.state
    cat_cfg, cat_status, cat_detail = state.catalogue_client.status()
    stt_cfg, stt_status, stt_detail = state.stt_client.status()
    llm_cfg, llm_status, llm_detail = state.llm_client.status()
    tts_cfg, tts_status, tts_detail = state.tts_client.status()

    return HealthResponse(
        status="ok",
        app_name=state.settings.app_name,
        services={
            "langflow_retrieval": ServiceStatus(configured=cat_cfg, status=cat_status, detail=cat_detail),
            "stt": ServiceStatus(configured=stt_cfg, status=stt_status, detail=stt_detail),
            "llm": ServiceStatus(configured=llm_cfg, status=llm_status, detail=llm_detail),
            "tts": ServiceStatus(configured=tts_cfg, status=tts_status, detail=tts_detail),
        },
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
            detected_language=stt_res.language,
            stt_status=stt_res.status,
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

    return VoiceResponse(
        **chat_res.model_dump(exclude={"warnings"}),
        warnings=warnings,
        recognized_text=stt_res.conversation_text,
        detected_language=stt_res.language,
        stt_status=stt_res.status,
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

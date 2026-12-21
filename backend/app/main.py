"""FastAPI application entrypoint for the AI Furniture Sales Assistant."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging_config import setup_logging
from app.services.catalogue_client import CatalogueClient
from app.services.conversation_service import ConversationService
from app.services.llm_client import LLMClient
from app.services.session_service import SessionService
from app.services.stt_client import STTClient
from app.services.tts_client import TTSClient


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Prototype FastAPI backend coordinating STT, Langflow retrieval, exact filtering, LLM, and TTS.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    session_service = SessionService(max_history_turns=cfg.max_history_turns, db_path=cfg.session_db_path)
    catalogue_client = CatalogueClient(cfg)
    stt_client = STTClient(cfg)
    llm_client = LLMClient(cfg)
    tts_client = TTSClient(cfg)
    conversation_service = ConversationService(
        session_service=session_service,
        catalogue_client=catalogue_client,
        llm_client=llm_client,
    )

    app.state.settings = cfg
    app.state.session_service = session_service
    app.state.catalogue_client = catalogue_client
    app.state.stt_client = stt_client
    app.state.llm_client = llm_client
    app.state.tts_client = tts_client
    app.state.conversation_service = conversation_service

    app.include_router(router)
    return app


app = create_app()

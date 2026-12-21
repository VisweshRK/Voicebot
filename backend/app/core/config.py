import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Load root .env if present, then backend/.env if present (without overriding real env vars)
_ROOT_DIR = Path(__file__).resolve().parents[3]
_BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT_DIR / ".env", override=False)
load_dotenv(_BACKEND_DIR / ".env", override=False)


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_list(name: str, default: str = "") -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = "AI Furniture Sales Assistant"
    backend_host: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    backend_port: int = int(os.getenv("BACKEND_PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    cors_origins: list[str] = None  # populated in __post_init__

    # Langflow v2 catalogue retrieval service
    langflow_base_url: str = os.getenv("LANGFLOW_BASE_URL", "").strip().rstrip("/")
    langflow_flow_id: str = os.getenv("LANGFLOW_FLOW_ID", "").strip()
    langflow_api_url: str = os.getenv("LANGFLOW_API_URL", "").strip()
    langflow_api_key: str = os.getenv("LANGFLOW_API_KEY", "").strip()
    langflow_timeout_sec: float = _get_float("LANGFLOW_TIMEOUT_SEC", 30.0)
    # Dev-only mock adapter toggle. NEVER silently enabled in demo mode.
    use_mock_catalogue: bool = _get_bool("USE_MOCK_CATALOGUE", False)
    # Explicit fallback to local synthetic demo CSV ONLY when enabled.
    use_local_catalogue_fallback: bool = _get_bool("USE_LOCAL_CATALOGUE_FALLBACK", False)
    retriever: str = os.getenv("RETRIEVER", "local").strip().lower()
    retrieval_ranker: str = os.getenv("RETRIEVAL_RANKER", "bm25").strip().lower()

    # STT service (Person 1 `stt/service.py` should run on port 8002 to avoid collision with backend 8001)
    stt_api_url: str = os.getenv("STT_API_URL", "").strip()
    stt_api_key: str = os.getenv("STT_API_KEY", "").strip()
    stt_timeout_sec: float = _get_float("STT_TIMEOUT_SEC", 20.0)
    stt_text_field: str = os.getenv("STT_TEXT_FIELD", "normalized_text").strip()
    stt_language_field: str = os.getenv("STT_LANGUAGE_FIELD", "language").strip()
    stt_status_field: str = os.getenv("STT_STATUS_FIELD", "status").strip()

    # LLM service (OpenAI-compatible, Anbu /reply, or llm_tts contract)
    llm_api_url: str = os.getenv("LLM_API_URL", "").strip()
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_api_mode: str = os.getenv("LLM_API_MODE", "auto").strip().lower()
    llm_model: str = os.getenv("LLM_MODEL", "").strip()
    llm_api_format: str = os.getenv("LLM_API_FORMAT", "openai").strip().lower()
    llm_timeout_sec: float = _get_float("LLM_TIMEOUT_SEC", 60.0)

    # TTS service
    tts_api_url: str = os.getenv("TTS_API_URL", "").strip()
    tts_api_key: str = os.getenv("TTS_API_KEY", "").strip()
    tts_timeout_sec: float = _get_float("TTS_TIMEOUT_SEC", 20.0)

    # Session defaults
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "12"))
    session_db_path: str = os.getenv("SESSION_DB_PATH", "data/sessions.sqlite")

    def __post_init__(self) -> None:
        if self.cors_origins is None:
            object.__setattr__(
                self,
                "cors_origins",
                _get_list("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"),
            )


def get_settings() -> Settings:
    return Settings()

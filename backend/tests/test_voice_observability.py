"""Tests for end-to-end STT & TTS engine/fallback metadata propagation."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.main import create_app
from app.models.response_models import AudioInfo
from app.services.catalogue_client import RetrievalResult
from app.services.llm_client import LLMResult
from app.services.stt_client import STTClient, STTResult
from app.services.tts_client import TTSClient


def _mock_async_client(response):
    client = MagicMock()
    client.post = AsyncMock(return_value=response)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


@pytest.mark.parametrize(
    "backend_hdr,cached_hdr,expected_cached,expected_fallback",
    [
        ("indicf5", "false", False, False),
        ("edge-tts", "true", True, True),
        ("sapi", "false", False, True),
    ],
)
def test_tts_client_propagates_engine_cache_and_fallback_headers(
    backend_hdr, cached_hdr, expected_cached, expected_fallback
):
    fake_resp = MagicMock()
    fake_resp.content = b"RIFF" + b"\x00" * 64
    fake_resp.headers = {
        "content-type": "audio/wav",
        "x-tts-backend": backend_hdr,
        "x-tts-cached": cached_hdr,
    }
    fake_resp.raise_for_status = MagicMock()

    tts = TTSClient(Settings(tts_api_url="http://localhost:8003/tts/synthesize"))
    with patch("app.services.tts_client.httpx.AsyncClient", return_value=_mock_async_client(fake_resp)):
        info = asyncio.run(tts.synthesize(text="Vanakkam sir!", session_id="s1", language="ta"))

    assert info.available is True
    assert info.backend == backend_hdr
    assert info.cached is expected_cached
    assert info.fallback_used is expected_fallback
    assert info.audio_format == "wav"


@pytest.mark.parametrize("engine,fb", [("sravaani", False), ("whisper", True)])
def test_stt_client_propagates_engine_fallback_and_texts(engine, fb):
    fake_resp = MagicMock()
    fake_resp.json = MagicMock(
        return_value={
            "raw_text": "எனக்கு ஒரு சோபா வேணும்",
            "normalized_text": "enakku oru sofa venum",
            "language": "ta",
            "status": "ok",
            "engine": engine,
            "fallback_used": fb,
        }
    )
    fake_resp.raise_for_status = MagicMock()

    stt = STTClient(Settings(stt_api_url="http://localhost:8002/transcribe", stt_text_field="normalized_text"))
    with patch("app.services.stt_client.httpx.AsyncClient", return_value=_mock_async_client(fake_resp)):
        res = asyncio.run(stt.transcribe(audio_bytes=b"1234", filename="a.wav", content_type="audio/wav", session_id="s1"))

    assert res.status == "ok"
    assert res.engine == engine
    assert res.fallback_used is fb
    assert res.original_raw_text == "எனக்கு ஒரு சோபா வேணும்"
    assert res.normalized_text == "enakku oru sofa venum"
    assert res.raw_text == "enakku oru sofa venum"


def test_voice_endpoint_exposes_stt_and_tts_metadata():
    class _Cat:
        def status(self):
            return True, "ok", "test"

        async def retrieve(self, query, context=None):
            return RetrievalResult(products=[], source="langflow")

    class _LLM:
        def status(self):
            return False, "unconfigured", "test"

        async def extract_intent(self, **kwargs):
            return None

        async def generate_reply(self, **kwargs):
            return LLMResult(status="unconfigured", error="not set")

    class _STT:
        def status(self):
            return True, "ok", "test"

        async def transcribe(self, **kwargs):
            return STTResult(
                raw_text="sofa venum",
                original_raw_text="சோபா வேணும்",
                normalized_text="sofa venum",
                language="ta",
                status="ok",
                engine="whisper",
                fallback_used=True,
            )

    class _TTS:
        def status(self):
            return True, "ok", "test"

        async def synthesize(self, **kwargs):
            return AudioInfo(
                available=True,
                audio_base64="AAAA",
                audio_format="wav",
                backend="edge-tts",
                cached=True,
                fallback_used=True,
            )

    app = create_app(Settings(use_mock_catalogue=False))
    app.state.catalogue_client = _Cat()
    app.state.llm_client = _LLM()
    app.state.stt_client = _STT()
    app.state.tts_client = _TTS()
    app.state.conversation_service._catalogue = app.state.catalogue_client
    app.state.conversation_service._llm = app.state.llm_client

    r = TestClient(app).post(
        "/voice",
        data={"session_id": "obs-1"},
        files={"audio": ("clip.wav", b"abc", "audio/wav")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["stt_engine"] == "whisper"
    assert body["stt_fallback_used"] is True
    assert body["raw_text"] == "சோபா வேணும்"
    assert body["normalized_text"] == "sofa venum"
    assert body["audio"]["backend"] == "edge-tts"
    assert body["audio"]["cached"] is True
    assert body["audio"]["fallback_used"] is True

"""Integration tests for the llm_tts FastAPI adapter and clarification propagation."""

import asyncio
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.llm_tts_service import create_adapter_app
from app.core.config import Settings
from app.main import create_app
from app.models.response_models import ProductCard
from app.services.catalogue_client import RetrievalResult
from app.services.llm_client import LLMClient, LLMResult


def _make_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wf.writeframes(b"\x00\x00" * 1600)


class _FakeSalesLLM:
    def __init__(self, text="Sure sir! Budget evlo?", needs_clarification=True, raise_err=False):
        self.text = text
        self.needs_clarification = needs_clarification
        self.raise_err = raise_err
        self.last_call = None

    def generate_reply_detailed(self, user_text, conversation_context=None, retrieved_products=None):
        self.last_call = (user_text, conversation_context, retrieved_products)
        if self.raise_err:
            raise RuntimeError("boom")
        reply = SimpleNamespace(assistant_text=self.text, needs_clarification=self.needs_clarification)
        return SimpleNamespace(reply=reply, backend="fallback", used_fallback=True)


class _FakeTTS:
    def __init__(self, wav_path: Path | None = None, ok: bool = True, err: str | None = None):
        self.wav_path = wav_path
        self.ok = ok
        self.err = err

    def status(self):
        return {"available": self.ok, "selected_backend": "fake-tts"}

    def is_available(self):
        return self.ok

    def synthesize(self, text: str):
        return SimpleNamespace(
            ok=self.ok and self.wav_path is not None,
            audio_path=str(self.wav_path) if (self.ok and self.wav_path) else "",
            backend="fake-tts",
            cached=True,
            error=self.err,
        )


def test_adapter_llm_generate_contract_and_clarification():
    fake_llm = _FakeSalesLLM("Budget evlo sir?", needs_clarification=True)
    app = create_adapter_app(llm_service=fake_llm, tts_service=_FakeTTS(ok=False))
    client = TestClient(app)

    res = client.post(
        "/llm/generate",
        json={
            "user_text": "Oru sofa venum",
            "conversation_context": {"category": "sofa"},
            "retrieved_products": [{"product_id": "SF001", "product_name": "Aero Sofa"}],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["assistant_text"] == "Budget evlo sir?"
    assert body["needs_clarification"] is True
    assert fake_llm.last_call[0] == "Oru sofa venum"
    assert fake_llm.last_call[1]["category"] == "sofa"
    assert fake_llm.last_call[2][0]["product_id"] == "SF001"


def test_adapter_llm_invalid_request_and_exception():
    app = create_adapter_app(llm_service=_FakeSalesLLM(raise_err=True), tts_service=_FakeTTS(ok=False))
    client = TestClient(app)

    assert client.post("/llm/generate", json={"user_text": ""}).status_code == 422
    r_err = client.post("/llm/generate", json={"user_text": "sofa venum"})
    assert r_err.status_code == 500
    assert "RuntimeError" in r_err.json()["error"]


def test_adapter_tts_returns_wav_and_preserves_cached_file(tmp_path):
    wav_file = tmp_path / "cached.wav"
    _make_wav(wav_file)
    app = create_adapter_app(llm_service=_FakeSalesLLM(), tts_service=_FakeTTS(wav_path=wav_file, ok=True))
    client = TestClient(app)

    res = client.post("/tts/synthesize", json={"text": "Vanakkam sir!", "session_id": "s1", "language": "ta"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("audio/wav")
    assert len(res.content) > 44
    assert wav_file.is_file()  # cached WAV must NOT be deleted


def test_adapter_tts_empty_text_and_failure():
    app = create_adapter_app(
        llm_service=_FakeSalesLLM(),
        tts_service=_FakeTTS(wav_path=None, ok=False, err="TTS backend unavailable"),
    )
    client = TestClient(app)

    assert client.post("/tts/synthesize", json={"text": "   "}).status_code == 400
    r_fail = client.post("/tts/synthesize", json={"text": "Hello"})
    assert r_fail.status_code == 503
    assert "unavailable" in r_fail.json()["detail"].lower()


def test_adapter_health_reports_honest_readiness():
    app = create_adapter_app(llm_service=_FakeSalesLLM(), tts_service=_FakeTTS(ok=False))
    client = TestClient(app)

    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["llm"]["status"] in {"ok", "fallback_only"}
    assert body["tts"]["status"] == "unavailable"


def test_llm_client_skips_extract_intent_in_llm_tts_mode():
    cfg = Settings(llm_api_url="http://localhost:8003/llm/generate", llm_api_format="llm_tts")
    client = LLMClient(cfg)
    result = asyncio.run(client.extract_intent(user_message="sofa venum", session_context={}, history=[]))
    assert result is None


def test_conversation_service_propagates_needs_clarification():
    class _Cat:
        def status(self):
            return True, "ok", "test"

        async def retrieve(self, query, context=None):
            return RetrievalResult(
                products=[ProductCard(product_id="SF001", product_name="Aero", category="Sofa", price=18999)],
                source="langflow",
            )

    class _ClarLLM:
        def status(self):
            return True, "ok", "test"

        async def extract_intent(self, **kwargs):
            return None

        async def generate_reply(self, **kwargs):
            return LLMResult(text="Budget evlo sir?", needs_clarification=True, status="ok")

    app = create_app(Settings(use_mock_catalogue=False))
    app.state.catalogue_client = _Cat()
    app.state.llm_client = _ClarLLM()
    app.state.conversation_service._catalogue = app.state.catalogue_client
    app.state.conversation_service._llm = app.state.llm_client

    res = TestClient(app).post("/chat", json={"session_id": "s-clar", "user_message": "sofa venum"})
    assert res.status_code == 200
    assert res.json()["needs_clarification"] is True
    assert res.json()["assistant_message"] == "Budget evlo sir?"


def test_health_distinguishes_unconfigured_and_unreachable():
    app = create_app(
        Settings(
            use_mock_catalogue=False,
            retriever="langflow",
            langflow_base_url="",
            langflow_flow_id="",
            stt_api_url="http://127.0.0.1:59999/transcribe",
            llm_api_url="",
            tts_api_url="",
        )
    )
    res = TestClient(app).get("/health")
    assert res.status_code == 200
    svcs = res.json()["services"]
    assert svcs["langflow_retrieval"]["status"] == "unconfigured"
    assert svcs["stt"]["status"] == "unreachable"
    assert svcs["llm"]["status"] == "unconfigured"
    assert svcs["tts"]["status"] == "unconfigured"

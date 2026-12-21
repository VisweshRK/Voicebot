import asyncio
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.services.local_catalogue import LocalCatalogue
from app.services.stt_client import STTClient


def test_local_search_respects_budget_and_category():
    hits = LocalCatalogue().search("20k 3 seater sofa", {"category": "sofa", "max_price": 20000, "seating_capacity": 3})
    assert [p.product_id for p, _ in hits] == ["SF001"]
    assert hits[0][1] > 0


def test_normalized_stt_is_used_for_conversation(monkeypatch):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
        "raw_text": "சோபா", "normalized_text": "sofa", "status": "ok", "language": "ta",
    }))
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=transport, **kwargs))
    result = asyncio.run(STTClient(Settings(stt_api_url="http://local/transcribe")).transcribe(
        audio_bytes=b"clip", filename="clip.wav", content_type="audio/wav", session_id="test",
    ))
    assert result.original_raw_text == "சோபா"
    assert result.conversation_text == "sofa"

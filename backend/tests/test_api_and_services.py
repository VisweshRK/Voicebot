"""Backend tests covering all required prototype scenarios.

Uses isolated sample test fixtures only (never modifies or relies on real catalogue files).
"""

import sys
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.main import create_app
from app.models.request_models import ExtractedIntent
from app.models.response_models import AudioInfo, ProductCard
from app.services.catalogue_client import RetrievalResult
from app.services.llm_client import LLMResult
from app.services.product_filter import filter_products
from app.services.stt_client import STTResult


SAMPLE_PRODUCTS = [
    ProductCard(
        product_id="T-SF1",
        product_name="Test Compact 3-Seater Grey Sofa",
        category="Sofa",
        description="Sample 3-seater grey fabric sofa.",
        price=18000,
        colour="Grey",
        material="Fabric",
        dimensions="180 x 80 x 85 cm",
        seating_capacity=3,
        availability="In Stock",
        image_url="https://example.com/grey-sofa.jpg",
    ),
    ProductCard(
        product_id="T-SF2",
        product_name="Test Cozy 3-Seater White Sofa",
        category="Sofa",
        description="Sample 3-seater white fabric sofa.",
        price=19500,
        colour="White",
        material="Fabric",
        dimensions="185 x 82 x 86 cm",
        seating_capacity=3,
        availability="In Stock",
        image_url=None,
    ),
    ProductCard(
        product_id="T-SF3",
        product_name="Test Luxury 3-Seater Sofa",
        category="Sofa",
        description="Over-budget sofa.",
        price=35000,
        colour="Brown",
        material="Sheesham Wood",
        dimensions="200 x 90 x 90 cm",
        seating_capacity=3,
        availability="In Stock",
    ),
    ProductCard(
        product_id="T-SF4",
        product_name="Test 2-Seater Beige Sofa",
        category="Sofa",
        description="Sample 2-seater beige sofa.",
        price=14000,
        colour="Beige",
        material="Fabric",
        dimensions="145 x 80 x 84 cm",
        seating_capacity=2,
        availability="Out of Stock",
    ),
    ProductCard(
        product_id="T-DT1",
        product_name="Test 4-Seater Dining Table",
        category="Dining Table",
        description="Sample dining table.",
        price=15000,
        colour="Walnut",
        material="Engineered Wood",
        dimensions="120 x 75 x 75 cm",
        seating_capacity=4,
        availability="In Stock",
    ),
]


class FakeCatalogueClient:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result

    def status(self) -> tuple[bool, str, str]:
        return True, "ok", "fake test client"

    async def retrieve(self, query: str, context: Optional[dict[str, Any]] = None) -> RetrievalResult:
        return self._result


class FakeLLMClient:
    def __init__(self, reply_result: LLMResult | None = None) -> None:
        self._reply = reply_result or LLMResult(status="unconfigured", error="not set")

    def status(self) -> tuple[bool, str, str]:
        return (self._reply.status == "ok"), self._reply.status, "fake llm"

    async def extract_intent(self, **kwargs) -> Optional[ExtractedIntent]:
        return None  # exercise rule-based Tanglish/English extraction

    async def generate_reply(self, **kwargs) -> LLMResult:
        return self._reply


class FakeSTTClient:
    def __init__(self, result: STTResult) -> None:
        self._result = result

    def status(self) -> tuple[bool, str, str]:
        return True, "ok", "fake stt"

    async def transcribe(self, **kwargs) -> STTResult:
        return self._result


class FakeTTSClient:
    def __init__(self, result: AudioInfo) -> None:
        self._result = result

    def status(self) -> tuple[bool, str, str]:
        return True, "ok", "fake tts"

    async def synthesize(self, **kwargs) -> AudioInfo:
        return self._result


def _make_client(
    *,
    catalogue: FakeCatalogueClient | None = None,
    llm: FakeLLMClient | None = None,
    stt: FakeSTTClient | None = None,
    tts: FakeTTSClient | None = None,
) -> TestClient:
    app = create_app(Settings(use_mock_catalogue=False))
    app.state.catalogue_client = catalogue or FakeCatalogueClient(
        RetrievalResult(products=SAMPLE_PRODUCTS, source="langflow")
    )
    app.state.llm_client = llm or FakeLLMClient()
    app.state.stt_client = stt or FakeSTTClient(
        STTResult(raw_text="20k kulla 3 seater sofa venum", language="ta", status="ok")
    )
    app.state.tts_client = tts or FakeTTSClient(
        AudioInfo(available=True, audio_url="https://example.com/reply.mp3", audio_format="mp3")
    )
    app.state.conversation_service._catalogue = app.state.catalogue_client
    app.state.conversation_service._llm = app.state.llm_client
    return TestClient(app)


# 1. Health endpoint
def test_health_endpoint():
    client = _make_client()
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "langflow_retrieval" in body["services"]
    assert "stt" in body["services"]
    assert "llm" in body["services"]
    assert "tts" in body["services"]


# 2. New chat session
def test_new_chat_session():
    client = _make_client()
    res = client.post("/chat", json={"session_id": "s-new", "user_message": "Bro enakku oru sofa venum"})
    assert res.status_code == 200
    body = res.json()
    assert body["session_id"] == "s-new"
    assert body["filters_applied"]["category"] == "sofa"
    sess = client.get("/session/s-new")
    assert sess.status_code == 200
    assert sess.json()["history_length"] == 2


# 3 & 4. Multiple messages within same session + budget extraction/filtering
def test_multi_turn_session_and_budget_filter():
    client = _make_client()
    r1 = client.post("/chat", json={"session_id": "s-multi", "user_message": "Enakku 20k kulla sofa venum"})
    assert r1.status_code == 200
    assert all(p["price"] <= 20000 for p in r1.json()["products"])
    assert r1.json()["filters_applied"]["max_price"] == 20000

    r2 = client.post("/chat", json={"session_id": "s-multi", "user_message": "Three seater venum"})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["filters_applied"]["category"] == "sofa"
    assert body2["filters_applied"]["max_price"] == 20000
    assert body2["filters_applied"]["seating_capacity"] == 3
    ids = {p["product_id"] for p in body2["products"]}
    assert ids == {"T-SF1", "T-SF2"}


# 5. Category filtering (and topic change resets old constraints)
def test_category_filtering_and_topic_change():
    client = _make_client()
    client.post("/chat", json={"session_id": "s-topic", "user_message": "20k kulla 3 seater sofa venum"})
    r2 = client.post("/chat", json={"session_id": "s-topic", "user_message": "Dining table um kaatu"})
    assert r2.status_code == 200
    body = r2.json()
    assert body["filters_applied"]["category"] == "dining table"
    assert "seating_capacity" not in body["filters_applied"]
    assert [p["product_id"] for p in body["products"]] == ["T-DT1"]


# 6. Seating-capacity filtering
def test_seating_capacity_filter():
    res = filter_products(SAMPLE_PRODUCTS, category="sofa", seating_capacity=3)
    assert all(p.seating_capacity == 3 for p in res)
    assert "T-SF4" not in {p.product_id for p in res}


# 7. Colour filtering (including grey/gray normalization)
def test_colour_filter():
    res_white = filter_products(SAMPLE_PRODUCTS, colour="white")
    assert [p.product_id for p in res_white] == ["T-SF2"]
    res_gray = filter_products(SAMPLE_PRODUCTS, colour="gray")
    assert [p.product_id for p in res_gray] == ["T-SF1"]


# 8. Availability filtering
def test_availability_filter():
    res = filter_products(SAMPLE_PRODUCTS, category="sofa", available_only=True)
    assert "T-SF4" not in {p.product_id for p in res}


# 9. No matching products
def test_no_matching_products():
    client = _make_client()
    res = client.post("/chat", json={"session_id": "s-empty", "user_message": "5000 kulla white 3 seater sofa venum"})
    assert res.status_code == 200
    body = res.json()
    assert body["products"] == []
    assert body["needs_clarification"] is True


# 10. Follow-up: "vera colour irukka?"
def test_followup_vera_colour():
    client = _make_client()
    r1 = client.post("/chat", json={"session_id": "s-col", "user_message": "20k kulla grey 3 seater sofa venum"})
    assert [p["product_id"] for p in r1.json()["products"]] == ["T-SF1"]

    r2 = client.post("/chat", json={"session_id": "s-col", "user_message": "Vera colour irukka?"})
    assert r2.status_code == 200
    assert [p["product_id"] for p in r2.json()["products"]] == ["T-SF2"]


# 11. Follow-up: "indha rendu la edhu better?"
def test_followup_comparison():
    client = _make_client()
    client.post("/chat", json={"session_id": "s-cmp", "user_message": "20k kulla 3 seater sofa venum"})
    r2 = client.post("/chat", json={"session_id": "s-cmp", "user_message": "Indha rendu la edhu better?"})
    assert r2.status_code == 200
    body = r2.json()
    assert body["comparison_mode"] is True
    assert len(body["products"]) == 2


# 12. Retrieval service timeout
def test_retrieval_service_timeout():
    client = _make_client(
        catalogue=FakeCatalogueClient(
            RetrievalResult(products=[], source="unavailable", error="Catalogue retrieval service timed out.")
        )
    )
    res = client.post("/chat", json={"session_id": "s-timeout", "user_message": "sofa venum"})
    assert res.status_code == 200
    body = res.json()
    assert body["retrieval_source"] == "unavailable"
    assert body["products"] == []
    assert any("timed out" in w.lower() for w in body["warnings"])


# 13. LLM service failure falls back safely without losing product results
def test_llm_service_failure():
    client = _make_client(
        llm=FakeLLMClient(LLMResult(status="error", error="LLM service timed out."))
    )
    res = client.post("/chat", json={"session_id": "s-llm-fail", "user_message": "20k kulla 3 seater sofa venum"})
    assert res.status_code == 200
    body = res.json()
    assert len(body["products"]) == 2
    assert any("llm" in w.lower() for w in body["warnings"])
    assert body["assistant_message"]


# 14. TTS service failure keeps text and product cards
def test_tts_service_failure():
    client = _make_client(
        tts=FakeTTSClient(AudioInfo(available=False, error="TTS service unavailable."))
    )
    res = client.post(
        "/voice",
        data={"session_id": "s-tts-fail"},
        files={"audio": ("sample.webm", b"fake-audio-bytes", "audio/webm")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["recognized_text"] == "20k kulla 3 seater sofa venum"
    assert len(body["products"]) == 2
    assert body["audio"]["available"] is False
    assert body["assistant_message"]


# 15. STT empty transcription
def test_stt_empty_transcription():
    client = _make_client(
        stt=FakeSTTClient(STTResult(raw_text="", language="ta", status="empty", error="Could not hear any speech clearly."))
    )
    res = client.post(
        "/voice",
        data={"session_id": "s-stt-empty"},
        files={"audio": ("silent.webm", b"fake-audio", "audio/webm")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["stt_status"] == "empty"
    assert body["recognized_text"] == ""
    assert body["needs_clarification"] is True


# 16. Multiple independent sessions + reset
def test_multiple_independent_sessions_and_reset():
    client = _make_client()
    client.post("/chat", json={"session_id": "s-a", "user_message": "20k kulla sofa venum"})
    client.post("/chat", json={"session_id": "s-b", "user_message": "dining table venum"})

    sa = client.get("/session/s-a").json()
    sb = client.get("/session/s-b").json()
    assert sa["preferred_category"] == "sofa"
    assert sa["max_price"] == 20000
    assert sb["preferred_category"] == "dining table"
    assert sb["max_price"] is None

    reset = client.delete("/session/s-a")
    assert reset.status_code == 200
    assert reset.json()["reset"] is True
    assert client.get("/session/s-a").status_code == 404
    assert client.get("/session/s-b").status_code == 200


# 17. Real Langflow v2 output.text parsing (ignores metadata, handles inline format, prefers valid image_url)
def test_parse_langflow_v2_inline_json_blocks():
    from app.services.catalogue_client import parse_langflow_response

    sample_payload = {
        "output": {
            "text": (
                "```json\n"
                '{"properties":{"state":"complete"},"sender":null,"timestamp":"2026-12-20",'
                '"flow_id":"54e6bcb9-d1db-4995-b936-fa44093ed526",'
                '"text":"Furniture Product Information  Product ID: SF004 Product Name: Oakline Wooden Sofa '
                "Category: Sofa  Description: Traditional wooden-frame 3-seater sofa.  Price: ₹27999 "
                'Colour: Brown Material: Sheesham Wood Dimensions: 190 x 85 x 90 cm Seating Capacity: 3.0 '
                'Availability: In Stock  Product Image: nan"}\n'
                "```\n"
                "```json\n"
                '{"properties":{"state":"complete"},"sender":null,"flow_id":"54e6bcb9-d1db-4995-b936-fa44093ed526",'
                '"text":"Furniture Product Information  Product ID: SF004 Product Name: Oakline Wooden Sofa '
                "Category: Sofa  Description: Traditional wooden-frame 3-seater sofa.  Price: ₹27999 "
                'Colour: Brown Material: Sheesham Wood Dimensions: 190 x 85 x 90 cm Seating Capacity: 3.0 '
                'Availability: In Stock  Product Image: https://cdn.example.com/sofa.jpg"}\n'
                "```"
            )
        }
    }
    products = parse_langflow_response(sample_payload)
    assert len(products) == 1
    p = products[0]
    assert p.product_id == "SF004"
    assert p.product_name == "Oakline Wooden Sofa"
    assert p.category == "Sofa"
    assert p.price == 27999.0
    assert p.colour == "Brown"
    assert p.material == "Sheesham Wood"
    assert p.dimensions == "190 x 85 x 90 cm"
    assert p.seating_capacity == 3
    assert p.availability == "In Stock"
    assert p.image_url == "https://cdn.example.com/sofa.jpg"


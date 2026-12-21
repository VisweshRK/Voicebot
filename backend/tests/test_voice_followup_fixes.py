"""Regression tests for Whisper phonetic follow-ups, colour matching, and more_options."""

import csv
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.main import create_app
from app.models.request_models import ExtractedIntent
from app.models.response_models import ProductCard
from app.services.catalogue_client import RetrievalResult, map_record_to_product
from app.services.llm_client import LLMResult

CATALOGUE_PATH = ROOT_DIR / "data" / "synthetic_furniture_catalogue.csv"


def _load_csv() -> list[ProductCard]:
    items: list[ProductCard] = []
    with CATALOGUE_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            card = map_record_to_product(row)
            if card is not None:
                items.append(card)
    return items


class _FakeCat:
    def __init__(self, products: list[ProductCard]) -> None:
        self._products = products

    def status(self):
        return True, "ok", "test"

    async def retrieve(self, query: str, context: Optional[dict[str, Any]] = None) -> RetrievalResult:
        return RetrievalResult(products=self._products, source="langflow")


class _FakeLLM:
    def status(self):
        return False, "unconfigured", "test"

    async def extract_intent(self, **kwargs) -> Optional[ExtractedIntent]:
        return None

    async def generate_reply(self, **kwargs) -> LLMResult:
        return LLMResult(status="unconfigured", error="not set")


def _make_client(products: Optional[list[ProductCard]] = None) -> TestClient:
    app = create_app(Settings(use_mock_catalogue=False))
    cat = _FakeCat(products if products is not None else _load_csv())
    llm = _FakeLLM()
    app.state.catalogue_client = cat
    app.state.llm_client = llm
    app.state.conversation_service._catalogue = cat
    app.state.conversation_service._llm = llm
    return TestClient(app)


def test_more_options_english_and_tanglish_and_whisper_variant():
    for phrase in [
        "show me other collections",
        "vera collections irukka",
        "veru kalakshantirukka",
        "veru kalakshanchiyirukka",
    ]:
        c = _make_client()
        sid = f"mo-{hash(phrase)}"
        r1 = c.post("/chat", json={"session_id": sid, "user_message": "20k kulla 3 seater sofa venum"})
        assert [p["product_id"] for p in r1.json()["products"]] == ["SF001"]

        r2 = c.post("/chat", json={"session_id": sid, "user_message": phrase})
        assert r2.status_code == 200
        body = r2.json()
        assert body["intent"] == "more_options"
        # Filters remain active & SF001 is NOT repeated
        assert body["filters_applied"]["category"] == "sofa"
        assert body["filters_applied"]["max_price"] == 20000.0
        assert body["filters_applied"]["seating_capacity"] == 3
        assert body["products"] == []
        assert body["needs_clarification"] is True


def test_more_options_returns_new_matching_products_when_available():
    c = _make_client()
    sid = "mo-avail"
    # Display only SF001 first (via grey filter), then clear colour and ask for more collections
    r1 = c.post("/chat", json={"session_id": sid, "user_message": "grey sofa under 20000"})
    assert [p["product_id"] for p in r1.json()["products"]] == ["SF001"]
    c.post("/chat", json={"session_id": sid, "user_message": "remove colour"})

    # Reset displayed to SF001 only to simulate a partial retrieval earlier
    sess = c.app.state.session_service.get(sid)
    sess.displayed_product_ids = ["SF001"]
    sess.excluded_product_ids = []

    r2 = c.post("/chat", json={"session_id": sid, "user_message": "vera collections irukka"})
    assert r2.json()["intent"] == "more_options"
    ids2 = [p["product_id"] for p in r2.json()["products"]]
    assert "SF001" not in ids2
    assert "SF002" in ids2


def test_grey_colour_english_and_whisper_variant():
    for phrase in [
        "is grey colour available?",
        "karek kalaril sofa irukka",
        "kirek kalaiyil sofa irukka",
    ]:
        c = _make_client()
        sid = f"col-{hash(phrase)}"
        c.post("/chat", json={"session_id": sid, "user_message": "20k kulla 3 seater sofa venum"})
        r2 = c.post("/chat", json={"session_id": sid, "user_message": phrase})
        body = r2.json()
        assert body["filters_applied"]["colour"] == "grey"
        assert body["filters_applied"]["max_price"] == 20000.0
        assert body["filters_applied"]["seating_capacity"] == 3
        assert [p["product_id"] for p in body["products"]] == ["SF001"]


def test_unrelated_messages_are_not_misclassified_as_more_options_or_grey():
    c = _make_client()
    r = c.post("/chat", json={"session_id": "unrel-1", "user_message": "Who is the prime minister of India?"})
    assert r.json()["intent"] == "out_of_scope"
    assert "colour" not in r.json()["filters_applied"]

    r2 = c.post("/chat", json={"session_id": "unrel-2", "user_message": "Enakku oru bed venum"})
    assert r2.json()["intent"] == "search"
    assert "colour" not in r2.json()["filters_applied"]

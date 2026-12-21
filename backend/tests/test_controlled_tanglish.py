"""Regression tests for controlled, short Tanglish/English response composition."""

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
    def __init__(self, products: list[ProductCard], err: Optional[str] = None) -> None:
        self._products = products
        self._err = err

    def status(self):
        return True, "ok", "test"

    async def retrieve(self, query: str, context: Optional[dict[str, Any]] = None) -> RetrievalResult:
        return RetrievalResult(products=self._products, source="unavailable" if self._err else "langflow", error=self._err)


class _FakeOllamaLLM:
    def status(self):
        return True, "ok", "test"

    async def extract_intent(self, **kwargs) -> Optional[ExtractedIntent]:
        return None

    async def generate_reply(self, **kwargs) -> LLMResult:
        # Simulate noisy Qwen3 1.7B reply — composer should replace it with clean short Tanglish/English
        return LLMResult(text="NOISY ECHO FROM 1.7B", status="ok", backend="ollama", used_fallback=False)


def _client(cat: Optional[_FakeCat] = None) -> TestClient:
    app = create_app(Settings(use_mock_catalogue=False))
    c = cat or _FakeCat(_load_csv())
    l = _FakeOllamaLLM()
    app.state.catalogue_client = c
    app.state.llm_client = l
    app.state.conversation_service._catalogue = c
    app.state.conversation_service._llm = l
    return TestClient(app)


def test_controlled_tanglish_ten_queries_and_no_echoing():
    c = _client()
    sid = "tg-10"

    # 1. Study table recommendation (no echoing, short Tanglish)
    r1 = c.post("/chat", json={"session_id": sid, "user_message": "enna best study table kudunga"}).json()
    assert "enna best study table" not in r1["assistant_message"].lower()
    assert "NOISY ECHO" not in r1["assistant_message"]
    assert "sir" in r1["assistant_message"].lower()
    assert len(r1["assistant_message"]) < 200

    # 2. Best sofa (shows options directly, asks seating preference)
    r2 = c.post("/chat", json={"session_id": sid, "user_message": "enna best sofa kudunga"}).json()
    assert "enna best sofa" not in r2["assistant_message"].lower()
    assert "seating" in r2["assistant_message"].lower()
    assert len(r2["products"]) >= 2

    # 3. 20k sofa (mentions ₹20,000 and exact prices)
    r3 = c.post("/chat", json={"session_id": sid, "user_message": "20k kulla sofa venum"}).json()
    assert "₹20,000" in r3["assistant_message"]
    assert "₹12,999" in r3["assistant_message"] or "₹18,999" in r3["assistant_message"]

    # 4. Grey 3-seater (direct availability answer)
    r4 = c.post("/chat", json={"session_id": sid, "user_message": "grey colour la 3 seater venum"}).json()
    assert [p["product_id"] for p in r4["products"]] == ["SF001"]
    assert "Aero 3-Seater Sofa" in r4["assistant_message"]
    assert "₹18,999" in r4["assistant_message"]

    # 5. Dimensions detail on current product
    r5 = c.post("/chat", json={"session_id": sid, "user_message": "indha model oda dimensions enna"}).json()
    assert r5["intent"] == "dimensions_detail"
    assert "182 x 82 x 86 cm" in r5["assistant_message"]

    # 6. Storage table
    r6 = c.post("/chat", json={"session_id": "tg-stor", "user_message": "storage irukkura table venum"}).json()
    assert "storage irukkura" not in r6["assistant_message"].lower()

    # 7. More collections when none left
    r7 = c.post("/chat", json={"session_id": sid, "user_message": "vera edhavadhu collections irukka"}).json()
    assert r7["intent"] == "more_options"
    assert r7["products"] == []
    assert "vera matching models available illa" in r7["assistant_message"].lower()

    # 8. Bed query
    r8 = c.post("/chat", json={"session_id": "tg-bed", "user_message": "enakku bed venum"}).json()
    assert "enakku bed venum" not in r8["assistant_message"].lower()
    assert len(r8["products"]) >= 1

    # 9. English global browse under 1 lakh -> responds in ENGLISH!
    r9 = c.post("/chat", json={"session_id": "tg-en", "user_message": "show me all furniture under 1 lakh"}).json()
    assert r9["intent"] == "browse_all"
    assert "sir" not in r9["assistant_message"].lower()
    assert "Found " in r9["assistant_message"]


def test_retrieval_error_does_not_leak_internal_details_to_customer():
    c = _client(cat=_FakeCat([], err="ConnectionRefusedError: 127.0.0.1:7860 stack trace"))
    r = c.post("/chat", json={"session_id": "err-clean", "user_message": "sofa venum"}).json()
    assert "ConnectionRefusedError" not in r["assistant_message"]
    assert "7860" not in r["assistant_message"]
    assert "stack trace" not in r["assistant_message"].lower()
    assert r["warnings"]  # technical detail still preserved in warnings[] for debugging

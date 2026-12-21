"""Regression tests for strict bed budget enforcement, bed_size, and storage filters."""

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


def _make_client() -> TestClient:
    app = create_app(Settings(use_mock_catalogue=False))
    cat = _FakeCat(_load_csv())
    llm = _FakeLLM()
    app.state.catalogue_client = cat
    app.state.llm_client = llm
    app.state.conversation_service._catalogue = cat
    app.state.conversation_service._llm = llm
    return TestClient(app)


def test_bed_budget_persistence_and_queen_under_20k():
    c = _make_client()
    sid = "bed-flow-1"

    # 1. Best bed without budget -> returns all 5 beds
    r1 = c.post("/chat", json={"session_id": sid, "user_message": "Enakku best bed suggest pannu"})
    assert r1.status_code == 200
    assert r1.json()["filters_applied"]["category"] == "bed"
    assert len(r1.json()["products"]) == 5

    # 2. Set 20k budget -> ONLY BD004 (11,999) eligible; NO bed > 20k
    r2 = c.post("/chat", json={"session_id": sid, "user_message": "Ennoda budget 20k dha"})
    assert r2.json()["filters_applied"]["category"] == "bed"
    assert r2.json()["filters_applied"]["max_price"] == 20000.0
    assert [p["product_id"] for p in r2.json()["products"]] == ["BD004"]

    # 3. Ask for more beds -> budget 20k persists, no other beds <= 20k exist
    r3 = c.post("/chat", json={"session_id": sid, "user_message": "More beds irukka?"})
    assert r3.json()["filters_applied"]["max_price"] == 20000.0
    assert all(p["price"] <= 20000.0 for p in r3.json()["products"])

    # 4. Ask for queen-size bed under 20k -> MUST return [] (no queen bed <= 20k; NEVER substitute BD004!)
    r4 = c.post("/chat", json={"session_id": sid, "user_message": "Queen size bed venum"})
    assert r4.json()["filters_applied"]["bed_size"] == "queen"
    assert r4.json()["filters_applied"]["max_price"] == 20000.0
    assert r4.json()["products"] == []
    assert r4.json()["needs_clarification"] is True

    # 5. Raise budget to 40k -> replaces 20k, returns queen beds <= 40k (BD001=22999, BD005=31999)
    r5 = c.post("/chat", json={"session_id": sid, "user_message": "Budget 40k"})
    assert r5.json()["filters_applied"]["max_price"] == 40000.0
    assert {p["product_id"] for p in r5.json()["products"]} == {"BD001", "BD005"}
    assert all(p["price"] <= 40000.0 for p in r5.json()["products"])

    # 6. Ask for beds again -> 40k budget and queen size persist
    r6 = c.post("/chat", json={"session_id": sid, "user_message": "Beds kaatu"})
    assert r6.json()["filters_applied"]["max_price"] == 40000.0
    assert {p["product_id"] for p in r6.json()["products"]} == {"BD001", "BD005"}


def test_bed_storage_filter_excludes_items_without_storage_info():
    c = _make_client()
    r = c.post("/chat", json={"session_id": "bed-stor", "user_message": "Bed with storage venum"})
    ids = {p["product_id"] for p in r.json()["products"]}
    assert r.json()["filters_applied"]["requires_storage"] is True
    # Only BD001 (under-bed clearance for storage boxes) and BD003 (hydraulic storage bed) mention storage
    assert ids == {"BD001", "BD003"}
    assert "BD002" not in ids
    assert "BD004" not in ids


def test_bed_cheaper_alternative():
    c = _make_client()
    sid = "bed-cheap"
    r1 = c.post("/chat", json={"session_id": sid, "user_message": "King bed venum"})
    assert [p["product_id"] for p in r1.json()["products"]] == ["BD002"]  # 38,999
    r2 = c.post("/chat", json={"session_id": sid, "user_message": "Idha vida cheaper ah irukka?"})
    assert r2.json()["filters_applied"]["max_price"] < 38999.0
    assert all(p["price"] < 38999.0 for p in r2.json()["products"])

"""Regression tests A-F for category switching, global browse, and context reset rules."""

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
        self.last_query: Optional[str] = None

    def status(self):
        return True, "ok", "test"

    async def retrieve(self, query: str, context: Optional[dict[str, Any]] = None) -> RetrievalResult:
        self.last_query = query
        return RetrievalResult(products=self._products, source="langflow")


class _FakeLLM:
    def __init__(self) -> None:
        self.last_context: Optional[dict[str, Any]] = None

    def status(self):
        return False, "unconfigured", "test"

    async def extract_intent(self, **kwargs) -> Optional[ExtractedIntent]:
        return None

    async def generate_reply(self, **kwargs) -> LLMResult:
        self.last_context = kwargs.get("session_context")
        return LLMResult(status="unconfigured", error="not set")


def _make_client() -> tuple[TestClient, _FakeCat, _FakeLLM]:
    cat = _FakeCat(_load_csv())
    llm = _FakeLLM()
    app = create_app(Settings(use_mock_catalogue=False))
    app.state.catalogue_client = cat
    app.state.llm_client = llm
    app.state.conversation_service._catalogue = cat
    app.state.conversation_service._llm = llm
    return TestClient(app), cat, llm


# Sequence A: Sofa under 20k -> other sofas -> select 2-seater -> verify 2-seater returned
def test_sequence_a_sofa_more_then_two_seater():
    c, _, _ = _make_client()
    sid = "seq-a"
    r1 = c.post("/chat", json={"session_id": sid, "user_message": "Sofa under 20000"})
    assert {p["product_id"] for p in r1.json()["products"]} == {"SF001", "SF002"}

    r2 = c.post("/chat", json={"session_id": sid, "user_message": "Vera edhachum sofa irukka"})
    assert r2.json()["intent"] == "more_options"
    assert r2.json()["products"] == []

    r3 = c.post("/chat", json={"session_id": sid, "user_message": "2 seater venum"})
    assert r3.json()["filters_applied"]["seating_capacity"] == 2
    assert r3.json()["filters_applied"]["max_price"] == 20000.0
    assert [p["product_id"] for p in r3.json()["products"]] == ["SF002"]


# Sequence B: Sofa (with wall_colour) -> switch to study table -> no sofa context leaked
def test_sequence_b_switch_sofa_to_study_table():
    c, _, llm = _make_client()
    sid = "seq-b"
    c.post("/chat", json={"session_id": sid, "user_message": "3 seater sofa under 20000"})
    c.post("/chat", json={"session_id": sid, "user_message": "Ennoda house wall colour blue"})

    r = c.post("/chat", json={"session_id": sid, "user_message": "Enakku oru study table venum best quality la"})
    body = r.json()
    assert body["filters_applied"]["category"] == "study table"
    assert "seating_capacity" not in body["filters_applied"]
    assert "wall_colour" not in llm.last_context
    assert "dimensions" in llm.last_context["relevant_followup_topics"]
    assert all((p["category"] or "").lower() == "study table" for p in body["products"])
    # History must NOT be erased
    assert c.get(f"/session/{sid}").json()["history_length"] == 6


# Sequence C: Study table -> all furniture under 1 lakh -> multiple categories returned
def test_sequence_c_study_table_to_browse_all_under_one_lakh():
    c, cat, llm = _make_client()
    sid = "seq-c"
    c.post("/chat", json={"session_id": sid, "user_message": "Enakku oru study table venum"})

    r = c.post("/chat", json={"session_id": sid, "user_message": "1 lakh budget kulla ella furnitures um ennaku kaami"})
    body = r.json()
    assert body["intent"] == "browse_all"
    assert "category" not in body["filters_applied"]
    assert body["filters_applied"]["max_price"] == 100000.0
    categories = {p["category"] for p in body["products"]}
    assert len(categories) >= 4
    assert "sofa" in cat.last_query and "bed" in cat.last_query
    assert llm.last_context["mode"] == "browse_all_categories"


# Sequence D: Browse all -> return to sofa -> sofa retrieval works again
def test_sequence_d_browse_all_then_return_to_sofa():
    c, _, _ = _make_client()
    sid = "seq-d"
    c.post("/chat", json={"session_id": sid, "user_message": "1 lakh budget kulla ella furnitures um ennaku kaami"})
    r = c.post("/chat", json={"session_id": sid, "user_message": "Sofa kaatu"})
    assert r.json()["filters_applied"]["category"] == "sofa"
    assert all((p["category"] or "").lower() == "sofa" for p in r.json()["products"])
    assert len(r.json()["products"]) >= 5


# Sequence E: Change budget from 1 lakh to 15,000 -> replaces previous budget
def test_sequence_e_replace_one_lakh_budget_with_15000():
    c, _, _ = _make_client()
    sid = "seq-e"
    c.post("/chat", json={"session_id": sid, "user_message": "1 lakh budget kulla ella furnitures um ennaku kaami"})
    r = c.post("/chat", json={"session_id": sid, "user_message": "15000 kulla kaatu"})
    assert r.json()["filters_applied"]["max_price"] == 15000.0
    assert all(p["price"] <= 15000.0 for p in r.json()["products"])


# Sequence F: Ask for all furniture -> no old category-specific filter restricts results
def test_sequence_f_browse_all_clears_old_category_specific_filters():
    c, _, _ = _make_client()
    sid = "seq-f"
    c.post("/chat", json={"session_id": sid, "user_message": "grey 3 seater wooden sofa under 30000"})
    r = c.post("/chat", json={"session_id": sid, "user_message": "Show all furniture under 1 lakh"})
    filters = r.json()["filters_applied"]
    assert "category" not in filters
    assert "colour" not in filters
    assert "material" not in filters
    assert "seating_capacity" not in filters
    assert filters["max_price"] == 100000.0
    assert len({p["category"] for p in r.json()["products"]}) >= 4

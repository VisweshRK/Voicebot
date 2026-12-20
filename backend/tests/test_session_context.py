"""Automated tests for session management and contextual follow-up handling."""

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


def _load_catalogue() -> list[ProductCard]:
    items: list[ProductCard] = []
    with CATALOGUE_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            card = map_record_to_product(row)
            if card is not None:
                items.append(card)
    return items


class _FakeCatalogue:
    def __init__(self, products: list[ProductCard]) -> None:
        self._products = products

    def status(self) -> tuple[bool, str, str]:
        return True, "ok", "test"

    async def retrieve(self, query: str, context: Optional[dict[str, Any]] = None) -> RetrievalResult:
        return RetrievalResult(products=self._products, raw_text="", source="langflow")


class _FakeLLM:
    def status(self) -> tuple[bool, str, str]:
        return False, "unconfigured", "test"

    async def extract_intent(self, **kwargs) -> Optional[ExtractedIntent]:
        return None

    async def generate_reply(self, **kwargs) -> LLMResult:
        return LLMResult(status="unconfigured", error="not set")


def _make_client() -> TestClient:
    app = create_app(Settings(use_mock_catalogue=False))
    fake_cat = _FakeCatalogue(_load_catalogue())
    fake_llm = _FakeLLM()
    app.state.catalogue_client = fake_cat
    app.state.llm_client = fake_llm
    app.state.conversation_service._catalogue = fake_cat
    app.state.conversation_service._llm = fake_llm
    return TestClient(app)


def test_create_new_session_endpoint():
    client = _make_client()
    r = client.post("/session/new")
    assert r.status_code == 200
    sid = r.json()["session_id"]
    assert sid.startswith("sess-")
    state = client.get(f"/session/{sid}")
    assert state.status_code == 200
    assert state.json()["history_length"] == 0


def test_change_colour_retains_category_and_budget():
    client = _make_client()
    sid = client.post("/session/new").json()["session_id"]
    client.post("/chat", json={"session_id": sid, "user_message": "I need a sofa under 20000."})
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "Show me a grey one."})
    assert r2.status_code == 200
    body = r2.json()
    assert body["filters_applied"] == {"category": "sofa", "max_price": 20000.0, "colour": "grey"}
    assert [p["product_id"] for p in body["products"]] == ["SF001"]


def test_changed_budget_replaces_previous_budget():
    client = _make_client()
    sid = client.post("/session/new").json()["session_id"]
    client.post("/chat", json={"session_id": sid, "user_message": "sofa under 20000"})
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "sofa under 15000"})
    assert r2.json()["filters_applied"]["max_price"] == 15000.0
    assert [p["product_id"] for p in r2.json()["products"]] == ["SF002"]


def test_remove_budget_restriction():
    client = _make_client()
    sid = client.post("/session/new").json()["session_id"]
    client.post("/chat", json={"session_id": sid, "user_message": "sofa under 20000"})
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "Remove the budget restriction."})
    assert r2.status_code == 200
    assert "max_price" not in r2.json()["filters_applied"]
    assert len(r2.json()["products"]) >= 5


def test_show_me_another_one_excludes_current():
    client = _make_client()
    sid = client.post("/session/new").json()["session_id"]
    r1 = client.post("/chat", json={"session_id": sid, "user_message": "sofa under 20000"})
    first_id = r1.json()["products"][0]["product_id"]
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "Show me another one."})
    ids2 = [p["product_id"] for p in r2.json()["products"]]
    assert ids2
    assert first_id not in ids2


def test_idha_vida_cheaper_filters_below_current_price():
    client = _make_client()
    sid = client.post("/session/new").json()["session_id"]
    r1 = client.post("/chat", json={"session_id": sid, "user_message": "grey sofa under 20000"})
    assert r1.json()["products"][0]["product_id"] == "SF001"  # 18999
    # Remove colour so cheaper alternative SF002 (12999) can match
    client.post("/chat", json={"session_id": sid, "user_message": "remove colour"})
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "Idha vida cheaper ah irukka?"})
    assert all(p["price"] < 18999 for p in r2.json()["products"])
    assert r2.json()["products"][0]["product_id"] == "SF002"


def test_wooden_material_followup():
    client = _make_client()
    sid = client.post("/session/new").json()["session_id"]
    client.post("/chat", json={"session_id": sid, "user_message": "Show me a sofa"})
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "What about a wooden one?"})
    assert r2.json()["filters_applied"]["material"] == "wood"
    assert [p["product_id"] for p in r2.json()["products"]] == ["SF004"]


def test_previous_product_resolution_and_ambiguous_case():
    client = _make_client()
    # Ambiguous case on fresh session
    sid_empty = client.post("/session/new").json()["session_id"]
    r_amb = client.post("/chat", json={"session_id": sid_empty, "user_message": "Show me the previous product."})
    assert r_amb.json()["needs_clarification"] is True
    assert r_amb.json()["products"] == []

    # Valid previous product after switching from grey sofa (SF001) to wooden sofa (SF004)
    sid = client.post("/session/new").json()["session_id"]
    client.post("/chat", json={"session_id": sid, "user_message": "grey sofa"})
    client.post("/chat", json={"session_id": sid, "user_message": "Show me another one."})
    r_prev = client.post("/chat", json={"session_id": sid, "user_message": "Show me the previous product."})
    assert [p["product_id"] for p in r_prev.json()["products"]] == ["SF001"]


def test_independent_sessions_do_not_mix_and_unknown_session():
    client = _make_client()
    s1 = client.post("/session/new").json()["session_id"]
    s2 = client.post("/session/new").json()["session_id"]
    client.post("/chat", json={"session_id": s1, "user_message": "grey sofa under 20000"})
    client.post("/chat", json={"session_id": s2, "user_message": "dining table"})

    st1 = client.get(f"/session/{s1}").json()
    st2 = client.get(f"/session/{s2}").json()
    assert st1["preferred_category"] == "sofa"
    assert st1["preferred_colour"] == "grey"
    assert st1["max_price"] == 20000.0
    assert st2["preferred_category"] == "dining table"
    assert st2["preferred_colour"] is None
    assert st2["max_price"] is None

    # History order preserved
    assert st1["history"][0]["role"] == "user"
    assert st1["history"][1]["role"] == "assistant"

    # Unknown session handled gracefully
    assert client.get("/session/does-not-exist").status_code == 404
    assert client.delete("/session/does-not-exist").status_code == 200


def test_update_preferences_hook_for_llm():
    from app.services.session_service import SessionService

    svc = SessionService()
    ctx = svc.create_new()
    ctx.update_preferences(category="sofa", max_price=25000, colour="teal", other_preferences={"style": "modern"})
    assert ctx.preferred_category == "sofa"
    assert ctx.max_price == 25000.0
    assert ctx.preferred_colour == "teal"
    assert ctx.other_preferences == {"style": "modern"}

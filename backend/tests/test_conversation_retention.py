"""Regression tests for multi-turn context retention, wall_colour, more_options, and fallback flagging."""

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
    def __init__(self, result: Optional[LLMResult] = None) -> None:
        self._result = result or LLMResult(status="unconfigured", error="not set")
        self.last_context: Optional[dict[str, Any]] = None

    def status(self):
        return self._result.status == "ok", self._result.status, "test"

    async def extract_intent(self, **kwargs) -> Optional[ExtractedIntent]:
        return None

    async def generate_reply(self, **kwargs) -> LLMResult:
        self.last_context = kwargs.get("session_context")
        return self._result


def _make_client(llm: Optional[_FakeLLM] = None) -> tuple[TestClient, _FakeLLM]:
    fake_llm = llm or _FakeLLM()
    fake_cat = _FakeCat(_load_csv())
    app = create_app(Settings(use_mock_catalogue=False))
    app.state.catalogue_client = fake_cat
    app.state.llm_client = fake_llm
    app.state.conversation_service._catalogue = fake_cat
    app.state.conversation_service._llm = fake_llm
    return TestClient(app), fake_llm


def test_six_turn_real_world_conversation_retains_full_context():
    client, fake_llm = _make_client()
    sid = "conv-6-turn"

    # Turn 1: sofa under 20k
    r1 = client.post("/chat", json={"session_id": sid, "user_message": "20k kulla sofa venum"})
    assert r1.status_code == 200
    assert {p["product_id"] for p in r1.json()["products"]} == {"SF001", "SF002"}

    # Turn 2: ask for additional sofas (both SF001 & SF002 already shown -> honest empty)
    r2 = client.post("/chat", json={"session_id": sid, "user_message": "Vera edhachum sofa irukka?"})
    assert r2.status_code == 200
    assert r2.json()["intent"] == "more_options"
    assert r2.json()["products"] == []
    assert r2.json()["filters_applied"]["category"] == "sofa"
    assert r2.json()["filters_applied"]["max_price"] == 20000.0

    # Turn 3: select 3-seater (must retain category + budget)
    r3 = client.post("/chat", json={"session_id": sid, "user_message": "Enakku 3 seater venum"})
    assert r3.status_code == 200
    assert r3.json()["filters_applied"]["seating_capacity"] == 3
    assert r3.json()["filters_applied"]["max_price"] == 20000.0

    # Turn 4: ask for other collections (retains category + budget + seating)
    r4 = client.post("/chat", json={"session_id": sid, "user_message": "Other collections irukka?"})
    assert r4.status_code == 200
    assert r4.json()["intent"] == "more_options"
    assert r4.json()["filters_applied"]["seating_capacity"] == 3

    # Turn 5: house wall colour is blue -> MUST store wall_colour, NOT overwrite product colour!
    r5 = client.post("/chat", json={"session_id": sid, "user_message": "Ennoda house wall colour blue"})
    assert r5.status_code == 200
    assert r5.json()["intent"] == "room_context"
    assert "colour" not in r5.json()["filters_applied"]
    assert fake_llm.last_context["wall_colour"] == "blue"
    sess5 = client.get(f"/session/{sid}").json()
    assert sess5["wall_colour"] == "blue"
    assert sess5["preferred_colour"] is None
    assert sess5["seating_capacity"] == 3
    assert sess5["max_price"] == 20000.0

    # Turn 6: ask whether grey 3-seater is available -> retains budget, seating, AND wall_colour!
    r6 = client.post("/chat", json={"session_id": sid, "user_message": "Grey colour la irukka?"})
    assert r6.status_code == 200
    body6 = r6.json()
    assert body6["intent"] == "availability"
    assert body6["filters_applied"]["category"] == "sofa"
    assert body6["filters_applied"]["max_price"] == 20000.0
    assert body6["filters_applied"]["seating_capacity"] == 3
    assert body6["filters_applied"]["colour"] == "grey"
    assert body6["filters_applied"]["available_only"] is True
    assert [p["product_id"] for p in body6["products"]] == ["SF001"]
    assert fake_llm.last_context["wall_colour"] == "blue"


def test_fallback_response_is_explicitly_flagged():
    client, _ = _make_client(
        llm=_FakeLLM(
            LLMResult(
                text="Fallback reply",
                needs_clarification=True,
                status="ok",
                backend="fallback",
                used_fallback=True,
            )
        )
    )
    r = client.post("/chat", json={"session_id": "fb-flag", "user_message": "20k kulla sofa venum"})
    assert r.status_code == 200
    assert any("fallback" in w.lower() for w in r.json()["warnings"])


def test_changing_budget_and_seating_preserves_other_context():
    client, _ = _make_client()
    sid = "upd-1"
    client.post("/chat", json={"session_id": sid, "user_message": "20k kulla 3 seater sofa venum"})
    client.post("/chat", json={"session_id": sid, "user_message": "Ennoda house wall colour blue"})
    r = client.post("/chat", json={"session_id": sid, "user_message": "30k kulla 2 seater"})
    st = client.get(f"/session/{sid}").json()
    assert st["preferred_category"] == "sofa"
    assert st["max_price"] == 30000.0
    assert st["seating_capacity"] == 2
    assert st["wall_colour"] == "blue"


def test_llm_timeout_default_covers_ollama_cold_start():
    settings = Settings()
    assert settings.llm_timeout_sec >= 60.0

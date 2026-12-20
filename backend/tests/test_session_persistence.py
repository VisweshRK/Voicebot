import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.response_models import ProductCard
from app.services.session_service import SessionService


def test_session_restores_after_restart_and_reset(tmp_path):
    path = str(tmp_path / "sessions.sqlite")
    first = SessionService(db_path=path)
    session = first.get_or_create("sample")
    session.max_price = 20000
    session.record_displayed_products([ProductCard(product_id="SF001", product_name="Aero")])
    first.append_turn(session, "assistant", "Aero is available.")
    second = SessionService(db_path=path)
    restored = second.get("sample")
    assert restored.max_price == 20000
    assert restored.get_product_by_id("SF001").product_name == "Aero"
    assert restored.history == session.history
    assert second.reset("sample")
    assert SessionService(db_path=path).get("sample") is None

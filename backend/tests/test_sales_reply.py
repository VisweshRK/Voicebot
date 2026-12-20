import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.response_models import ProductCard
from app.services.llm_client import validate_sales_reply


def test_reply_rejects_unlisted_price_and_product():
    products = [ProductCard(product_id="SF001", product_name="Aero Sofa", price=18999)]
    valid = '{"assistant_text":"Aero costs 18999 rupees.","needs_clarification":false,"referenced_product_ids":["SF001"]}'
    assert validate_sales_reply(valid, products).referenced_product_ids == ["SF001"]
    with pytest.raises(ValueError):
        validate_sales_reply(valid.replace("18999", "10000"), products)
    with pytest.raises(ValueError):
        validate_sales_reply(valid.replace("SF001", "SF999"), products)

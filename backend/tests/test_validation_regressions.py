"""Regression tests added during Phase 5 validation pass."""
from __future__ import annotations

from app.models.response_models import ProductCard
from app.services.catalogue_client import _parse_float, map_record_to_product, parse_products_from_text
from app.services.product_filter import apply_strict_filters, filter_products
from app.services.session_service import SessionService


def test_parse_float_currency_prefix_and_sign():
    assert _parse_float("Rs. 12,999") == 12999.0
    assert _parse_float("₹27,999") == 27999.0
    assert _parse_float("INR 18999") == 18999.0
    assert _parse_float("-500") == -500.0
    assert _parse_float("19.999.00") is None
    assert _parse_float("N/A") is None
    assert _parse_float(None) is None
    assert _parse_float(True) is None


def test_map_record_handles_rs_prefix_and_nan_image():
    card = map_record_to_product({
        "product_id": "X1",
        "product_name": "Test Sofa",
        "price": "Rs. 12,999",
        "image_url": "nan",
        "colour": "N/A",
        "properties": {"junk": 1},
    })
    assert card is not None
    assert card.price == 12999.0
    assert card.image_url is None
    assert card.colour is None


def test_parse_inline_duplicates_keeps_valid_image_without_header_bleed():
    raw = (
        "Furniture Product Information  Product ID: SF004 Product Name: Oakline Wooden Sofa "
        "Category: Sofa Price: ₹27999 Colour: Brown Material: Sheesham Wood "
        "Seating Capacity: 3.0 Availability: In Stock Product Image: nan\n"
        "Furniture Product Information  Product ID: SF004 Product Name: Oakline Wooden Sofa "
        "Category: Sofa Price: ₹27999 Colour: Brown Material: Sheesham Wood "
        "Seating Capacity: 3.0 Availability: In Stock Product Image: https://example.com/sf004.jpg"
    )
    parsed = parse_products_from_text(raw)
    assert len(parsed) == 1
    assert parsed[0].product_id == "SF004"
    assert parsed[0].price == 27999.0
    assert parsed[0].image_url == "https://example.com/sf004.jpg"


def test_filter_rejects_zero_price_supports_tanglish_colours_and_deduplicates():
    items = [
        ProductCard(product_id="P1", product_name="Valid Blue", category="Sofa", price=15000.0, colour="Navy Blue", availability="In Stock"),
        ProductCard(product_id="P1", product_name="Duplicate Blue", category="Sofa", price=15000.0, colour="Navy Blue", availability="In Stock"),
        ProductCard(product_id="P2", product_name="Zero Price", category="Sofa", price=0.0, colour="Blue", availability="In Stock"),
        ProductCard(product_id="P3", product_name="Grey Sofa", category="Sofa", price=18000.0, colour="Grey", availability="In Stock"),
    ]
    res = apply_strict_filters(items, category="sofa", max_price=20000)
    assert [p.product_id for p in res.products] == ["P1", "P3"]
    assert [p.product_id for p in filter_products(items, colour="neelam")] == ["P1", "P2"]
    assert [p.product_id for p in filter_products(items, colour="neelam", max_price=20000)] == ["P1"]
    assert [p.product_id for p in filter_products(items, colour="saambal")] == ["P3"]


def test_session_service_evicts_oldest_when_over_max_sessions():
    ss = SessionService(max_history_turns=2, max_sessions=5, ttl_sec=3600.0)
    for i in range(12):
        ss.get_or_create(f"s-{i}")
    assert len(ss._sessions) == 5
    assert ss.get("s-0") is None
    assert ss.get("s-11") is not None

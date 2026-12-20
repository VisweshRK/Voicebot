"""Automated tests for strict furniture product filtering.

Loads the existing `data/synthetic_furniture_catalogue.csv` read-only via the
existing `map_record_to_product` mapper. Never modifies the catalogue file.
"""

import csv
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.response_models import ProductCard
from app.services.catalogue_client import map_record_to_product
from app.services.product_filter import apply_strict_filters

CATALOGUE_PATH = ROOT_DIR / "data" / "synthetic_furniture_catalogue.csv"


def _load_catalogue() -> list[ProductCard]:
    products: list[ProductCard] = []
    with CATALOGUE_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            card = map_record_to_product(row)
            if card is not None:
                products.append(card)
    return products


# 1. Products below budget
def test_products_below_budget():
    catalogue = _load_catalogue()
    res = apply_strict_filters(catalogue, category="sofa", max_price=20000)
    assert res.no_matching_products is False
    assert len(res.products) == 2
    assert {p.product_id for p in res.products} == {"SF001", "SF002"}
    assert all(p.price is not None and p.price < 20000 for p in res.products)
    assert res.filters_applied == {"category": "sofa", "max_price": 20000}


# 2. Products exactly at budget
def test_products_exactly_at_budget():
    catalogue = _load_catalogue()
    res = apply_strict_filters(catalogue, category="sofa", max_price=18999)
    assert "SF001" in {p.product_id for p in res.products}
    assert any(p.price == 18999 for p in res.products)
    assert all(p.price is not None and p.price <= 18999 for p in res.products)


# 3. Products above budget excluded
def test_products_above_budget_excluded():
    catalogue = _load_catalogue()
    res = apply_strict_filters(catalogue, category="sofa", max_price=15000)
    ids = {p.product_id for p in res.products}
    assert ids == {"SF002"}
    assert "SF001" not in ids  # 18999 > 15000
    assert "SF003" not in ids  # 34999 > 15000
    assert "SF004" not in ids  # 27999 > 15000


# 4. Category filtering
def test_category_filtering():
    catalogue = _load_catalogue()
    res = apply_strict_filters(catalogue, category="dining tables")
    assert res.no_matching_products is False
    assert {p.product_id for p in res.products} == {"DT001", "DT002", "DT003", "DT004"}
    assert "Product ID: DT001" in res.retrieved_product_context


# 5. Colour filtering
def test_colour_filtering():
    catalogue = _load_catalogue()
    res = apply_strict_filters(catalogue, category="sofa", colour="grey")
    ids = {p.product_id for p in res.products}
    assert "SF001" in ids
    assert "SF002" not in ids  # Beige
    assert "SF005" not in ids  # Teal


# 6. Multiple simultaneous filters (category + budget + colour + seating + material + availability)
def test_multiple_simultaneous_filters():
    catalogue = _load_catalogue()
    res = apply_strict_filters(
        catalogue,
        category="sofa",
        max_price=20000,
        colour="grey",
        material="fabric",
        seating_capacity=3,
        available_only=True,
    )
    assert res.no_matching_products is False
    assert [p.product_id for p in res.products] == ["SF001"]
    assert res.filters_applied == {
        "category": "sofa",
        "max_price": 20000,
        "colour": "grey",
        "material": "fabric",
        "seating_capacity": 3,
        "available_only": True,
    }


# 7. No matching products
def test_no_matching_products():
    catalogue = _load_catalogue()
    res = apply_strict_filters(catalogue, category="sofa", max_price=5000)
    assert res.products == []
    assert res.no_matching_products is True
    assert res.retrieved_product_context == "No matching products found."


# 8. Missing or invalid prices handled safely
def test_missing_or_invalid_prices():
    items = [
        ProductCard(product_id="X1", product_name="No Price Sofa", category="Sofa", price=None, availability="In Stock"),
        ProductCard(product_id="X2", product_name="NaN Price Sofa", category="Sofa", price=float("nan"), availability="In Stock"),
        ProductCard(product_id="X3", product_name="Negative Price Sofa", category="Sofa", price=-100.0, availability="In Stock"),
        ProductCard(product_id="X4", product_name="Inf Price Sofa", category="Sofa", price=math.inf, availability="In Stock"),
        ProductCard(product_id="X5", product_name="Valid Price Sofa", category="Sofa", price=12000.0, availability="In Stock"),
    ]
    res = apply_strict_filters(items, category="sofa", max_price=15000)
    assert [p.product_id for p in res.products] == ["X5"]


# 9. Unavailable products excluded
def test_unavailable_products_excluded():
    catalogue = _load_catalogue()
    beds_all = apply_strict_filters(catalogue, category="bed")
    beds_avail = apply_strict_filters(catalogue, category="bed", available_only=True)
    assert "BD005" in {p.product_id for p in beds_all.products}  # Out of Stock
    assert "BD005" not in {p.product_id for p in beds_avail.products}

    wardrobes_avail = apply_strict_filters(catalogue, category="wardrobe", available_only=True)
    assert "WR004" not in {p.product_id for p in wardrobes_avail.products}  # Out of Stock


# 10. Preservation of image URLs, product IDs, and non-mutation of original list
def test_preserves_image_urls_and_does_not_mutate_input():
    img_url = "https://cdn.prompthero.com/example-sofa-image.jpg"
    original = [
        ProductCard(
            product_id="SF004",
            product_name="Oakline Wooden Sofa",
            category="Sofa",
            price=27999,
            colour="Brown",
            material="Sheesham Wood",
            dimensions="190 x 85 x 90 cm",
            seating_capacity=3,
            availability="In Stock",
            image_url=img_url,
        ),
        ProductCard(
            product_id="SF999",
            product_name="Expensive Sofa",
            category="Sofa",
            price=99999,
            availability="In Stock",
        ),
    ]
    snapshot_len = len(original)
    res = apply_strict_filters(original, category="sofa", max_price=30000)

    assert len(original) == snapshot_len  # original list untouched
    assert len(res.products) == 1
    assert res.products[0].product_id == "SF004"
    assert res.products[0].image_url == img_url
    assert f"Product Image URL: {img_url}" in res.retrieved_product_context

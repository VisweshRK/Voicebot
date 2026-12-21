"""Exact deterministic product filtering executed in Python after retrieval.

The LLM is never allowed to override these filters. Missing product attributes
are treated as unknown and never assumed to match a required constraint.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.models.response_models import ProductCard


@dataclass
class FilteredProductsResult:
    """Structured output returned by strict Python product filtering."""

    products: list[ProductCard] = field(default_factory=list)
    retrieved_product_context: str = ""
    filters_applied: dict[str, Any] = field(default_factory=dict)
    no_matching_products: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "products": [p.model_dump() for p in self.products],
            "retrieved_product_context": self.retrieved_product_context,
            "filters_applied": dict(self.filters_applied),
            "no_matching_products": self.no_matching_products,
        }

_CATEGORY_ALIASES: dict[str, str] = {
    "sofa": "sofa",
    "sofas": "sofa",
    "couch": "sofa",
    "sectional": "sofa",
    "bed": "bed",
    "beds": "bed",
    "cot": "bed",
    "dining table": "dining table",
    "dining tables": "dining table",
    "dining set": "dining table",
    "dining": "dining table",
    "chair": "chair",
    "chairs": "chair",
    "office chair": "chair",
    "wardrobe": "wardrobe",
    "wardrobes": "wardrobe",
    "cupboard": "wardrobe",
    "almira": "wardrobe",
    "almirah": "wardrobe",
    "study table": "study table",
    "study tables": "study table",
    "study desk": "study table",
    "desk": "study table",
    "desks": "study table",
    "work desk": "study table",
    "writing table": "study table",
}

_COLOUR_SYNONYMS: dict[str, set[str]] = {
    "grey": {"grey", "gray", "charcoal"},
    "gray": {"grey", "gray", "charcoal"},
    "saambal": {"grey", "gray", "charcoal"},
    "charcoal": {"charcoal", "grey", "gray"},
    "white": {"white", "off white", "off-white", "ivory"},
    "vellai": {"white", "off white", "off-white", "ivory"},
    "black": {"black", "matte black"},
    "karuppu": {"black", "matte black"},
    "brown": {"brown", "natural brown", "honey brown", "dark brown", "teak brown", "walnut", "dark walnut", "oak", "natural oak"},
    "pazhuppu": {"brown", "natural brown", "honey brown", "dark brown", "teak brown", "walnut", "dark walnut", "oak", "natural oak"},
    "walnut": {"walnut", "dark walnut", "brown"},
    "oak": {"oak", "natural oak", "light brown"},
    "beige": {"beige", "cream"},
    "blue": {"blue", "navy blue", "navy"},
    "neelam": {"blue", "navy blue", "navy"},
    "navy": {"navy", "navy blue", "blue"},
    "teal": {"teal"},
    "mustard": {"mustard", "yellow"},
    "yellow": {"yellow", "mustard"},
    "manjal": {"yellow", "mustard"},
    "green": {"green"},
    "pachai": {"green"},
    "red": {"red"},
    "sivappu": {"red"},
}

_AVAILABLE_VALUES = {"in stock", "limited stock", "available"}
_UNAVAILABLE_VALUES = {"out of stock", "unavailable", "sold out", "discontinued"}


def normalize_category(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    return _CATEGORY_ALIASES.get(cleaned, cleaned)


def normalize_colour(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    if cleaned in {"gray"}:
        return "grey"
    return cleaned


def _colour_matches(product_colour: Optional[str], requested_colour: str) -> bool:
    if not product_colour:
        return False
    prod = product_colour.strip().lower()
    req = normalize_colour(requested_colour) or ""
    if not req:
        return False
    if prod == req:
        return True
    accepted = _COLOUR_SYNONYMS.get(req, {req})
    return prod in accepted or any(tok == prod for tok in accepted)


def _is_available(availability: Optional[str]) -> Optional[bool]:
    if not availability:
        return None
    val = availability.strip().lower()
    if val in _AVAILABLE_VALUES:
        return True
    if val in _UNAVAILABLE_VALUES:
        return False
    if "out of stock" in val or "unavailable" in val:
        return False
    if "in stock" in val or "limited stock" in val or "available" in val:
        return True
    return None


def _parse_dimensions_numbers(dim_text: str) -> list[float]:
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", dim_text)]


def _dimensions_match(product_dimensions: Optional[str], requested: str) -> bool:
    if not product_dimensions:
        return False
    prod_low = product_dimensions.strip().lower()
    req_low = requested.strip().lower()
    if req_low in prod_low:
        return True
    # If caller specified "under 180 cm" / "max 180", compare first dimension (width/length)
    under_match = re.search(r"(?:under|below|max|<=?)\s*(\d+(?:\.\d+)?)", req_low)
    if under_match:
        limit = float(under_match.group(1))
        nums = _parse_dimensions_numbers(prod_low)
        return bool(nums) and nums[0] <= limit
    return False


def _is_valid_price(price: Optional[float]) -> bool:
    if price is None or isinstance(price, bool):
        return False
    try:
        val = float(price)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val) and val > 0


def format_product_context(products: list[ProductCard]) -> str:
    """Build readable product context text from matching products without inventing fields."""
    if not products:
        return "No matching products found."

    blocks: list[str] = []
    for p in products:
        price_str = f"₹{int(round(p.price)):,}" if _is_valid_price(p.price) else "Not specified"
        lines = [
            f"Product ID: {p.product_id}",
            f"Product Name: {p.product_name}",
            f"Category: {p.category or 'Not specified'}",
            f"Description: {p.description or 'Not specified'}",
            f"Price: {price_str}",
            f"Colour: {p.colour or 'Not specified'}",
            f"Material: {p.material or 'Not specified'}",
            f"Dimensions: {p.dimensions or 'Not specified'}",
            f"Seating Capacity: {p.seating_capacity if p.seating_capacity is not None else 'Not specified'}",
            f"Availability: {p.availability or 'Not specified'}",
            f"Product Image URL: {p.image_url or 'Not specified'}",
        ]
        blocks.append("\n".join(lines))
    return "\n\n---\n\n".join(blocks)


def apply_strict_filters(
    products: list[ProductCard],
    *,
    category: Optional[str] = None,
    max_price: Optional[float] = None,
    colour: Optional[str] = None,
    exclude_colours: Optional[list[str]] = None,
    material: Optional[str] = None,
    seating_capacity: Optional[int] = None,
    bed_size: Optional[str] = None,
    requires_storage: Optional[bool] = None,
    dimensions: Optional[str] = None,
    available_only: Optional[bool] = None,
) -> FilteredProductsResult:
    """Apply strict filters without mutating input products and return structured result."""
    filters_applied: dict[str, Any] = {}
    if category:
        filters_applied["category"] = normalize_category(category)
    if max_price is not None:
        filters_applied["max_price"] = max_price
    if colour:
        filters_applied["colour"] = normalize_colour(colour)
    if exclude_colours:
        filters_applied["exclude_colours"] = [normalize_colour(c) for c in exclude_colours if c]
    if material:
        filters_applied["material"] = material.strip().lower()
    if seating_capacity is not None:
        filters_applied["seating_capacity"] = seating_capacity
    if bed_size:
        filters_applied["bed_size"] = bed_size.strip().lower()
    if requires_storage is True:
        filters_applied["requires_storage"] = True
    if dimensions:
        filters_applied["dimensions"] = dimensions.strip()
    if available_only is True:
        filters_applied["available_only"] = True

    matched = filter_products(
        list(products),
        category=category,
        max_price=max_price,
        colour=colour,
        exclude_colours=exclude_colours,
        material=material,
        seating_capacity=seating_capacity,
        bed_size=bed_size,
        requires_storage=requires_storage,
        dimensions=dimensions,
        available_only=available_only,
    )
    return FilteredProductsResult(
        products=matched,
        retrieved_product_context=format_product_context(matched),
        filters_applied=filters_applied,
        no_matching_products=len(matched) == 0,
    )


def filter_products(
    products: list[ProductCard],
    *,
    category: Optional[str] = None,
    max_price: Optional[float] = None,
    colour: Optional[str] = None,
    exclude_colours: Optional[list[str]] = None,
    material: Optional[str] = None,
    seating_capacity: Optional[int] = None,
    bed_size: Optional[str] = None,
    requires_storage: Optional[bool] = None,
    dimensions: Optional[str] = None,
    available_only: Optional[bool] = None,
) -> list[ProductCard]:
    """Apply exact structured filters to candidate products."""
    norm_category = normalize_category(category)
    excluded = {normalize_colour(c) for c in (exclude_colours or []) if c}
    norm_bed_size = bed_size.strip().lower() if bed_size else None

    result: list[ProductCard] = []
    seen_ids: set[str] = set()
    for p in products:
        if p.product_id in seen_ids:
            continue
        if norm_category:
            p_cat = normalize_category(p.category)
            if p_cat != norm_category:
                continue

        if max_price is not None:
            if not _is_valid_price(p.price) or float(p.price) > max_price:
                continue

        if seating_capacity is not None:
            if p.seating_capacity is None or p.seating_capacity != seating_capacity:
                continue

        if norm_bed_size:
            # Check actual product name / description text — NEVER substitute seating_capacity for bed size
            text_blob = f"{p.product_name or ''} {p.description or ''}".lower()
            if not re.search(rf"\b{re.escape(norm_bed_size)}\b", text_blob):
                continue

        if requires_storage is True:
            # Match only when product explicitly mentions storage in name or description
            text_blob = f"{p.product_name or ''} {p.description or ''}".lower()
            if "storage" not in text_blob:
                continue

        if colour:
            if not _colour_matches(p.colour, colour):
                continue

        if excluded:
            if not p.colour:
                continue
            p_col = normalize_colour(p.colour)
            if p_col in excluded:
                continue

        if material:
            if not p.material or material.strip().lower() not in p.material.strip().lower():
                continue

        if dimensions:
            if not _dimensions_match(p.dimensions, dimensions):
                continue

        if available_only is True:
            if _is_available(p.availability) is not True:
                continue

        seen_ids.add(p.product_id)
        result.append(p)

    return result

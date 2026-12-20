"""Helpers for the structured ``conversation_context``.

Person 3 (and :class:`llm_tts.demo_session.ConversationSession`) stores the
turn state in a structured shape::

    {
      "customer_preferences": {
        "category": "sofa",
        "budget": 20000,
        "seating_capacity": null,
        "colour": null,
        "material": null,
        "style": null
      },
      "current_product": null,
      "previous_products": [],
      "conversation_intent": "product_discovery"
    }

The rest of the module (prompt, sales reasoning, fallback, guard) was written
against the older flat shape (``{"category": "sofa", "seating": 3, ...}``).
:func:`flatten_context` bridges both: it accepts either shape and returns a
flat, normalized dict so every consumer sees the same keys.
"""
from __future__ import annotations

import re
from typing import Any

# Canonical order used by ConversationSession.context() and docs.
PREFERENCE_FIELDS: tuple[str, ...] = (
    "category",
    "budget",
    "seating_capacity",
    "colour",
    "material",
    "style",
)

# Canonical field -> accepted aliases (structured + legacy flat spellings).
PREF_ALIASES: dict[str, tuple[str, ...]] = {
    "category": ("category", "product_type", "furniture_type"),
    "budget": ("budget", "max_budget", "budget_max", "budget_range", "price_range"),
    "seating_capacity": ("seating_capacity", "seating", "seats", "capacity"),
    "colour": ("colour", "color", "preferred_colour", "preferred_color"),
    "material": ("material", "preferred_material", "fabric", "upholstery"),
    "style": ("style", "design", "preferred_style"),
}

_PRODUCT_KEYS = ("current_product", "current_product_id", "current_item", "discussing")
_PREVIOUS_KEYS = (
    "previous_products", "recommended_products", "shown_products", "last_products",
    "previous_product_ids",
)
_PASSTHROUGH_KEYS = (
    "history", "messages", "chat_history", "conversation", "turns", "recent_messages",
)


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() in {"none", "null", "n/a"}:
            return None
    return value


def _as_int(value: Any) -> int | None:
    value = _clean(value)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k|thousand|lakh|lac|lakhs)\b", text)
    if m:
        mult = 1000 if m.group(2) in ("k", "thousand") else 100_000
        return int(float(m.group(1)) * mult)
    digits = re.sub(r"[^\d]", "", text.split(".")[0])
    return int(digits) if digits else None


def _normalize_pref(field: str, value: Any) -> Any:
    value = _clean(value)
    if value is None:
        return None
    if field == "budget":
        return _as_int(value)
    if field == "seating_capacity":
        return _as_int(value)
    if field == "category":
        return str(value).strip().lower() or None
    if field == "colour":
        low = str(value).strip().lower()
        return "grey" if low == "gray" else (low or None)
    return str(value).strip() or None


def extract_preferences(context: dict[str, Any] | None) -> dict[str, Any]:
    """Return the six canonical customer preferences (``None`` when not given).

    ``customer_preferences`` wins when present; legacy flat keys are accepted as
    a fallback.  Values are never inferred from ``current_product`` or
    ``previous_products`` -- only explicit preference fields are read.
    """
    out: dict[str, Any] = {field: None for field in PREFERENCE_FIELDS}
    if not isinstance(context, dict):
        return out
    nested = context.get("customer_preferences")
    nested_low = (
        {str(k).strip().lower(): v for k, v in nested.items()}
        if isinstance(nested, dict) else {}
    )
    flat_low = {str(k).strip().lower(): v for k, v in context.items()}

    for field in PREFERENCE_FIELDS:
        found = None
        for alias in PREF_ALIASES[field]:
            if alias in nested_low and _clean(nested_low[alias]) is not None:
                found = nested_low[alias]
                break
        if found is None:
            for alias in PREF_ALIASES[field]:
                if alias in flat_low and _clean(flat_low[alias]) is not None:
                    found = flat_low[alias]
                    break
        out[field] = _normalize_pref(field, found)
    return out


def flatten_context(context: dict[str, Any] | None) -> dict[str, Any]:
    """Flat, normalized view of a structured or legacy conversation context.

    Flat keys: ``budget``, ``category``, ``seating`` (and ``seating_capacity``),
    ``colour``, ``material``, ``style`` plus ``current_product``,
    ``previous_products``, ``conversation_intent``, history and any extra notes.
    Unspecified preferences are omitted so callers never mistake ``None`` for a
    confirmed filter.
    """
    if not isinstance(context, dict):
        return {}
    flat: dict[str, Any] = {}
    for key, value in context.items():
        if key is None:
            continue
        k = str(key).strip().lower()
        if k == "customer_preferences" or _clean(value) is None:
            continue
        flat[k] = value

    prefs = extract_preferences(context)
    for field in PREFERENCE_FIELDS:
        value = prefs.get(field)
        if value is not None:
            flat[field] = value
    # Downstream code historically used ``seating``; keep both spellings in sync.
    if prefs.get("seating_capacity") is not None:
        flat["seating"] = prefs["seating_capacity"]
        flat["seating_capacity"] = prefs["seating_capacity"]
    elif "seating" in flat and flat["seating"] not in (None, ""):
        seats = _as_int(flat["seating"])
        if seats is not None:
            flat["seating"] = seats
            flat["seating_capacity"] = seats

    # Normalize numeric budget coming from a legacy string field.
    if flat.get("budget") is not None:
        budget = _as_int(flat["budget"])
        if budget is not None:
            flat["budget"] = budget

    return flat


def context_intent(context: dict[str, Any] | None) -> str | None:
    """Return the stored conversation intent, if any."""
    if not isinstance(context, dict):
        return None
    for key in ("conversation_intent", "intent"):
        value = context.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


def has_budget(context: dict[str, Any] | None) -> bool:
    return extract_preferences(context).get("budget") is not None


def has_seating(context: dict[str, Any] | None) -> bool:
    return extract_preferences(context).get("seating_capacity") is not None


__all__ = [
    "PREFERENCE_FIELDS",
    "PREF_ALIASES",
    "context_intent",
    "extract_preferences",
    "flatten_context",
    "has_budget",
    "has_seating",
]

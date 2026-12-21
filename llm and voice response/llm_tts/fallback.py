"""Rule-based Tanglish fallback responder.

Used ONLY when neither local llama-server nor Ollama is reachable (or when the
caller explicitly asks for ``LLM_BACKEND=fallback``).  It keeps the product
demo alive with short, grounded, template-based Tanglish replies, following the
same grounding rules as the system prompt: it only ever mentions products and
prices supplied in ``retrieved_products`` / ``conversation_context``.

It is intentionally simple and deterministic - it is a safety net, not the
"intelligent" part of the product.
"""
from __future__ import annotations

import re
from typing import Any

from .context import flatten_context
from .formatting import format_inr
from .schema import LLMReply

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

CATEGORY_WORDS: dict[str, str] = {
    "sofa": "sofa", "sofas": "sofa", "couch": "sofa", "settee": "sofa",
    "chair": "chair", "chairs": "chair", "recliner": "recliner",
    "table": "table", "dining table": "dining table", "dining": "dining table",
    "coffee table": "coffee table", "study table": "study table", "desk": "study table",
    "bed": "bed", "cot": "bed", "double bed": "bed", "single bed": "bed",
    "wardrobe": "wardrobe", "almirah": "wardrobe", "cupboard": "wardrobe",
    "bookshelf": "bookshelf", "shelf": "bookshelf", "rack": "bookshelf",
    "mattress": "mattress", "tv unit": "tv unit", "tv stand": "tv unit",
    "dressing table": "dressing table", "swing": "swing", "bench": "bench",
    "stool": "stool", "diwan": "diwan",
}

STYLE_WORDS: dict[str, str] = {
    "modern": "modern", "contemporary": "modern", "minimal": "minimal", "minimalist": "minimal",
    "wooden": "wooden", "wood": "wooden", "teak": "teak", "sheesham": "sheesham",
    "fabric": "fabric", "leather": "leather", "velvet": "velvet", "royal": "royal",
    "luxury": "luxury", "traditional": "traditional", "l shape": "l-shape", "l-shape": "l-shape",
}

MATERIAL_WORDS: dict[str, str] = {
    "engineered wood": "engineered wood", "sheesham wood": "sheesham wood", "solid wood": "solid wood",
    "fabric": "fabric", "leatherette": "leatherette", "leather": "leather", "velvet": "velvet",
    "wooden": "wood", "wood": "wood", "teak": "teak", "sheesham": "sheesham", "oak": "oak",
    "walnut": "walnut", "metal": "metal", "steel": "steel", "glass": "glass",
}

# Style tokens that are really material words; kept out of the separate
# ``style`` preference so a "leather sofa" sets material=leather, not style=leather.
MATERIAL_STYLE_WORDS: frozenset[str] = frozenset({
    "fabric", "leather", "velvet", "wood", "wooden", "teak", "sheesham",
})

COLOUR_WORDS: tuple[str, ...] = (
    "red", "blue", "green", "brown", "grey", "gray", "black", "white", "beige", "cream",
    "yellow", "pink", "teal", "mustard", "orange", "purple", "maroon", "walnut", "charcoal",
    "ivory", "olive", "tan", "navy",
)

REJECTION_WORDS = (
    "costly", "costlier", "expensive", "romba jaasti", "romba jasthi", "jaasti", "jasthi",
    "too much", "venam", "vendaam", "vendam", "waste", "pidikala", "pudikala", "not good",
)
CHEAPER_WORDS = ("cheap", "affordable", "kammi", "kuraiva", "budget", "vera edhavadhu", "alternative", "alternatives")
LARGER_WORDS = ("perusa", "periyadhu", "periyadha", "bigger", "big", "large", "larger")
COLOUR_CHANGE_WORDS = ("vera colour", "vera color", "another colour", "another color", "different colour", "different color", "veru colour", "other colour", "other color")
RECALL_WORDS = ("munnadi", "munnadi kaamicha", "earlier", "previous", "already shown", "adhu venam", "adhu vendam", "first one", "second one", "mudhal", "pona turn")
GREETING_WORDS = ("hi", "hello", "hey", "vanakkam", "good morning", "good evening", "namaste")

UNCLEAR_TOKENS = {"uh", "uhh", "uhmm", "umm", "um", "hmm", "hm", "ah", "ka", "tha", "th", "pa", "ma", "en", "ena", "huh", "eh", "oh", "sorry", "what"}

# Words that point to a *specific* product variant. When nothing was retrieved
# these decide between "sorry, not available right now" and "tell me more".
SPECIFIC_HINTS: tuple[str, ...] = (
    "king size", "king-size", "queen size", "water bed", "waterbed", "l-shape", "l shape", "corner",
    "6 seater", "six seater", "4 seater", "four seater", "2 seater", "two seater", "3 seater", "three seater",
    "single bed", "double bed", "bunk", "storage bed", "hydraulic", "massage", "recliner", "gaming", "office chair",
    "study table", "dressing table", "tv unit", "bookshelf", "swing", "jhula", "teak", "sheesham", "leather", "velvet",
)
AVAILABILITY_QUESTIONS: tuple[str, ...] = (
    "irukka", "irukkaa", "kidaikkuma", "kidaikuma", "available", "stock", "do you have", "venuma",
)

# Categories where seating capacity is a natural clarifying question.
SEATING_CATEGORIES = {"sofa", "chair", "recliner", "dining table"}

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "single": 1, "double": 2, "triple": 3, "oru": 1, "rendu": 2, "moonu": 3, "naalu": 4, "anju": 5,
}


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _lower_dict(product: Any) -> dict[str, Any]:
    if not isinstance(product, dict):
        return {}
    return {str(k).strip().lower(): v for k, v in product.items()}


def _product_name(p: dict[str, Any]) -> str:
    for key in ("name", "title", "product_name"):
        if p.get(key):
            return str(p[key]).strip()
    return ""


def _product_price(p: dict[str, Any]) -> int | None:
    for key in ("price", "price_inr", "selling_price", "offer_price", "sale_price"):
        if key in p and p[key] not in (None, ""):
            if isinstance(p[key], (int, float)) and not isinstance(p[key], bool):
                return int(p[key])
            digits = re.sub(r"[^\d]", "", str(p[key]).split(".")[0])
            if digits:
                return int(digits)
    return None


def _product_seating(p: dict[str, Any]) -> int | None:
    for key in ("seating_capacity", "seating", "seats", "capacity"):
        if key in p and p[key] not in (None, ""):
            if isinstance(p[key], (int, float)) and not isinstance(p[key], bool):
                return int(p[key])
            m = re.search(r"\d+", str(p[key]))
            if m:
                return int(m.group())
    return None


def _product_colour(p: dict[str, Any]) -> str:
    for key in ("colour", "color", "colours", "colors"):
        if p.get(key):
            return str(p[key]).strip()
    return ""


def _product_in_stock(p: dict[str, Any]) -> bool | None:
    for key in ("availability", "stock", "in_stock", "available", "stock_status"):
        if key in p and p[key] not in (None, ""):
            value = p[key]
            if isinstance(value, bool):
                return value
            low = str(value).strip().lower()
            if low in {"true", "yes", "available", "instock", "in_stock", "in stock"}:
                return True
            if low in {"false", "no", "unavailable", "outofstock", "out_of_stock", "out of stock", "sold out"}:
                return False
    return None


def parse_budget(text: str) -> int | None:
    """Extract a rupee budget from free text: '20k', '20,000', '1.5 lakh'."""
    low = text.lower().replace(",", "")
    m = re.search(r"(?:₹|rs\.?\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(k|thousand)\b", low)
    if m:
        return int(float(m.group(1)) * 1000)
    m = re.search(r"(?:₹|rs\.?\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(lakh|lac|lakhs)\b", low)
    if m:
        return int(float(m.group(1)) * 100_000)
    m = re.search(r"(?:budget|kulla|kull|within|under|below|kezha|keela)\D{0,12}(\d{3,7})", low)
    if m:
        return int(m.group(1))
    m = re.search(r"(?:₹|rs\.?\s*|inr\s*)(\d{3,7})", low)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{3,7})\b", low)
    if m:
        return int(m.group(1))
    return None


def parse_seating(text: str) -> int | None:
    low = text.lower()
    m = re.search(r"(\d)\s*-?\s*seat(?:er|ers)?\b", low)
    if m:
        return int(m.group(1))
    for word, value in _WORD_NUMBERS.items():
        # "three seater", "three-seater" and "three seater" (space OR hyphen, not both required)
        if re.search(rf"\b{word}\b[\s-]*seat(?:er|ers)?\b", low):
            return value
    if "seater" in low or "seat" in low:
        return None
    return None


def parse_category(text: str) -> str | None:
    low = text.lower()
    for phrase in sorted(CATEGORY_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            return CATEGORY_WORDS[phrase]
    return None


def parse_styles(text: str) -> list[str]:
    low = text.lower()
    return [canon for word, canon in STYLE_WORDS.items() if re.search(rf"\b{re.escape(word)}\b", low)]


def parse_material(text: str) -> str | None:
    """Extract an explicit material preference ("leather", "engineered wood")."""
    low = text.lower()
    for word in sorted(MATERIAL_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", low):
            return MATERIAL_WORDS[word]
    return None


def parse_colours(text: str) -> list[str]:
    low = text.lower()
    found = []
    for colour in COLOUR_WORDS:
        if re.search(rf"\b{colour}\b", low):
            canon = "grey" if colour == "gray" else colour
            if canon not in found:
                found.append(canon)
    return found


def _has_any(low: str, phrases: tuple[str, ...]) -> bool:
    return any(p in low for p in phrases)


def is_unclear(text: str) -> bool:
    stripped = re.sub(r"[^a-zA-Z0-9\s]", " ", text).strip().lower()
    if not stripped:
        return True
    tokens = stripped.split()
    if all(tok in UNCLEAR_TOKENS for tok in tokens):
        return True
    if len(stripped.replace(" ", "")) <= 1:
        return True
    return False


def _extract_signals(user_text: str, context: dict[str, Any]) -> dict[str, Any]:
    low = user_text.lower()
    ctx = flatten_context(context)
    budget = parse_budget(user_text)
    if budget is None:
        raw_budget = ctx.get("budget") or ctx.get("max_budget")
        if isinstance(raw_budget, (int, float)):
            budget = int(raw_budget)
        elif raw_budget not in (None, ""):
            budget = parse_budget(str(raw_budget))
    seating = parse_seating(user_text)
    if seating is None:
        raw_seating = ctx.get("seating") or ctx.get("seating_capacity")
        if raw_seating not in (None, ""):
            seating = _product_seating(_lower_dict({"seating": raw_seating}))
    category = parse_category(user_text) or (str(ctx.get("category")).lower() if ctx.get("category") else None)
    colours = parse_colours(user_text)
    if not colours:
        raw_colour = ctx.get("colour") or ctx.get("color")
        if raw_colour:
            colours = parse_colours(str(raw_colour))
    styles = parse_styles(user_text)
    if not styles:
        raw_style = ctx.get("style")
        if raw_style:
            styles = parse_styles(str(raw_style))
    return {
        "low": low,
        "budget": budget,
        "seating": seating,
        "category": category,
        "colours": colours,
        "styles": styles,
        "material": parse_material(user_text) or (str(ctx.get("material")) if ctx.get("material") else None),
        "rejection": _has_any(low, REJECTION_WORDS),
        "cheaper": _has_any(low, CHEAPER_WORDS),
        "larger": _has_any(low, LARGER_WORDS),
        "colour_change": _has_any(low, COLOUR_CHANGE_WORDS) or bool(re.search(r"(vera|veru|other|another|different)\s+colou?r", low)),
        "recall": _has_any(low, RECALL_WORDS),
        "greeting": _has_any(low, GREETING_WORDS) and len(low.split()) <= 4,
        "comparison": any(w in low for w in ("compare", "comparison", "difference", " vs ", "versus")),
    }


def _current_product_from_context(ctx: dict[str, Any], products: list[dict[str, Any]]) -> dict[str, Any] | None:
    for key in ("current_product", "current_product_id", "current_item"):
        value = ctx.get(key)
        if isinstance(value, dict):
            return _lower_dict(value)
        if value not in (None, "") and products:
            # Current product given only as an id: try to match it in the products.
            for p in products:
                pid = p.get("id") or p.get("product_id") or p.get("sku")
                if pid is not None and str(pid) == str(value):
                    return p
    return None


def _previous_products_from_context(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in ("previous_products", "recommended_products", "shown_products", "last_products"):
        value = ctx.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    out.append(_lower_dict(item))
        elif isinstance(value, dict):
            out.append(_lower_dict(value))
        if out:
            break
    return out


def _clean_products(retrieved_products: list[Any]) -> list[dict[str, Any]]:
    cleaned = []
    for item in retrieved_products or []:
        if isinstance(item, dict):
            cleaned.append(_lower_dict(item))
    return [p for p in cleaned if _product_name(p)]


def _offer_line(p: dict[str, Any]) -> str:
    name = _product_name(p)
    price = _product_price(p)
    extras = []
    colour = _product_colour(p)
    material = str(p.get("material") or p.get("fabric") or "").strip()
    if colour:
        extras.append(f"{colour} colour")
    if material:
        extras.append(material)
    detail = f" ({', '.join(extras)})" if extras else ""
    if price is not None:
        return f"{name}{detail}, price {format_inr(price)} rupees"
    return f"{name}{detail}"


def seating_question(category: str | None, budget: int | None = None) -> str:
    """One seating-only clarification, never a budget question.

    This is the exact style requested for Issue 1: "Sure sir! Ungalukku
    2-seater venuma, 3-seater venuma, illa L-shape sofa venuma?"
    """
    if category == "sofa":
        options = "Ungalukku 2-seater venuma, 3-seater venuma, illa L-shape sofa venuma?"
    elif category == "dining table":
        options = "Ungalukku 4-seater venuma, 6-seater venuma?"
    elif category in SEATING_CATEGORIES:
        options = "Ungalukku evlo seat venum? 2-seater venuma, 3-seater venuma?"
    else:
        options = "Ungalukku 2-seater venuma, 3-seater venuma?"
    if budget is not None:
        return f"Seri sir, {format_inr(budget)} rupees budget note pannitten. {options}"
    return f"Sure sir! {options}"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def rule_based_reply(
    user_text: str,
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
) -> LLMReply:
    """Compose a short, grounded, polite Tanglish reply without an LLM."""
    context = conversation_context or {}
    ctx = flatten_context(context)
    products = _clean_products(list(retrieved_products or []))
    signals = _extract_signals(user_text or "", context)

    low_text = (user_text or "").lower()
    if is_unclear(user_text or "") or "speech was unclear" in low_text or "customer said nothing" in low_text:
        return LLMReply("Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?", True)

    # Direct-answer intents must never turn into a product recommendation.
    from .intent import (
        INTENT_ALTERNATIVES,
        INTENT_COMPARISON,
        INTENT_MEMORY_RECALL,
        INTENT_ORDER_TRACKING,
        INTENT_OUT_OF_SCOPE,
        INTENT_PRODUCT_DETAIL,
        classify_intent,
        memory_field,
        memory_recall_reply,
        order_tracking_reply,
        out_of_scope_reply,
        product_detail_reply,
    )

    intent = classify_intent(user_text or "", context)
    if intent == INTENT_MEMORY_RECALL:
        reply_text, needs = memory_recall_reply(context, memory_field(user_text or ""))
        return LLMReply(reply_text, needs)
    if intent == INTENT_PRODUCT_DETAIL:
        reply_text, needs = product_detail_reply(context, products, user_text or "")
        return LLMReply(reply_text, needs)
    if intent == INTENT_ORDER_TRACKING:
        reply_text, needs = order_tracking_reply()
        return LLMReply(reply_text, needs)
    if intent == INTENT_OUT_OF_SCOPE:
        reply_text, needs = out_of_scope_reply(context, user_text or "")
        return LLMReply(reply_text, needs)

    current = _current_product_from_context(ctx, products)
    previous = _previous_products_from_context(ctx)
    current_price = _product_price(current) if current else None
    current_colour = _product_colour(current).lower() if current else ""
    low = signals["low"]

    # 1) Rejection / "too costly" -> cheaper alternative
    if signals["rejection"] and not signals["recall"]:
        if current_price is None and products:
            current_price = _product_price(products[0])
        cheaper = [p for p in products if _product_price(p) is not None and (current_price is None or _product_price(p) < current_price)]
        cheaper.sort(key=lambda p: _product_price(p) or 0)
        if cheaper:
            best = cheaper[0]
            return LLMReply(
                f"Puriyudhu sir! Idha vida affordable-ah irukkura alternative {_offer_line(best)}. Idha paakalama?",
                False,
            )
        if products:
            cheapest = min(products, key=lambda p: _product_price(p) or 0)
            return LLMReply(
                f"Puriyudhu sir! Indha options-la idha vida cheap-ah edhuvum illa. {_offer_line(cheapest)} dhaan best option. Budget konjam kooda pannalama?",
                True,
            )
        return LLMReply("Puriyudhu sir! Ungaloda budget-kku suitable option ippo stock-la illa. Budget evlo varum nu sollunga, naan paakuren?", True)

    # 2) Asking for another colour
    if signals["colour_change"]:
        diff = [p for p in products if _product_colour(p) and _product_colour(p).lower() != current_colour]
        if diff:
            best = diff[0]
            return LLMReply(f"Sure sir! {_offer_line(best)} irukku. Idha paakalama?", False)
        if products:
            return LLMReply("Sorry sir, indha options-la vera colour-la edhuvum illa. Vera style illa budget la paakalama?", True)
        return LLMReply("Sure sir! Ungalukku enna colour venum? Sollunga, naan paakuren.", True)

    # 3) Asking for something bigger / larger
    if signals["larger"]:
        def size_key(p: dict[str, Any]) -> tuple[int, int]:
            return (_product_seating(p) or 0, _product_price(p) or 0)
        current_size = size_key(current) if current else (0, 0)
        bigger = [p for p in products if size_key(p) > current_size]
        if bigger:
            bigger.sort(key=size_key, reverse=True)
            best = bigger[0]
            return LLMReply(f"Kandippa sir! Idha vida perusa {_offer_line(best)} irukku. Idha paakalama?", False)
        if products:
            largest = max(products, key=size_key)
            return LLMReply(f"Sorry sir, indha options-la idha vida perusa edhuvum illa. Available-la periya option {_offer_line(largest)} dhaan. Idha paakalama?", True)
        return LLMReply("Sure sir! Evlo seat venum, illa enna size venum nu sollunga, naan suitable option paakuren.", True)

    # 4) Referring back to an earlier product
    if signals["recall"]:
        pool = previous or products
        if pool:
            best = pool[0]
            return LLMReply(f"Sure sir! Munnadi paatha {_offer_line(best)} nalla option dhaan. Adha confirm pannalama?", False)
        return LLMReply("Sure sir! Edhu model-ah solreenga? Konjam product peru illa colour sollunga, naan check pannuren.", True)

    # 4b) "Vera options irukka?" -> offer different products, never the current one
    if intent == INTENT_ALTERNATIVES:
        cur_key = str(current.get("id") or current.get("name")) if current else ""
        alts = [p for p in products if str(p.get("id") or p.get("name")) != cur_key]
        if alts:
            if len(alts) > 1:
                return LLMReply(
                    f"Vera options-la {_offer_line(alts[0])} and {_offer_line(alts[1])} irukku. Edhu paakalama?",
                    False,
                )
            return LLMReply(f"Vera option-la {_offer_line(alts[0])} irukku. Idha paakalama?", False)
        if current:
            return LLMReply(
                "Sorry sir, indha preferences-la vera option ippo illa. Vera budget illa style la paakalama?",
                True,
            )
        return LLMReply("Sure sir! Enna category-la vera options venum nu sollunga?", True)

    # 4c) comparison -> mention both real products and ask a preference
    if intent == INTENT_COMPARISON and len(products) >= 2:
        return LLMReply(
            f"Compare pannina, {_offer_line(products[0])} vs {_offer_line(products[1])}. "
            "Edhu ungalukku prefer?",
            True,
        )

    # 5) Products available for this turn -> recommend the best grounded match
    if products:
        budget = signals["budget"]
        seating = signals["seating"]
        category = signals["category"]
        colours = signals["colours"]
        styles = signals["styles"]
        # Never narrow to a specific product before an important missing
        # preference (seating for sofas/chairs/dining tables) is confirmed.
        if category in SEATING_CATEGORIES and seating is None:
            return LLMReply(seating_question(category, budget), True)
        cheapest_price = min((_product_price(p) for p in products if _product_price(p) is not None), default=None)

        def score(p: dict[str, Any]) -> tuple[int, int]:
            s = 0
            price = _product_price(p)
            if budget is not None and price is not None and price <= budget:
                s += 4
            if seating is not None and _product_seating(p) == seating:
                s += 5
            haystack = " ".join(str(v).lower() for v in p.values())
            if category and category in haystack:
                s += 3
            for colour in colours:
                if colour in _product_colour(p).lower():
                    s += 3
            for style in styles:
                if style in haystack:
                    s += 2
            if _product_in_stock(p) is not False:
                s += 1
            return (s, -(price or 0))

        ranked = sorted(products, key=score, reverse=True)
        best = ranked[0]
        best_price = _product_price(best)
        if budget is not None and best_price is not None and best_price > budget and signals["cheaper"] is False and all(
            (_product_price(p) or 0) > budget for p in products
        ):
            return LLMReply(
                f"Sir, indha options-la ungaloda budget-kku ulla edhuvum illa. Cheapest option {_offer_line(best)}. Budget konjam increase pannalama?",
                True,
            )
        intro = "Sure sir!" if not (signals["cheaper"]) else "Kandippa sir!"
        text = f"{intro} Ungaloda requirements-kku {_offer_line(best)} nalla match aagum."
        if len(ranked) > 1 and score(ranked[1])[0] >= score(best)[0] - 1:
            text += f" Illa na {_offer_line(ranked[1])} option-um irukku."
        cat_low = (signals.get("category") or "").lower()
        if "bed" in cat_low:
            text += " Ungalukku single, queen illa king size venuma sir? Storage requirement irukka?"
        elif "study" in cat_low or "desk" in cat_low:
            text += " Desk dimensions illa storage drawer venuma sir?"
        elif "dining" in cat_low:
            text += " Seating capacity illa room dimensions paakkalama sir?"
        elif "wardrobe" in cat_low:
            text += " 2-door illa 3-door wardrobe venuma sir? Mirror option venuma?"
        elif "chair" in cat_low:
            text += " Office, study illa dining use-kku venuma sir?"
        elif not colours:
            text += " Vera colour illa idhoda dimensions paakkalama sir?"
        elif not styles:
            text += " Modern look prefer pannuveengala illa classic wood design venuma sir?"
        elif not signals["material"]:
            text += " Soft fabric prefer pannuveengala illa wooden finish venuma sir?"
        else:
            text += " Idhoda dimensions venuma, illa vera option compare pannalama?"
        return LLMReply(text, False)

    # 6) Greeting only
    if signals["greeting"]:
        return LLMReply("Vanakkam sir! Naan Anbu, furniture sales assistant. Ungalukku enna furniture venum?", True)

    # 7) No products retrieved
    category = signals["category"]
    specific = (
        bool(signals["seating"])
        or any(h in low for h in SPECIFIC_HINTS)
        or ("?" in low and any(q in low for q in AVAILABILITY_QUESTIONS))
    )
    if category and specific:
        return LLMReply(f"Sorry sir, ippo {category} options edhuvum stock-la illa. Vera category illa budget la paakalama?", True)
    if category in SEATING_CATEGORIES and signals["seating"] is None:
        return LLMReply(seating_question(category, signals["budget"]), True)
    if category:
        question = (
            "Enna style illa colour venum?"
            if signals["budget"] is not None
            else "Budget evlo range la paakalam?"
        )
        return LLMReply(f"Sure sir! {category.capitalize()} options paakalam. {question}", True)
    if signals["budget"] is not None:
        return LLMReply(
            f"Seri sir, {format_inr(signals['budget'])} rupees budget note pannitten. "
            "Enna furniture venum - sofa, bed, illa dining table?",
            True,
        )
    return LLMReply("Sure sir! Ungalukku enna furniture venum - sofa, bed, illa dining table?", True)


__all__ = [
    "rule_based_reply",
    "seating_question",
    "parse_budget",
    "parse_seating",
    "parse_category",
    "parse_colours",
    "parse_styles",
    "parse_material",
    "is_unclear",
]

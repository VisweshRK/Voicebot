"""Rule-based intent routing for the sales conversation.

A small local model is good at phrasing a reply but should not be trusted to
decide *what kind of turn* this is.  This module classifies each customer
utterance deterministically (Tanglish, Tamil script or English) so the session
and the sales reasoning can route it correctly:

* ``product_discovery``   - "Enakku oru sofa venum", "6 seater dining table venum"
* ``preference_update``   - "Budget 20000 kulla", "3 seater venum", "modern-ah"
* ``memory_recall``       - "En budget evlo sonnen?" (answers from state, no retrieval)
* ``product_detail``      - "Indha sofa price evlo?" (answers about current product)
* ``comparison``          - "Compare pannunga"
* ``alternatives``        - "Vera options irukka?" (excludes the current product)
* ``order_tracking``      - "Order eppo varum?"
* ``greeting``            - "Vanakkam"
* ``unclear``             - empty / meaningless speech
"""
from __future__ import annotations

import re
from typing import Any

from .context import extract_preferences, flatten_context
from .fallback import (
    COLOUR_CHANGE_WORDS,
    LARGER_WORDS,
    RECALL_WORDS,
    REJECTION_WORDS,
    _current_product_from_context,
    _has_any,
    _product_colour,
    _product_name,
    _product_price,
    _product_seating,
    is_unclear,
    parse_budget,
    parse_category,
    parse_colours,
    parse_material,
    parse_seating,
    parse_styles,
)
from .formatting import format_inr

INTENT_PRODUCT_DISCOVERY = "product_discovery"
INTENT_PREFERENCE_UPDATE = "preference_update"
INTENT_MEMORY_RECALL = "memory_recall"
INTENT_PRODUCT_DETAIL = "product_detail"
INTENT_COMPARISON = "comparison"
INTENT_ALTERNATIVES = "alternatives"
INTENT_ORDER_TRACKING = "order_tracking"
INTENT_OUT_OF_SCOPE = "out_of_scope"
INTENT_GREETING = "greeting"
INTENT_UNCLEAR = "unclear"

# Intents whose answer is produced deterministically from state (no LLM call
# and no product retrieval).
DIRECT_INTENTS: frozenset[str] = frozenset({
    INTENT_MEMORY_RECALL, INTENT_PRODUCT_DETAIL, INTENT_ORDER_TRACKING, INTENT_OUT_OF_SCOPE,
})

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_ORDER_RE = re.compile(
    r"\b(?:"
    r"order\s+(?:status|tracking|track|id|number|details|eppo|when|enna|epdi)"
    r"|(?:track|tracking)\s+(?:my\s+|the\s+)?order"
    r"|(?:my\s+|the\s+)?order\s+(?:varum|vandhucha|vandhurukka|deliver|delivery)"
    r"|delivery\s+(?:status|date|time|eppo|when|enna)"
    r"|when\s+will\s+.*\b(?:come|arrive|deliver|reach)"
    r"|shipment|shipping\s+status|courier|parcel|dispatch"
    r")\b",
    re.IGNORECASE,
)

_MEMORY_CUE_RE = re.compile(
    r"\b(?:sonnen|sonna|solliten|solli|said|told|remember|nenaiv|ninaiv|"
    r"munnadi\s+naan|earlier\s+i|what\s+did\s+i|did\s+i\s+(?:say|tell)|"
    r"en\s+preferences?|en\s+requirements?|enakku\s+enna\s+venum)\b",
    re.IGNORECASE,
)
_MEMORY_POSSESSIVE_RE = re.compile(
    r"\b(?:my|en|ennoda|enoda)\s+(?:budget|seat|seater|seating|category|"
    r"colou?r|material|style|preferences?|requirements?)\b",
    re.IGNORECASE,
)
_MEMORY_QUESTION_RE = re.compile(
    r"\b(?:evlo|evvalavu|evlavu|enna|what|which|epdi|how\s+much)\b",
    re.IGNORECASE,
)
_MEMORY_FIELDS: list[tuple[str, re.Pattern[str]]] = [
    ("budget", re.compile(r"\b(?:budget|kaasu|panam|selavu|price\s+range)\b", re.IGNORECASE)),
    ("seating_capacity", re.compile(r"\b(?:seat|seater|seating|seats)\b", re.IGNORECASE)),
    ("category", re.compile(r"\b(?:category|furniture\s+type)\b", re.IGNORECASE)),
    ("colour", re.compile(r"\b(?:colou?r)\b", re.IGNORECASE)),
    ("material", re.compile(r"\b(?:material|fabric)\b", re.IGNORECASE)),
    ("style", re.compile(r"\b(?:style|design)\b", re.IGNORECASE)),
]

_PRODUCT_DETAIL_RE = re.compile(
    r"(?:\b(?:price|cost|rate)\b.*\b(?:indha|idhu|adhu|idha|adha|this|that|it|product|sofa|bed|table|chair|recliner|wardrobe)\b"
    r"|\b(?:evlo|how\s+much)\b.*\b(?:indha|idhu|adhu|idha|adha|this|that|it|product|sofa|bed|table|chair|recliner|wardrobe)\b"
    r"|\b(?:indha|idhu|adhu|idha|adha|this|that)\b.*\b(?:price|cost|rate|evlo|details?|material|colou?r|dimensions?|size|specs?|pathi|about)\b"
    r"|\b(?:details?|specs?|dimensions?|pathi)\b.*\b(?:indha|idhu|adhu|product|sofa|bed|table|chair|recliner|wardrobe)\b"
    r"|\b(?:price|cost|rate)\s+evlo\b|\bevlo\s+(?:price|cost|rate)\b"
    r"|\bmaterial\s+(?:enna|what)\b|\bcolou?r\s+(?:enna|what)\b|\bdimensions?\s+(?:enna|what)\b)",
    re.IGNORECASE,
)

_ALTERNATIVES_RE = re.compile(
    r"\b(?:"
    r"(?:vera|veru|other|another|different|more|innum|extra|additiona?l)\s+"
    r"(?:options?|option|models?|model|products?|product|choices?|choice|sofas?|couch|beds?|tables?|chairs?|recliners?|wardrobes?)"
    r"|alternatives?|any\s+other|anything\s+else|vera\s+edhavadhu|edhavadhu\s+irukka"
    r")\b",
    re.IGNORECASE,
)

_COMPARISON_WORDS = ("compare", "comparison", "difference", " vs ", "versus")
_GREETING_WORDS = ("hi", "hello", "hey", "vanakkam", "good morning", "good evening", "namaste")
_DISCOVERY_CUES = (
    "venum", "vendum", "thevai", "want", "need", "looking for", "paakuren", "paakalam",
    "show me", "suggest", "recommend", "kudunga", "kaattu",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _low(text: str) -> str:
    return (text or "").lower()


def _is_greeting(low: str) -> bool:
    return _has_any(low, _GREETING_WORDS) and len(low.split()) <= 4 and parse_category(low) is None


def _is_comparison(low: str) -> bool:
    return any(w in low for w in _COMPARISON_WORDS)


def _is_colour_change(low: str) -> bool:
    return _has_any(low, COLOUR_CHANGE_WORDS) or bool(
        re.search(r"(vera|veru|other|another|different)\s+colou?r", low)
    )


def _is_alternatives(text: str) -> bool:
    low = _low(text)
    if not low.strip():
        return False
    # A cheaper / another-colour / bigger / recall request is handled by its
    # own, more specific play -- not by generic alternatives.
    if (
        _has_any(low, REJECTION_WORDS)
        or _has_any(low, LARGER_WORDS)
        or _has_any(low, RECALL_WORDS)
        or _is_colour_change(low)
    ):
        return False
    return bool(_ALTERNATIVES_RE.search(low))


def _is_product_detail(text: str) -> bool:
    low = _low(text)
    if not low.strip():
        return False
    # "Idhu romba costly" / "Idha vida cheap" are price complaints, not
    # product-detail questions.
    if _has_any(low, REJECTION_WORDS) or _is_colour_change(low):
        return False
    return bool(_PRODUCT_DETAIL_RE.search(low))


def memory_field(text: str) -> str:
    """Which stored preference is the customer asking about? ``all`` if none."""
    low = _low(text)
    for field, pattern in _MEMORY_FIELDS:
        if pattern.search(low):
            return field
    return "all"


def is_memory_recall(text: str, context: dict[str, Any] | None = None) -> bool:
    low = _low(text)
    if not low.strip():
        return False
    # Requests for another colour, cheaper/bigger options, or recalling an
    # earlier product are NOT preference-memory questions.
    if (
        _is_colour_change(low)
        or _has_any(low, REJECTION_WORDS)
        or _has_any(low, LARGER_WORDS)
        or _has_any(low, RECALL_WORDS)
    ):
        return False
    field = memory_field(text)
    cue = bool(_MEMORY_CUE_RE.search(low))
    question = "?" in low or bool(_MEMORY_QUESTION_RE.search(low))
    possessive = bool(_MEMORY_POSSESSIVE_RE.search(low))
    if cue and (field != "all" or question):
        return True
    if field != "all" and question and possessive:
        return True
    if field != "all" and question and not re.search(r"\d", low):
        prefs = extract_preferences(context)
        if field in prefs and prefs[field] is not None:
            return True
    return False


def has_preference_signal(text: str) -> bool:
    """True when the utterance explicitly states a preference value."""
    return bool(
        parse_budget(text) is not None
        or parse_category(text)
        or parse_seating(text) is not None
        or parse_colours(text)
        or parse_styles(text)
        or parse_material(text)
    )


def has_search_signal(text: str) -> bool:
    """True when a preference update should trigger a catalogue search now."""
    low = _low(text)
    if has_preference_signal(text):
        # A bare budget update ("Budget 20000 kulla") is stored, not searched:
        # we still need to know what furniture / seating the customer wants.
        if parse_budget(text) is not None and not any(
            (
                parse_category(text),
                parse_seating(text) is not None,
                parse_colours(text),
                parse_styles(text),
                parse_material(text),
            )
        ):
            return False
        return True
    return any(w in low for w in ("search", "paakuren", "kaattu", "show me", "recommend", "suggest"))


_DOMAIN_SIGNAL_WORDS: frozenset[str] = frozenset({
    # furniture & categories (English + Tanglish)
    "furniture", "sofa", "sofas", "couch", "settee", "chair", "chairs", "recliner",
    "table", "dining", "desk", "bed", "cot", "wardrobe", "almirah", "cupboard",
    "bookshelf", "shelf", "rack", "mattress", "swing", "bench", "stool", "diwan",
    "tv", "unit", "stand", "loveseat", "coffee", "study", "dressing",
    # preferences & attributes
    "budget", "price", "cost", "rate", "rupee", "rupees", "rs", "inr", "kulla",
    "seat", "seater", "seats", "seating", "capacity", "size", "sizes", "dimension",
    "dimensions", "width", "length", "height", "space", "compact", "corner", "shape",
    "colour", "color", "colours", "colors", "material", "fabric", "leather", "leatherette",
    "velvet", "wood", "wooden", "teak", "sheesham", "oak", "walnut", "metal", "steel",
    "glass", "style", "design", "modern", "traditional", "classic", "royal", "luxury",
    "minimal", "minimalist", "cushion", "washable", "finish", "polish",
    # room & decor context (wall/tile/floor follow-ups!)
    "wall", "walls", "tile", "tiles", "floor", "flooring", "curtain", "curtains",
    "room", "hall", "living", "bedroom", "decor", "theme", "light", "dark", "shade",
    "paint", "rug", "carpet", "interior", "home", "house", "flat", "apartment", "family",
    # shopping actions & follow-ups
    "venum", "vendum", "thevai", "want", "need", "show", "suggest", "recommend",
    "search", "option", "options", "model", "models", "product", "products", "item",
    "stock", "available", "availability", "delivery", "deliver", "warranty", "discount",
    "offer", "order", "buy", "book", "cart", "checkout", "return", "replace", "compare",
    "comparison", "difference", "vs", "versus", "alternative", "alternatives", "vera",
    "veru", "other", "another", "different", "more", "extra", "innum", "bigger", "big",
    "large", "larger", "small", "smaller", "perusa", "periyadhu", "chinna", "cheap",
    "cheaper", "affordable", "costly", "expensive", "kammi", "kuraivu", "kuraiva",
    "jaasti", "jasthi", "munnadi", "earlier", "previous", "kaamicha", "kaattu",
    "kaattunga", "paakalam", "paakalama", "paakuren", "paakunga", "pidikala", "pudikala",
    "venam", "vendam", "vendaam", "suit", "irukka", "irukkaa", "kidaikkuma",
    "kidaikuma", "idhu", "indha", "idha", "adhu", "andha", "adha", "this", "that",
    "these", "those", "details", "detail", "specs", "pathi", "about", "confirm",
    # polite acknowledgements / short replies
    "hi", "hello", "hey", "vanakkam", "namaste", "thanks", "thank", "nandri", "ok",
    "okay", "seri", "sari", "yes", "no", "aama", "illa", "illai", "bye", "sure",
    "good", "nice", "super", "semma", "cool", "great", "fine", "please", "pls",
    "sorry", "help", "anbu",
})

_TAMIL_DOMAIN_WORDS: tuple[str, ...] = (
    "சோபா", "கட்டில்", "நாற்காலி", "மேசை", "பட்ஜெட்", "விலை", "நிறம்", "கலர்",
    "சீட்டர்", "மரம்", "துணி", "வேணும்", "வேண்டும்", "பண்ணுங்க", "இருக்கா",
    "காட்டுங்க", "வீடு", "சுவர்", "டைல்ஸ்", "ஆப்ஷன்", "மாடல்", "டிசைன்", "சைஸ்",
    "மாடர்ன்", "வண்ணம்",
)


def _has_domain_signal(text: str) -> bool:
    low = _low(text)
    if has_preference_signal(text):
        return True
    if any(w in text for w in _TAMIL_DOMAIN_WORDS):
        return True
    if _has_any(low, RECALL_WORDS) or _has_any(low, REJECTION_WORDS) or _has_any(low, LARGER_WORDS):
        return True
    if _has_any(low, COLOUR_CHANGE_WORDS) or _is_comparison(low) or _is_alternatives(text):
        return True
    tokens = re.findall(r"[a-z]+", low)
    if any(tok in _DOMAIN_SIGNAL_WORDS for tok in tokens):
        return True
    return False


def classify_intent(text: str, context: dict[str, Any] | None = None) -> str:
    """Classify one customer utterance into a routing intent."""
    raw = (text or "").strip()
    if is_unclear(raw):
        return INTENT_UNCLEAR
    low = raw.lower()

    if _ORDER_RE.search(low):
        return INTENT_ORDER_TRACKING
    if is_memory_recall(raw, context):
        return INTENT_MEMORY_RECALL
    if _is_product_detail(raw):
        return INTENT_PRODUCT_DETAIL
    if _is_alternatives(raw):
        return INTENT_ALTERNATIVES
    if _is_comparison(low):
        return INTENT_COMPARISON
    if _is_greeting(low):
        return INTENT_GREETING

    if _has_any(low, _DISCOVERY_CUES) and parse_category(raw):
        return INTENT_PRODUCT_DISCOVERY
    if has_preference_signal(raw):
        return INTENT_PREFERENCE_UPDATE
    if not _has_domain_signal(raw):
        return INTENT_OUT_OF_SCOPE
    return INTENT_PRODUCT_DISCOVERY


# ---------------------------------------------------------------------------
# Deterministic direct replies (memory / product detail / order tracking)
# ---------------------------------------------------------------------------

def _describe_pref(field: str, value: Any) -> str:
    if field == "budget":
        return f"budget {format_inr(value)} rupees"
    if field == "seating_capacity":
        return f"{value}-seater"
    if field == "colour":
        return f"{value} colour"
    if field == "style":
        return f"{value} style"
    if field == "material":
        return f"{value} material"
    return str(value)


def memory_recall_reply(context: dict[str, Any] | None, field: str = "all") -> tuple[str, bool]:
    """Answer "what did I say?" from stored preferences -- never from retrieval."""
    prefs = extract_preferences(context)
    field = field if field in prefs else "all"

    if field == "budget":
        if prefs["budget"] is not None:
            return f"Neenga {format_inr(prefs['budget'])} rupees budget sonneenga sir!", False
        return "Neenga innum budget sollala sir. Budget evlo varum nu sollunga?", True

    if field == "seating_capacity":
        if prefs["seating_capacity"] is not None:
            return f"Neenga {prefs['seating_capacity']}-seater venum nu sonneenga sir!", False
        return "Neenga innum seating capacity sollala sir. 2-seater venuma, 3-seater venuma?", True

    if field == "category":
        if prefs["category"] is not None:
            return f"Neenga {prefs['category']} venum nu sonneenga sir!", False
        return "Neenga innum enna furniture venum nu sollala sir. Sofa, bed, illa dining table?", True

    if field == "colour":
        if prefs["colour"] is not None:
            return f"Neenga {prefs['colour']} colour venum nu sonneenga sir!", False
        return "Neenga innum colour preference sollala sir. Enna colour venum?", True

    if field == "material":
        if prefs["material"] is not None:
            return f"Neenga {prefs['material']} material venum nu sonneenga sir!", False
        return "Neenga innum material preference sollala sir. Enna material venum?", True

    if field == "style":
        if prefs["style"] is not None:
            return f"Neenga {prefs['style']} style venum nu sonneenga sir!", False
        return "Neenga innum style preference sollala sir. Enna style venum?", True

    # "all": summarise whatever was actually provided.
    order = ("category", "budget", "seating_capacity", "colour", "material", "style")
    bits = [_describe_pref(f, prefs[f]) for f in order if prefs.get(f) is not None]
    if bits:
        return "Neenga " + ", ".join(bits) + " sonneenga sir!", False
    return "Neenga innum preferences edhuvum sollala sir. Enna furniture venum nu sollunga?", True


def product_detail_reply(
    context: dict[str, Any] | None,
    products: list[Any] | None,
    text: str = "",
) -> tuple[str, bool]:
    """Answer a product-detail question from the current product, never invented."""
    ctx = flatten_context(context)
    clean = [p for p in (products or []) if isinstance(p, dict)]
    cur = _current_product_from_context(ctx, clean)
    if cur is None and clean:
        cur = {str(k).strip().lower(): v for k, v in clean[0].items()}
    if cur is None:
        return "Edhu product pathi sollunga sir? Product peru illa model sollunga?", True

    name = _product_name(cur) or "product"
    price = _product_price(cur)
    colour = _product_colour(cur)
    material = str(cur.get("material") or cur.get("fabric") or "").strip()
    seats = _product_seating(cur)
    dims = str(cur.get("dimensions") or cur.get("dimension") or cur.get("size") or "").strip()
    low = _low(text)

    asks_seating = bool(re.search(r"\b(seat|seater|seating|capacity)\b", low))
    asks_material = bool(re.search(r"\b(material|fabric|upholstery|leather|velvet)\b", low))
    asks_colour = bool(re.search(r"\b(colou?r)\b", low))
    asks_dims = bool(re.search(r"\b(dimensions?|size|measurements?|width|length|height)\b", low))
    asks_price = bool(re.search(r"\b(price|cost|rate|evlo|how\s+much|mr[pf]?)\b", low))

    if asks_seating:
        if seats is not None:
            return f"Indha {name} {seats}-seater sir!", False
        return f"Indha {name} seating capacity details enkitta ippo illa sir.", False
    if asks_material:
        if material:
            return f"Indha {name} material {material} sir!", False
        return f"Indha {name} material details enkitta ippo illa sir.", False
    if asks_colour:
        if colour:
            return f"Indha {name} {colour} colour-la irukku sir!", False
        return f"Indha {name} colour details enkitta ippo illa sir.", False
    if asks_dims:
        if dims:
            return f"Indha {name} dimensions {dims} sir!", False
        return f"Indha {name} dimensions enkitta ippo illa sir.", False
    if asks_price:
        if price is not None:
            return f"Indha {name} price {format_inr(price)} rupees sir!", False
        return f"Indha {name} price details enkitta ippo illa sir. Vera details venuma?", True

    bits: list[str] = []
    if price is not None:
        bits.append(f"price {format_inr(price)} rupees")
    if colour:
        bits.append(f"{colour} colour")
    if material:
        bits.append(material)
    if seats is not None:
        bits.append(f"{seats}-seater")
    if dims:
        bits.append(dims)
    if bits:
        return f"Indha {name} - " + ", ".join(bits) + " sir!", False
    return f"Indha {name} details enkitta ippo illa sir. Vera product paakalama?", True


def order_tracking_reply() -> tuple[str, bool]:
    """Honest order-tracking reply: no order backend exists in this demo."""
    return (
        "Sorry sir, order tracking details enkitta ippo illa. "
        "Order id illa registered mobile number sollunga, naan check panna help pannuren?",
        True,
    )


def out_of_scope_reply(context: dict[str, Any] | None = None) -> tuple[str, bool]:
    """Polite, mature redirect for off-topic / non-furniture questions."""
    prefs = extract_preferences(context)
    category = prefs.get("category")
    if category:
        return (
            "Haha, enakku furniture shopping pathi dhaan nalla theriyum sir! "
            f"Ippo unga {category} selection-ku continue pannalama?",
            True,
        )
    return (
        "Haha, enakku furniture shopping pathi dhaan nalla theriyum sir! "
        "Unga home-kku enna furniture venum — sofa, bed, illa dining table?",
        True,
    )


__all__ = [
    "DIRECT_INTENTS",
    "INTENT_ALTERNATIVES",
    "INTENT_COMPARISON",
    "INTENT_GREETING",
    "INTENT_MEMORY_RECALL",
    "INTENT_ORDER_TRACKING",
    "INTENT_OUT_OF_SCOPE",
    "INTENT_PREFERENCE_UPDATE",
    "INTENT_PRODUCT_DETAIL",
    "INTENT_PRODUCT_DISCOVERY",
    "INTENT_UNCLEAR",
    "classify_intent",
    "has_preference_signal",
    "has_search_signal",
    "is_memory_recall",
    "memory_field",
    "memory_recall_reply",
    "order_tracking_reply",
    "out_of_scope_reply",
    "product_detail_reply",
]

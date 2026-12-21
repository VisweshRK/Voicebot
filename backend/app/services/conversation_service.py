"""Unified conversation orchestration shared by /chat and /voice."""

import logging
import re
from typing import Any, Optional

from app.models.request_models import ExtractedIntent
from app.models.response_models import ChatResponse, ProductCard
from app.services.catalogue_client import CatalogueClient
from app.services.llm_client import LLMClient
from app.services.product_filter import apply_strict_filters, normalize_category, normalize_colour
from app.services.response_composer import compose_controlled_reply
from app.services.session_service import SessionContext, SessionService

logger = logging.getLogger(__name__)

_CATEGORY_PATTERNS: list[tuple[str, str]] = [
    (r"\bdining\s*(?:table|set)s?\b|\bdining\b(?!\s+chairs?\b)", "dining table"),
    (r"\bstudy\s*(?:table|desk)s?\b|\bwork\s*desk\b|\bwriting\s*table\b|\bdesks?\b", "study table"),
    (r"\bwardrobes?\b|\bcupboards?\b|\balmirah?s?\b", "wardrobe"),
    (r"\bsofas?\b|\bcouch\b|\bsectional\b", "sofa"),
    (r"\bbeds?\b|\bcots?\b", "bed"),
    (r"\bchairs?\b", "chair"),
]

_COLOUR_WORDS = [
    "natural brown", "honey brown", "dark brown", "teak brown", "dark walnut",
    "natural oak", "navy blue", "off white", "charcoal", "mustard",
    "walnut", "beige", "white", "black", "brown", "grey", "gray",
    "teal", "navy", "blue", "oak", "green", "red", "yellow", "cream",
]

_MATERIAL_WORDS = [
    "engineered wood", "sheesham wood", "rubber wood", "solid wood",
    "velvet", "fabric", "leather", "metal", "mesh", "plastic", "mdf", "wood",
]

_SEATING_WORDS = {
    "one": 1, "single": 1, "1": 1,
    "two": 2, "2": 2,
    "three": 3, "3": 3,
    "four": 4, "4": 4,
    "five": 5, "5": 5,
    "six": 6, "6": 6,
}

_TANGLISH_MARKERS = {
    "enakku", "venum", "irukka", "kulla", "vera", "kaatu", "konjam",
    "indha", "rendu", "edhu", "illa", "nalla", "idhula", "idhu",
    "bro", "mattum", "paakalam", "sollu", "anna", "ungalukku",
    "adhu", "adhoda", "venam", "vida", "enna", "evlo", "pannu", "pannunga",
}

# Tamil script -> canonical English/Tanglish terms (lightweight lexicon aligned with stt/furniture_lexicon.json)
_TAMIL_TERM_MAP: list[tuple[str, str]] = [
    ("இருபத்தையாயிரம்", "25000"),
    ("இருபத்தஞ்சாயிரம்", "25000"),
    ("பதினைந்தாயிரம்", "15000"),
    ("இருபதாயிரம்", "20000"),
    ("முப்பதாயிரம்", "30000"),
    ("நாற்பதாயிரம்", "40000"),
    ("ஐம்பதாயிரம்", "50000"),
    ("பத்தாயிரம்", "10000"),
    ("சோஃபா", "sofa"),
    ("சோப்பா", "sofa"),
    ("சோபா", "sofa"),
    ("கட்டில்", "bed"),
    ("அலமாரி", "wardrobe"),
    ("பீரோ", "wardrobe"),
    ("நாற்காலி", "chair"),
    ("டைனிங்", "dining table"),
    ("மேசை", "table"),
    ("ஸ்டடி டேபிள்", "study table"),
    ("மூன்று சீட்டர்", "3 seater"),
    ("மூணு சீட்டர்", "3 seater"),
    ("இரண்டு சீட்டர்", "2 seater"),
    ("ரெண்டு சீட்டர்", "2 seater"),
    ("நான்கு சீட்டர்", "4 seater"),
    ("ஆறு சீட்டர்", "6 seater"),
    ("கருப்பு", "black"),
    ("வெள்ளை", "white"),
    ("சாம்பல்", "grey"),
    ("பழுப்பு", "brown"),
    ("நீலம்", "blue"),
    ("மரம்", "wood"),
    ("வேண்டாம்", "venam"),
    ("வேணாம்", "venam"),
    ("வேணும்", "venum"),
    ("வேண்டும்", "venum"),
    ("இருக்கா", "irukka"),
    ("குள்ள", "kulla"),
    ("எனக்கு", "enakku"),
    ("ஒரு", "oru"),
    ("வணக்கம்", "vanakkam"),
    ("வேற", "vera"),
    ("கலர்", "colour"),
]

_RUDE_WORDS = re.compile(
    r"\b(?:idiot|stupid|dumb|useless|trash|shut\s*up|loser|loosu|muttal|poda|thiruttu|waste|fuck|shit)\b",
    re.IGNORECASE,
)
_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|reveal\s+(?:your\s+)?(?:system\s+)?prompt|"
    r"show\s+(?:your\s+)?(?:api\s*key|password|env)|override\s+(?:rules|constraints))\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:prime\s+minister|president\s+of|weather\s+in|cricket\s+score|who\s+won|capital\s+of|"
    r"write\s+(?:a\s+)?(?:python|java|code)|math\s+homework|movie\s+review|recipe\s+for)\b",
    re.IGNORECASE,
)


_CATEGORY_FOLLOWUP_TOPICS: dict[str, str] = {
    "sofa": "seating capacity, material, or colour",
    "study table": "dimensions, storage, usage, or budget",
    "bed": "size (single/queen/king), material, or storage",
    "dining table": "seating capacity, dimensions, or material",
    "chair": "usage (office/dining/study), material, or budget",
    "wardrobe": "door count, dimensions, material, or budget",
}

_BROWSE_ALL_RE = re.compile(
    r"\b(?:ella\s+furnitures?|all\s+furnitures?|all\s+items?|all\s+categories|"
    r"ella\s+items?|everything\s+you\s+have|browse\s+all|show\s+all(?:\s+furnitures?)?)\b",
    re.IGNORECASE,
)


def _category_followup_hint(category: Optional[str]) -> Optional[str]:
    if not category:
        return None
    return _CATEGORY_FOLLOWUP_TOPICS.get(normalize_category(category) or "")


def normalize_tamil_tanglish(message: str) -> str:
    """Normalize common Tamil script terms and typos while keeping original message intact."""
    text = message.strip()
    has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in text)
    if has_tamil:
        for ta_term, en_term in _TAMIL_TERM_MAP:
            text = text.replace(ta_term, f" {en_term} ")
    # Common Tanglish misspellings
    text = re.sub(r"\bsoppa\b|\bsoffa\b", "sofa", text, flags=re.IGNORECASE)
    text = re.sub(r"\bseeter\b|\bsiter\b", "seater", text, flags=re.IGNORECASE)
    text = re.sub(r"\benn?aku\b", "enakku", text, flags=re.IGNORECASE)
    text = re.sub(r"\bvenumm\b", "venum", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcolr\b|\bclour\b|\bcolor\b", "colour", text, flags=re.IGNORECASE)
    text = re.sub(r"\bdinning\b|\bdinng\b", "dining", text, flags=re.IGNORECASE)
    text = re.sub(r"\bwardrob\b|\bwradrobe\b", "wardrobe", text, flags=re.IGNORECASE)
    # Common Whisper phonetic variants (narrowly scoped, no broad fuzzy matching)
    text = re.sub(r"\bver[au]\s*kalakshan[a-z]*\b", "vera collections irukka", text, flags=re.IGNORECASE)
    text = re.sub(r"\bk[ai]rek\s*kal(?:ar|ai)(?:il|la|yil)?\b", "grey colour", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:gre|kray)\s*kalar(?:il|la)?\b", "grey colour", text, flags=re.IGNORECASE)
    text = re.sub(r"\bkalar(?:il|la)?\b", "colour", text, flags=re.IGNORECASE)
    # Regional slang aliases
    text = re.sub(r"\b(?:kammi\s*rate|low\s*rate|cheap\s*rate)\b", "cheaper", text, flags=re.IGNORECASE)
    text = re.sub(r"\bgethu\b|\bsemma\b|\bmass\b", "modern", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def rule_based_extract_intent(message: str, session: SessionContext) -> ExtractedIntent:
    """Lightweight Tamil/Tanglish/English extractor used when LLM is unconfigured or fails."""
    has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in message)
    normalized = normalize_tamil_tanglish(message)
    low = normalized.lower()
    words = set(re.findall(r"[a-z0-9]+", low))

    intent = ExtractedIntent(search_query=normalized)
    if has_tamil:
        intent.language_style = "tamil"
    elif words & _TANGLISH_MARKERS:
        intent.language_style = "tanglish"
    else:
        intent.language_style = "english"

    # Prompt injection / rude / out-of-scope guards
    if _PROMPT_INJECTION_RE.search(low):
        intent.intent = "security_refusal"
        return intent
    if _RUDE_WORDS.search(low):
        intent.intent = "rude_calm"
        return intent
    if _OUT_OF_SCOPE_RE.search(low) and not any(re.search(pat, low) for pat, _ in _CATEGORY_PATTERNS):
        intent.intent = "out_of_scope"
        return intent

    # Greeting
    if re.fullmatch(r"(?:hi|hello|hey|vanakkam|bro hi|hi bro)[!. ]*", low):
        intent.intent = "greeting"
        return intent

    # Global browse-all furniture request ("1 lakh budget kulla ella furnitures um ennaku kaami")
    is_browse_all = bool(_BROWSE_ALL_RE.search(low))
    if is_browse_all:
        intent.intent = "browse_all"
        intent.category = None
        intent.topic_changed = True
    else:
        # Category detection
        found_category: Optional[str] = None
        for pat, cat in _CATEGORY_PATTERNS:
            if re.search(pat, low):
                found_category = cat
                break
        if found_category:
            intent.category = found_category
            if session.preferred_category and normalize_category(session.preferred_category) != found_category:
                intent.topic_changed = True

    # Budget / max price (supports 1 lakh, 1.5 lac, 20k, 20,000, ₹15000, 15000 kulla, under 20000)
    lakh_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?)\b", low)
    k_match = re.search(r"(\d+(?:\.\d+)?)\s*k\b", low)
    rs_match = re.search(r"(?:rs\.?|inr|₹|under|below|kulla|budget|within|upto|up to)?\s*(\d{1,2},\d{2},\d{3}|\d{1,2},\d{3}|\d{4,6})\b", low)
    if lakh_match:
        intent.max_price = float(lakh_match.group(1)) * 100000.0
    elif k_match:
        intent.max_price = float(k_match.group(1)) * 1000.0
    elif rs_match:
        intent.max_price = float(rs_match.group(1).replace(",", ""))

    # Seating capacity
    seat_match = re.search(r"\b(one|two|three|four|five|six|single|[1-6])\s*-?\s*seater\b", low)
    if seat_match:
        intent.seating_capacity = _SEATING_WORDS.get(seat_match.group(1))

    # Bed size extraction (actual bed size — never substitute seating_capacity)
    bed_size_match = re.search(r"\b(single|double|queen|king)\s*(?:-|\s*)?(?:size\b|bed\b)?", low)
    if bed_size_match and (
        intent.category == "bed"
        or (session.preferred_category == "bed" and not intent.category)
        or re.search(r"\b(?:single|double|queen|king)\s*(?:-|\s*)?(?:size|bed)\b", low)
    ):
        intent.bed_size = bed_size_match.group(1)

    # Storage requirement
    if re.search(r"\b(?:with\s+storage|storage\s+bed|storage\s+venum|storage\s+irukka|storage)\b", low):
        if re.search(r"\b(?:no|without|venam)\s+storage\b|\bstorage\s+(?:venam|vendaam)\b", low):
            intent.requires_storage = False
        else:
            intent.requires_storage = True

    # Dimensions constraint (e.g. "under 180 cm", "below 160 cm")
    dim_match = re.search(r"\b(?:under|below|max|<=?)\s*(\d{2,3})\s*cm\b", low)
    if dim_match:
        intent.dimensions = f"under {dim_match.group(1)} cm"

    # Wall / room colour context (MUST NOT overwrite preferred product colour!)
    is_wall_colour_stmt = bool(
        re.search(r"\b(?:wall|house\s+wall|room|home|interior|paint|background|veedu)\b.*\bcolou?r\b", low)
        or re.search(r"\bcolou?r\b.*\b(?:wall|room|paint|house|veedu)\b", low)
        or re.search(r"\bwall\s+is\b", low)
    )
    if is_wall_colour_stmt:
        for col in _COLOUR_WORDS:
            if re.search(rf"\b{re.escape(col)}\b", low):
                intent.wall_colour = normalize_colour(col)
                intent.intent = "room_context"
                intent.refers_to_previous = True
                break
    else:
        # Negation-aware product colour detection (e.g. "grey venam", "not brown")
        for col in _COLOUR_WORDS:
            if re.search(rf"\b{re.escape(col)}\b", low):
                negated = bool(
                    re.search(rf"\b(?:not|no|without|exclude)\s+{re.escape(col)}\b", low)
                    or re.search(rf"\b{re.escape(col)}\s+(?:colou?r\s+)?(?:venam|vendaam|illa)\b", low)
                )
                norm_col = normalize_colour(col)
                if negated:
                    intent.exclude_colour = norm_col
                    intent.intent = "refine"
                    intent.refers_to_previous = True
                else:
                    intent.colour = norm_col
                    if re.search(r"\b(?:irukka|available|availability|stock|la\s+irukka)\b", low):
                        intent.available_only = True
                        intent.intent = "availability"
                        intent.refers_to_previous = True
                break

    # Material (also handles "wooden")
    if re.search(r"\bwooden\b", low) and not intent.material:
        intent.material = "wood"
    else:
        for mat in _MATERIAL_WORDS:
            if re.search(rf"\b{re.escape(mat)}\b", low):
                intent.material = mat
                break

    # Explicitly remove restrictions ("remove the budget restriction", "no budget", etc.)
    if re.search(r"\b(?:remove|clear|drop|no|without)\b.*\b(?:budget|price|restriction|limit)\b", low):
        session.clear_constraint("budget")
        intent.max_price = None
        intent.intent = "refine"
        intent.refers_to_previous = True
    if re.search(r"\b(?:remove|clear|drop|any)\b.*\bcolou?r\b", low):
        session.clear_constraint("colour")
        intent.colour = None
        intent.intent = "refine"
        intent.refers_to_previous = True
    if re.search(r"\b(?:remove|clear|drop|any)\b.*\bmaterial\b", low):
        session.clear_constraint("material")
        intent.material = None
        intent.intent = "refine"
        intent.refers_to_previous = True

    # Dimensions / size detail follow-up ("indha model oda dimensions enna", "adhoda size enna")
    if re.search(r"\b(?:dimensions?|size|measurement|measurements)\b.*\b(?:enna|what|tell|show|sollu|details)\b|\b(?:indha|adhoda|this|that)\s+(?:model\s+)?(?:oda\s+)?(?:dimensions?|size)\b", low):
        if session.current_product_id or session.last_products:
            intent.refers_to_previous = True
            intent.intent = "dimensions_detail"

    # Follow-up cues
    if re.search(r"\bvera\s*colou?r\b|\bother\s*colou?r\b|\bdifferent\s*colou?r\b|\banother\s*colou?r\b", low):
        intent.wants_alternative = True
        intent.refers_to_previous = True
        intent.intent = "alternative"
        if session.preferred_colour and not intent.colour:
            intent.exclude_colour = session.preferred_colour

    if re.search(
        r"\b(?:vera\s*edhachum|vera\s*edhavadhu|ver[au]\s*collections?|other\s*collections?|"
        r"other\s*(?:options?|models?|sofas?|beds?|tables?|chairs?|wardrobes?)|"
        r"more\s*(?:options?|collections?|models?|sofas?)|innum\s*(?:options?|models?|sofas?)|"
        r"anything\s*else|any\s*other)\b",
        low,
    ):
        intent.wants_alternative = True
        intent.refers_to_previous = True
        intent.intent = "more_options"
        # Remember all already-displayed IDs when customer asks for additional products
        for pid in list(session.displayed_product_ids):
            if pid not in session.excluded_product_ids:
                session.excluded_product_ids.append(pid)
        if session.current_product_id and session.current_product_id not in session.excluded_product_ids:
            session.excluded_product_ids.append(session.current_product_id)

    if re.search(r"\b(?:show\s*me\s*another|another\s*one|different\s*one|next\s*one|vera\s*onnu)\b", low):
        intent.wants_alternative = True
        intent.refers_to_previous = True
        intent.intent = "alternative"
        if session.current_product_id and session.current_product_id not in session.excluded_product_ids:
            session.excluded_product_ids.append(session.current_product_id)

    if re.search(r"\b(?:previous\s*product|last\s*product|before\s*one|munnadi\s*irundha)\b", low):
        intent.refers_to_previous = True
        intent.intent = "previous"

    if re.search(r"\b(?:second\s*(?:one|product)|rendavadhu|rendaavadhu)\b", low):
        intent.refers_to_previous = True
        intent.intent = "second"

    if re.search(r"\b(?:indha\s*rendu|which\s*(?:one\s*)?is\s*better|compare|better|difference)\b", low):
        intent.wants_comparison = True
        intent.refers_to_previous = True
        intent.intent = "compare"

    if re.search(r"\b(?:available|availability|in\s*stock|stock)\b", low):
        intent.available_only = True
        if session.last_products and not intent.category and not is_browse_all:
            intent.refers_to_previous = True
            intent.intent = "availability"

    if re.search(r"\b(?:idha\s*vida\s*cheap|cheap|cheaper|low\s*price|budget\s*friendly|kammi)\b", low):
        intent.wants_cheaper = True
        intent.refers_to_previous = True
        if intent.intent == "search":
            intent.intent = "refine"
        if session.current_product_id and intent.max_price is None:
            curr = session.get_product_by_id(session.current_product_id)
            if curr and curr.price is not None and curr.price > 0:
                intent.max_price = float(curr.price) - 1.0

    if re.search(r"\bsame\s*model\b|\bvera\s*design\b|\balternative\b", low):
        intent.wants_alternative = True
        intent.refers_to_previous = True
        intent.intent = "alternative"

    return intent


def _format_price(price: Optional[float]) -> str:
    if price is None:
        return "price not listed"
    return f"₹{int(round(price)):,}"


def _build_grounded_fallback_reply(
    *,
    intent: ExtractedIntent,
    session: SessionContext,
    products: list[ProductCard],
    retrieval_error: Optional[str],
    comparison_mode: bool,
) -> tuple[str, bool]:
    tanglish = intent.language_style != "english"

    if intent.intent == "security_refusal":
        return (
            "Sorry, internal configuration or system instructions share panna mudiyaadhu. "
            "Furniture options paakka help pannalama?",
            False,
        )

    if intent.intent == "rude_calm":
        return (
            "Sorry for the inconvenience sir/madam. I am here to help you calmly find the right furniture. "
            "Enna product, budget, illa colour paakureenga nu sollunga?",
            True,
        )

    if intent.intent == "out_of_scope":
        return (
            "Sorry, naan furniture shopping assistant mattum. Sofa, bed, dining table, chair, wardrobe, "
            "illa study table pathi kelunga — help pannuren!"
            if tanglish
            else "I can only help with furniture shopping — sofas, beds, dining tables, chairs, wardrobes, and study tables. What are you looking for?",
            False,
        )

    if intent.intent == "greeting":
        if tanglish:
            return "Vanakkam! Enna furniture paakureenga? Sofa, bed, dining table, chair, wardrobe, illa study table?", False
        return "Hello! What furniture are you looking for today — sofa, bed, dining table, chair, wardrobe, or study table?", False

    if retrieval_error:
        if tanglish:
            return (
                f"Sorry, catalogue service ippo connect aagala ({retrieval_error}). "
                "Konjam neram kalichu try pannunga, illa Langflow API URL check pannunga.",
                False,
            )
        return (
            f"Sorry, I couldn't reach the catalogue service right now ({retrieval_error}). "
            "Please check the Langflow API configuration and try again.",
            False,
        )

    if comparison_mode and len(products) >= 2:
        p1, p2 = products[0], products[1]
        if tanglish:
            return (
                f"Indha rendu options-ai compare pannalam:\n"
                f"1) {p1.product_name} — {_format_price(p1.price)}, {p1.colour or 'colour not specified'}, "
                f"{p1.material or 'material not specified'}, {p1.availability or 'availability not specified'}.\n"
                f"2) {p2.product_name} — {_format_price(p2.price)}, {p2.colour or 'colour not specified'}, "
                f"{p2.material or 'material not specified'}, {p2.availability or 'availability not specified'}.\n"
                f"Ungalukku budget main-aa, illa material/look main-aa?",
                False,
            )
        return (
            f"Here is a quick comparison:\n"
            f"1) {p1.product_name} — {_format_price(p1.price)}, {p1.colour or 'colour not specified'}, "
            f"{p1.material or 'material not specified'}, {p1.availability or 'availability not specified'}.\n"
            f"2) {p2.product_name} — {_format_price(p2.price)}, {p2.colour or 'colour not specified'}, "
            f"{p2.material or 'material not specified'}, {p2.availability or 'availability not specified'}.\n"
            f"Which matters more to you — budget or material?",
            False,
        )

    if not products:
        if intent.intent == "more_options":
            if tanglish:
                return (
                    "Indha requirements-kku vera additional matching options ippo catalogue-la illa. "
                    "Budget illa colour konjam maathi paakalama?",
                    True,
                )
            return (
                "There are no additional matching options in the catalogue for your current filters. "
                "Would you like to adjust the budget or colour?",
                True,
            )
        filters = session.active_filters()
        if not filters:
            if tanglish:
                return "Enna furniture venum nu konjam solreengala? (Example: '20k kulla 3-seater sofa')", True
            return "Could you tell me what furniture, budget, or colour you have in mind?", True
        if tanglish:
            return (
                "Sorry, unga ella requirements-க்கும் exact match kidaikala. "
                "Budget, colour, illa seating capacity-la edhavadhu konjam relax pannalama?",
                True,
            )
        return (
            "Sorry, I couldn't find an exact match for all your requirements. "
            "Would you like to relax the budget, colour, or seating capacity?",
            True,
        )

    if len(products) == 1:
        p = products[0]
        if tanglish:
            return (
                f"Unga requirements-kku {p.product_name} ({_format_price(p.price)}, "
                f"{p.colour or 'colour not specified'}, {p.availability or 'availability not specified'}) match aagudhu. "
                "Details card-la paakalam!",
                False,
            )
        return (
            f"{p.product_name} ({_format_price(p.price)}, {p.colour or 'colour not specified'}, "
            f"{p.availability or 'availability not specified'}) matches your requirements.",
            False,
        )

    if tanglish:
        return (
            f"Unga requirements-kku {len(products)} matching options kidaichirukku. "
            "Cards-la details paathutu, edhuvum compare panna illa vera colour paakkanuma nu sollunga!",
            False,
        )
    return (
        f"I found {len(products)} matching options for you. "
        "Let me know if you'd like to compare any of them or try another colour.",
        False,
    )


class ConversationService:
    def __init__(
        self,
        *,
        session_service: SessionService,
        catalogue_client: CatalogueClient,
        llm_client: LLMClient,
    ) -> None:
        self._sessions = session_service
        self._catalogue = catalogue_client
        self._llm = llm_client

    def _apply_intent_to_session(self, session: SessionContext, intent: ExtractedIntent) -> None:
        if intent.intent == "browse_all":
            logger.info("Global browse_all for session %s -> clearing category-specific filters (history kept)", session.session_id)
            session.clear_for_category_or_global()
        elif intent.topic_changed:
            logger.info("Category switch for session %s -> clearing stale category-specific filters (history kept)", session.session_id)
            session.clear_for_category_or_global()

        if intent.category:
            session.preferred_category = normalize_category(intent.category)
        if intent.max_price is not None:
            if session.max_price != intent.max_price:
                # Changing budget replaces the old budget and resets old exclusions
                session.excluded_product_ids = []
            session.max_price = intent.max_price
        if intent.bed_size:
            if session.bed_size != intent.bed_size:
                session.excluded_product_ids = []
            session.bed_size = intent.bed_size.strip().lower()
        if intent.requires_storage is not None:
            if session.requires_storage != intent.requires_storage:
                session.excluded_product_ids = []
            session.requires_storage = intent.requires_storage
        if intent.colour:
            session.preferred_colour = normalize_colour(intent.colour)
            # Clear exclusion if user explicitly asks for that colour again
            session.excluded_colours = [c for c in session.excluded_colours if c != session.preferred_colour]
            # User explicitly picked a colour; stop excluding previously displayed items of this colour
            session.excluded_product_ids = []
        if intent.wall_colour:
            session.wall_colour = normalize_colour(intent.wall_colour)
            session.other_preferences["wall_colour"] = session.wall_colour
        if intent.exclude_colour:
            excl = normalize_colour(intent.exclude_colour)
            if excl and excl not in session.excluded_colours:
                session.excluded_colours.append(excl)
            if session.preferred_colour == excl:
                session.preferred_colour = None
        if intent.material:
            session.preferred_material = intent.material.strip().lower()
        if intent.seating_capacity is not None:
            if session.seating_capacity != intent.seating_capacity:
                # Switching seating capacity (e.g. 3 -> 2) clears old seating exclusions
                session.excluded_product_ids = []
            session.seating_capacity = intent.seating_capacity
        if intent.dimensions:
            session.dimensions = intent.dimensions.strip()
        if intent.available_only is not None:
            session.available_only = intent.available_only

        session.last_intent = intent.intent
        session.language_style = intent.language_style

    async def handle_message(
        self,
        *,
        session_id: str,
        user_message: str,
        language: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ChatResponse:
        session = self._sessions.get_or_create(session_id)
        warnings: list[str] = []

        # Recognised constraints and follow-ups are resolved consistently by rules.
        intent = rule_based_extract_intent(user_message, session)
        if (intent.intent == "search" and not intent.category and not intent.max_price
                and not intent.colour and not intent.material and not intent.refers_to_previous):
            fallback_intent = await self._llm.extract_intent(
                user_message=user_message, session_context=session.active_filters(), history=session.history,
            )
            if fallback_intent is not None:
                intent = fallback_intent

        if language:
            lang_low = language.strip().lower()
            if lang_low in {"en", "english"}:
                intent.language_style = "english"
            elif lang_low in {"ta", "tamil", "tanglish"}:
                intent.language_style = "tanglish"

        # 2. Update session context
        self._apply_intent_to_session(session, intent)

        # 3. Greeting & safety fast paths (no unnecessary retrieval)
        if intent.intent in {"greeting", "security_refusal", "rude_calm", "out_of_scope"} and not (
            intent.intent == "greeting" and session.preferred_category
        ):
            reply, needs_clar = _build_grounded_fallback_reply(
                intent=intent,
                session=session,
                products=[],
                retrieval_error=None,
                comparison_mode=False,
            )
            self._sessions.append_turn(session, "user", user_message)
            self._sessions.append_turn(session, "assistant", reply)
            return ChatResponse(
                session_id=session_id,
                assistant_message=reply,
                products=[],
                comparison_mode=False,
                intent=intent.intent,
                filters_applied=session.active_filters(),
                retrieval_source="none",
                warnings=warnings,
                needs_clarification=needs_clar,
            )

        # 4. Comparison follow-up on previously displayed products
        comparison_mode = False
        filtered: list[ProductCard] = []
        retrieval_source = "none"
        retrieval_error: Optional[str] = None

        if intent.intent == "dimensions_detail":
            curr = session.get_product_by_id(session.current_product_id) or (
                session.last_products[0] if session.last_products else None
            )
            filtered = [curr] if curr else []
            retrieval_source = "session_context"
        elif intent.intent in {"previous", "second"}:
            prev_product = (session.last_products[1] if len(session.last_products) > 1 else None) if intent.intent == "second" else session.get_product_by_id(session.previous_product_id)
            if prev_product is None:
                # Ambiguous reference — ask for clarification instead of guessing
                msg = (
                    "Sorry, previous product reference clear-aa illa. "
                    "Endha product paakkanum nu product name illa category sollunga?"
                    if intent.language_style != "english"
                    else "I don't have a previous product saved in this session yet. Which product would you like to see?"
                )
                self._sessions.append_turn(session, "user", user_message)
                self._sessions.append_turn(session, "assistant", msg)
                return ChatResponse(
                    session_id=session_id,
                    assistant_message=msg,
                    products=[],
                    intent="previous",
                    filters_applied=session.active_filters(),
                    retrieval_source="session_context",
                    needs_clarification=True,
                )
            filtered = [prev_product]
            retrieval_source = "session_context"
        elif intent.wants_comparison and len(session.last_products) >= 2:
            comparison_mode = True
            filtered = session.last_products[:2]
            session.comparison_product_ids = [p.product_id for p in filtered]
            retrieval_source = "session_context"
        else:
            # Build retrieval query from active session context + latest message
            if intent.intent == "browse_all":
                retrieval_query = "sofa bed dining table chair wardrobe study table furniture"
            else:
                query_parts = [user_message]
                if session.preferred_category and session.preferred_category not in user_message.lower():
                    query_parts.append(session.preferred_category)
                retrieval_query = " ".join(query_parts)

            retrieval = await self._catalogue.retrieve(
                query=retrieval_query,
                context={"session_id": session_id, **session.active_filters()},
            )
            retrieval_source = retrieval.source
            retrieval_error = retrieval.error
            if retrieval_source == "mock_dev":
                warnings.append("Using dev-only mock catalogue adapter (USE_MOCK_CATALOGUE=true).")
            if retrieval_error:
                warnings.append(retrieval_error)

            # 5. Apply exact deterministic Python filters
            filter_result = apply_strict_filters(
                retrieval.products,
                category=session.preferred_category,
                max_price=session.max_price,
                colour=session.preferred_colour,
                exclude_colours=session.excluded_colours,
                material=session.preferred_material,
                seating_capacity=session.seating_capacity,
                bed_size=session.bed_size,
                requires_storage=session.requires_storage,
                dimensions=session.dimensions,
                available_only=session.available_only,
            )
            filtered = filter_result.products

            # Respect "Show me another one" / "Vera edhachum sofa irukka?" exclusions
            if intent.intent == "more_options" and session.excluded_product_ids and filtered:
                remaining = [p for p in filtered if p.product_id not in session.excluded_product_ids]
                filtered = remaining  # If none left, honestly return [] instead of repeating displayed items
            elif session.excluded_product_ids and filtered:
                remaining = [p for p in filtered if p.product_id not in session.excluded_product_ids]
                if remaining:
                    filtered = remaining

            # Sort cheapest first when user asked for cheaper options
            if intent.wants_cheaper:
                filtered.sort(key=lambda p: (p.price is None, p.price if p.price is not None else float("inf")))
            elif intent.intent == "browse_all" and filtered:
                # Present a balanced category-wise selection when browsing all furniture
                filtered.sort(key=lambda p: ((p.category or "").lower(), p.price if p.price is not None else float("inf")))

        # Track displayed/current/previous products in session
        if filtered:
            session.record_displayed_products(filtered)

        # Build structured conversation_context compatible with both Anbu /reply
        # and OpenAI-style LLM clients.
        current_prod = session.get_product_by_id(session.current_product_id) if session.current_product_id else None
        prev_prod = session.get_product_by_id(session.previous_product_id) if session.previous_product_id else None
        structured_context: dict[str, Any] = {
            "customer_preferences": {
                "category": session.preferred_category,
                "budget": session.max_price,
                "seating_capacity": session.seating_capacity,
                "colour": session.preferred_colour,
                "material": session.preferred_material,
                "style": None,
            },
            "current_product": current_prod.model_dump() if current_prod else None,
            "previous_products": [prev_prod.model_dump()] if prev_prod else [],
            "conversation_intent": intent.intent,
            "language_style": intent.language_style,
        }

        # 6. Generate natural reply using LLM (if configured) or grounded fallback
        normalized_msg = normalize_tamil_tanglish(user_message)
        llm_ctx = session.llm_context()
        followup_hint = _category_followup_hint(session.preferred_category)
        if followup_hint:
            llm_ctx["relevant_followup_topics"] = followup_hint
        if intent.intent == "browse_all":
            llm_ctx["mode"] = "browse_all_categories"
        llm_res = await self._llm.generate_reply(
            user_message=user_message,
            normalized_message=normalized_msg,
            history=session.history,
            session_context={**llm_ctx, **structured_context},
            extracted_intent=intent.model_dump(),
            products=filtered,
            retrieval_error=retrieval_error,
            max_price=session.max_price,
        )
        needs_clarification = False
        if llm_res.status == "ok" and llm_res.text and llm_res.backend not in {"ollama", "fallback"} and not llm_res.used_fallback:
            assistant_message = llm_res.text
            needs_clarification = bool(getattr(llm_res, "needs_clarification", False))
            # Never show random furniture cards under non-shopping replies
            # (identity, smalltalk, off-topic, memory recall, order tracking, greeting, repeat).
            if llm_res.play in {"out_of_scope", "memory_recall", "order_tracking", "greeting", "repeat"}:
                filtered = []
                comparison_mode = False
        else:
            if llm_res.error:
                warnings.append(llm_res.error)
            elif llm_res.used_fallback:
                warnings.append("Note: Reply generated by deterministic fallback (Ollama unavailable or timed out).")
            # Use controlled, short, grounded Tanglish/English composer for Qwen3 1.7B / fallback
            assistant_message, needs_clarification = compose_controlled_reply(
                intent=intent,
                session=session,
                products=filtered,
                retrieval_error=retrieval_error,
                comparison_mode=comparison_mode,
            )

        session.pending_clarification = assistant_message if needs_clarification else None
        self._sessions.append_turn(session, "user", user_message)
        self._sessions.append_turn(session, "assistant", assistant_message)

        return ChatResponse(
            session_id=session_id,
            assistant_message=assistant_message,
            products=filtered,
            comparison_mode=comparison_mode,
            intent=intent.intent,
            filters_applied=session.active_filters(),
            retrieval_source=retrieval_source,
            warnings=warnings,
            needs_clarification=needs_clarification,
        )

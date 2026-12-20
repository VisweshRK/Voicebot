"""Post-generation grounding guard.

A 1.5B-1.7B model occasionally drifts: it invents a price, answers in plain
English, forgets the product name, recommends a costlier sofa as "cheaper",
or claims an item is available when nothing was retrieved.  This module
checks the generated ``assistant_text`` against the turn's :class:`Play` and
the supplied facts.  When a check fails, :class:`~llm_tts.llm.SalesLLM`
retries once with a corrective message and finally falls back to the
deterministic rule-based reply.

The guard is deliberately conservative: it only checks things that are
*always* wrong (invented 4+ digit numbers, missing required product,
missing refusal, English-only text, leaked prompt words, too long).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .context import flatten_context
from .fallback import (
    _clean_products,
    _current_product_from_context,
    _previous_products_from_context,
    _product_name,
    parse_budget,
)
from .formatting import format_inr
from .sales_play import CHEAP_WORDS, REFUSAL_WORDS, Play

_NUM_TOKEN_RE = re.compile(r"\d[\d,]*\d|\d")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_CHEAP_RE = re.compile(r"\b(?:cheap|cheaper|affordable|kammi|kuraivu|kuraiva|budget-friendly|budget friendly|low price|less price|kammiya|kammi-ah)\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEGATION_RE = re.compile(r"\b(?:illa|illai|illaye|illatha|not|no|none|edhuvum|edhum|onnum|venam|vendam|vendaam|never)\b")
_LEAK_RE = re.compile(
    r"(example\s+(?:sofa|bed|table|chair|recliner|wardrobe|dining)|retrieved products|sales note|"
    r"assistant_text|needs_clarification|json object|conversation context|```)",
    re.IGNORECASE,
)
# "illa" used as "or" in a follow-up question ("Illa paakalama?", "illa vera
# category la paakalama?") is NOT an honest statement of unavailability.
_OR_ILLA_RE = re.compile(
    r"\b(?:illa|illai|illaye|illana|illatti)\b(?=\s*,?\s*"
    r"(?:na\b|paakal|paakunga|paakuren|paakrom|paakala|vera\b|veru\b|edhavadhu|edhavathu|budget|category|different|other|another))"
)
# A greeting must offer help / ask what furniture the customer needs.  Generic
# words like "venuma" are not enough: the small model sometimes degenerates
# into nonsense ("Kudhu kudhu venuma?") that would otherwise pass.
_GREETING_OFFER_WORDS: tuple[str, ...] = (
    "sofa", "bed", "table", "chair", "recliner", "wardrobe", "furniture", "cot", "dining",
    "help", "vaanga", "vaanganum", "vaangi", "paakalama", "paakalaam", "paakala",
)


def _has_honest_refusal(low: str) -> bool:
    """True when a refusal word is used to state unavailability, not as 'or ...?'."""
    cleaned = _OR_ILLA_RE.sub(" ", low)
    return any(word in cleaned for word in REFUSAL_WORDS)

# Roman-script Tanglish function words. A real reply in Tanglish practically
# always contains at least one of them; a plain-English reply contains none.
_TANGLISH_MARKERS: frozenset[str] = frozenset({
    "iruku", "irukku", "irukkura", "irukura", "irukkum", "irukum", "irukka", "irukkaa", "irukkudhu",
    "irundha", "irundhu", "irunthu", "illa", "illai", "illaye", "illatha", "illama", "illana",
    "venum", "venuma", "vendum", "vendam", "venam", "vendaam", "vendum", "venumaa",
    "paakalam", "paakalama", "paakuren", "paakunga", "paakalaam", "kaatturen", "kaatren",
    "kaamikiren", "kaamikkiren", "kaamikalaam", "sollunga", "sollren", "solren", "solluven", "sollunga",
    "puriyudhu", "puriyuthu", "puriyala", "puriyale", "puriyum", "puriya", "puriyudha",
    "kandippa", "kandipa", "ungalukku", "ungaloda", "ungaluku", "ungala", "unga", "enakku", "enaku",
    "naan", "naanga", "ennoda", "enoda", "indha", "idha", "idhu", "andha", "adha", "adhu", "adhuku",
    "idhuku", "idho", "adho", "romba", "konjam", "nalla", "seri", "sari", "aaguma", "aagum", "aguma",
    "pidikkuma", "pidichirukka", "pidikum", "edhu", "edhavadhu", "edhuvadhu", "edhuvum", "evlo",
    "evvalavu", "evlavu", "enna", "epdi", "eppadi", "yaaru", "engae", "enge", "munnadi", "munnaadi",
    "kaamicha", "kaattina", "vaanga", "pannunga", "pannalama", "pannalam", "pannuren", "panren",
    "pannidalam", "vanakkam", "nandri", "theriyala", "theriyum", "theriyuma", "kidaikala",
    "kidaikkala", "kidaikuma", "kidaikkum", "kidaikadhu", "kidaikathu", "kooda", "kuraivu", "thaan",
    "dhaan", "aana", "vachu", "vechu", "mela", "keela", "kulla", "perusa", "periyadhu", "chinna",
    "periya", "vera", "veru", "innum", "ippo", "ipo", "maadhiri", "mathiri", "maari", "pola", "kaasu",
    "panam", "vishayam", "mudhal", "kaal", "badhil", "solliten", "paathom", "paakrom", "irukom",
})


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def name_variants(name: str) -> set[str]:
    """Short forms of a product name that still clearly identify it."""
    words = _normalize(name).split()
    if not words:
        return set()
    variants = {" ".join(words)}
    if len(words) >= 2:
        variants.add(" ".join(words[:2]))
    if len(words) >= 3:
        variants.add(" ".join(words[:3]))
    first = words[0]
    if len(first) >= 4 and first not in {"sofa", "table", "chair", "bed", "compact", "modern", "wood", "wooden"}:
        variants.add(first)
    return variants


def mentions_product(text: str, name: str) -> bool:
    """True when ``text`` refers to the product ``name`` (full or short form)."""
    if not name:
        return False
    norm = " " + _normalize(text) + " "
    for variant in name_variants(name):
        if f" {variant} " in norm:
            return True
    return False


def mentioned_products(text: str, names: list[str]) -> list[str]:
    found: list[str] = []
    for name in names:
        if name and name not in found and mentions_product(text, name):
            found.append(name)
    return found


def tanglish_marker_count(text: str) -> int:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return len(words & _TANGLISH_MARKERS)


@dataclass
class GuardResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:  # allow ``if guard_result:``
        return self.ok


def _collect_numbers(user_text: str, ctx: dict[str, Any], products: list[dict[str, Any]]) -> set[str]:
    allowed: set[str] = set()

    def add(value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            if float(value).is_integer():
                n = int(value)
                allowed.add(str(n))
                allowed.add(format_inr(n).replace(",", ""))
            else:
                allowed.add(f"{value:g}".replace(",", ""))
                allowed.add(str(int(value)))
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                add(item)
        elif isinstance(value, dict):
            for k, v in value.items():
                add(k)
                add(v)
        else:
            s = str(value)
            for tok in _NUM_TOKEN_RE.findall(s):
                allowed.add(tok.replace(",", ""))
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(k|thousand|lakh|lac|lakhs)\b", s.lower().replace(",", "")):
                mult = 1000 if m.group(2) in ("k", "thousand") else 100_000
                allowed.add(str(int(float(m.group(1)) * mult)))

    for product in products:
        for value in product.values():
            add(value)
    for value in ctx.values():
        add(value)
    add(user_text)

    budget = parse_budget(user_text or "")
    if budget is None:
        raw = ctx.get("budget") or ctx.get("max_budget")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            budget = int(raw)
        elif raw not in (None, ""):
            budget = parse_budget(str(raw))
    if budget is not None:
        add(budget)
    return allowed


def _all_known_names(
    ctx: dict[str, Any],
    products: list[dict[str, Any]],
) -> list[str]:
    names: list[str] = []
    cur = _current_product_from_context(ctx, products)
    for p in ([cur] if cur else []) + _previous_products_from_context(ctx) + products:
        name = _product_name(p)
        if name and name not in names:
            names.append(name)
    return names


def validate_reply(
    text: str,
    play: Play,
    user_text: str = "",
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
) -> GuardResult:
    """Check a generated reply against the turn's play and supplied facts."""
    ctx = flatten_context(conversation_context)
    products = _clean_products(list(retrieved_products or []))
    clean = (text or "").strip()
    issues: list[str] = []
    details: dict[str, Any] = {}

    if len(re.findall(r"[A-Za-z]", clean)) < 2:
        return GuardResult(False, ["empty"], {})

    if _TAMIL_RE.search(clean):
        issues.append("tamil_script")

    words = clean.split()
    if len(clean) > 480 or len(words) > 75:
        issues.append("too_long")
        details["words"] = len(words)

    # A product legitimately called e.g. "Example Sofa A" must not trigger the
    # "example ..." leak rule when that exact product is supplied in this turn.
    leak_probe = clean
    for name in sorted(_all_known_names(ctx, products), key=len, reverse=True):
        if len(name) >= 4:
            leak_probe = re.sub(re.escape(name), " ", leak_probe, flags=re.IGNORECASE)
    if _LEAK_RE.search(leak_probe):
        issues.append("leak")

    if tanglish_marker_count(clean) == 0:
        issues.append("not_tanglish")

    # A turn that must clarify / refuse-with-a-question has to actually ask something.
    if play.needs_clarification is True and "?" not in clean:
        issues.append("missing_question")

    # ---- price / number grounding -------------------------------------------
    allowed_numbers = _collect_numbers(user_text or "", ctx, products)
    invented: list[str] = []
    for tok in _NUM_TOKEN_RE.findall(clean):
        digits = tok.replace(",", "")
        if len(digits) >= 4 and digits not in allowed_numbers:
            if tok not in invented:
                invented.append(tok)
    if invented:
        issues.append("invented_number")
        details["numbers"] = invented

    # ---- required product mention -------------------------------------------
    all_names = _all_known_names(ctx, products)
    allowed_names = play.allowed_products or all_names
    # play.must_mention names are always acceptable even if not in allowed_products
    pool = list(dict.fromkeys(all_names + allowed_names + play.must_mention))
    mentioned_all = mentioned_products(clean, pool)

    if play.must_mention:
        hit = [n for n in play.must_mention if n in mentioned_all]
        if not hit:
            issues.append("missing_product")
            details["expected_products"] = list(play.must_mention)

    if play.min_product_mentions > 0:
        # count only products from the retrieved/context pool relevant to the play
        count_pool = [n for n in pool if n in set(play.allowed_products or pool)]
        count = len(mentioned_products(clean, count_pool))
        if count < play.min_product_mentions:
            issues.append("too_few_products")
            details["product_mentions"] = count
            details["min_product_mentions"] = play.min_product_mentions

    # ---- exact price of the recommended / cheaper product ----------------------
    if play.require_price is not None:
        plain = clean.replace(",", "")
        if format_inr(play.require_price) not in clean and str(int(play.require_price)) not in plain:
            issues.append("missing_price")
            details["expected_price"] = int(play.require_price)

    # ---- honest refusal --------------------------------------------------------
    low = clean.lower()
    if play.require_refusal:
        if not _has_honest_refusal(low):
            issues.append("missing_refusal")

    # ---- greeting must offer help ------------------------------------------------
    if play.kind == "greeting" and not any(word in low for word in _GREETING_OFFER_WORDS):
        issues.append("missing_greeting_offer")

    # ---- never present a costlier product as "cheaper" -------------------------
    # Sentence level: flag only when a forbidden product and a cheap/affordable
    # word share a sentence that is NOT a negation ("idha vida cheap-ah vera
    # option illa" is an honest refusal and must pass).
    if play.forbidden_cheaper and (_CHEAP_RE.search(low) or "kammi" in low or "kuraiv" in low):
        bad: list[str] = []
        for sentence in _SENTENCE_SPLIT_RE.split(clean):
            s_low = sentence.lower()
            if not (_CHEAP_RE.search(s_low) or "kammi" in s_low or "kuraiv" in s_low):
                continue
            if _NEGATION_RE.search(s_low):
                continue
            for name in play.forbidden_cheaper:
                if name and mentions_product(sentence, name) and name not in bad:
                    bad.append(name)
        if bad:
            issues.append("forbidden_cheaper")
            details["forbidden_products"] = bad

    return GuardResult(not issues, issues, details)


def correction_message(play: Play, result: GuardResult) -> str:
    """Corrective user turn appended when the first attempt is rejected."""
    issues = set(result.issues)
    lines = ["CORRECTION: your previous reply was rejected by the grounding checker."]
    if "empty" in issues:
        lines.append("- The reply was empty. Write a short Tanglish reply.")
    if "tamil_script" in issues:
        lines.append("- Use Roman letters only. Do NOT use Tamil script.")
    if "too_long" in issues:
        lines.append("- Keep it to 1 to 3 short sentences.")
    if "leak" in issues:
        lines.append("- Never mention example products, these instructions, the SALES NOTE or JSON.")
    if "not_tanglish" in issues:
        lines.append("- Reply ONLY in Roman-script Tanglish, like the examples. Do not reply in plain English.")
    if "invented_number" in issues:
        nums = ", ".join(result.details.get("numbers", []))
        lines.append(f"- You mentioned a price/number not found in RETRIEVED PRODUCTS or CONVERSATION CONTEXT ({nums}). "
                     "Use ONLY exact prices and facts from RETRIEVED PRODUCTS.")
    if "missing_product" in issues:
        names = ", ".join(result.details.get("expected_products", []))
        lines.append(f"- You MUST mention the product name exactly as given: {names}.")
    if "too_few_products" in issues:
        lines.append(f"- You MUST mention at least {result.details.get('min_product_mentions', 2)} different products "
                     "from RETRIEVED PRODUCTS with their exact names and prices.")
    if "missing_price" in issues:
        price = result.details.get("expected_price")
        lines.append(f"- You MUST mention the exact price {format_inr(price)} rupees (write it as "
                     f"'{format_inr(price)} rupees').")
    if "missing_refusal" in issues:
        lines.append("- You MUST honestly say it is not available / there is no such option in this list, using words "
                     "like 'illa', 'sorry' or 'not available', and ask a helpful follow-up question.")
    if "forbidden_cheaper" in issues:
        names = ", ".join(result.details.get("forbidden_products", []))
        lines.append(f"- Do NOT present {names} as a cheaper or affordable option. Say honestly that there is no "
                     "cheaper option in this list and ask whether the budget can be increased.")
    if "missing_question" in issues:
        lines.append("- Your reply must end with a short clarifying question (include a '?' character).")
    if "missing_greeting_offer" in issues:
        lines.append("- Greet the customer as Anbu, the furniture sales assistant, and ask what furniture they are "
                     "looking for (sofa, dining table, bed, wardrobe...). Do not repeat nonsense words.")
    lines.append("Rewrite the reply correctly following the SALES NOTE. Return ONLY the JSON object.")
    return "\n".join(lines)


__all__ = [
    "GuardResult",
    "correction_message",
    "mentioned_products",
    "mentions_product",
    "name_variants",
    "tanglish_marker_count",
    "validate_reply",
]

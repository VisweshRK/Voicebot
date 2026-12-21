"""Deterministic per-turn sales reasoning ("SALES NOTE").

A 1.5B-1.7B model is good at *phrasing* a Tanglish reply but unreliable at
doing the sales reasoning itself (picking the right cheaper / bigger / colour
alternative, knowing when nothing matches, deciding whether to ask a
clarifying question).  So the reasoning is done here, in plain Python, and the
LLM only has to turn the resulting ``SALES NOTE`` into a short Tanglish reply.

``analyse_turn(user_text, conversation_context, retrieved_products)`` returns
a :class:`Play`:

* ``kind``               - machine-readable play name (recommend, no_cheaper, ...)
* ``note``               - the SALES NOTE injected into the prompt
* ``needs_clarification``- expected value of the contract flag (``None`` = let the LLM decide)
* ``must_mention``       - product names that the reply must mention (any one of them)
* ``require_refusal``    - reply must honestly say "not available / no such option"
* ``min_product_mentions`` - reply must mention at least this many product names
* ``forbidden_cheaper``  - products that must never be presented as cheaper/affordable
* ``allowed_products``   - products the reply is allowed to name

The same :class:`Play` is used by :mod:`llm_tts.guard` to validate / repair
the generated reply, so prompt and guard can never drift apart.

Play precedence (matters when one sentence carries several signals, e.g.
"Adhu venam, munnadi kaamicha model nalla irundhuchu" is a *recall*, not a
rejection)::

    repeat -> recall -> colour_change -> rejection -> larger -> comparison
           -> products (over_budget / recommend)
           -> no products (greeting / unavailable / clarify)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .context import flatten_context
from .fallback import (
    AVAILABILITY_QUESTIONS,
    SEATING_CATEGORIES,
    SPECIFIC_HINTS,
    _clean_products,
    _current_product_from_context,
    _extract_signals,
    _offer_line,
    _previous_products_from_context,
    _product_colour,
    _product_name,
    _product_price,
    _product_seating,
    is_unclear,
)
from .formatting import format_inr
from .intent import (
    INTENT_ALTERNATIVES,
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

_SEATING_CATEGORIES = SEATING_CATEGORIES

REFUSAL_WORDS: tuple[str, ...] = (
    "illa", "illai", "illaye", "illatha", "sorry", "not available", "unavailable", "no other",
    "no cheaper", "no such", "kidaikala", "kidaikkala", "kidaikadhu", "kidaikathu", "stock-la illa",
    "edhuvum illa", "edhum illa", "onnum illa", "none", "empty", "maaf", "mannikunga",
)

# Words that present a product as cheap / affordable.
CHEAP_WORDS: tuple[str, ...] = (
    "cheap", "cheaper", "affordable", "kammi", "kuraivu", "kuraiva", "budget-friendly", "budget friendly",
    "less price", "low price", "kammiya",
)


@dataclass
class Play:
    """One turn's sales play: prompt note + guard expectations."""

    kind: str
    note: str
    needs_clarification: bool | None = None
    must_mention: list[str] = field(default_factory=list)
    require_refusal: bool = False
    min_product_mentions: int = 0
    forbidden_cheaper: list[str] = field(default_factory=list)
    allowed_products: list[str] = field(default_factory=list)
    require_price: int | None = None  # exact rupee price that must appear in the reply

    @property
    def is_repeat(self) -> bool:
        return self.kind == "repeat"


def _listing(products: list[dict[str, Any]], limit: int = 3) -> str:
    return "; ".join(_offer_line(p) for p in products[:limit])


def _names(products: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for p in products:
        name = _product_name(p)
        if name and name not in out:
            out.append(name)
    return out


def _size_key(p: dict[str, Any]) -> tuple[int, int]:
    return (_product_seating(p) or 0, _product_price(p) or 0)


def _score_product(
    p: dict[str, Any],
    budget: int | None,
    seating: int | None,
    category: str | None,
    colours: list[str],
    styles: list[str],
) -> tuple[int, int]:
    s = 0
    price = _product_price(p)
    hay = " ".join(str(v).lower() for v in p.values())
    if budget is not None and price is not None and price <= budget:
        s += 4
    if seating is not None and _product_seating(p) == seating:
        s += 5
    if category and category in hay:
        s += 3
    for c in colours:
        if c in _product_colour(p).lower():
            s += 3
    for st in styles:
        if st in hay:
            s += 2
    return (s, -(price or 0))


def analyse_turn(
    user_text: str,
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
) -> Play:
    """Compute the :class:`Play` for one customer turn (pure, deterministic)."""
    text = user_text or ""
    raw_ctx = conversation_context or {}
    ctx = flatten_context(raw_ctx)
    products = _clean_products(list(retrieved_products or []))
    sig = _extract_signals(text, raw_ctx)
    cur = _current_product_from_context(ctx, products)
    prev = _previous_products_from_context(ctx)
    low = text.lower()

    # -- 0) unclear / empty speech ------------------------------------------
    if (
        not text.strip()
        or "speech was unclear" in low
        or "customer said nothing" in low
        or is_unclear(text)
    ):
        return Play(
            "repeat",
            "The customer's speech is unclear or meaningless. Politely ask them to say it again in Tanglish.",
            True,
        )

    prev_names = _names(prev)
    prod_names = _names(products)
    cur_names = _names([cur]) if cur else []

    # -- 0b) direct-answer intents (memory recall / product detail / order) ---
    intent = classify_intent(text, raw_ctx)
    if intent == INTENT_MEMORY_RECALL:
        field_name = memory_field(text)
        reply_text, needs = memory_recall_reply(raw_ctx, field_name)
        return Play(
            "memory_recall",
            f"The customer is asking what they previously said ({field_name}). Answer directly from stored "
            f"preferences without recommending products: {reply_text}",
            needs,
        )
    if intent == INTENT_ORDER_TRACKING:
        reply_text, needs = order_tracking_reply()
        return Play(
            "order_tracking",
            f"The customer is asking about order tracking. Reply honestly without inventing order status: {reply_text}",
            needs,
            require_refusal=True,
        )
    if intent == INTENT_OUT_OF_SCOPE:
        reply_text, needs = out_of_scope_reply(raw_ctx)
        return Play(
            "out_of_scope",
            f"The customer asked an off-topic question unrelated to furniture shopping. "
            f"Handle it politely and redirect back to furniture shopping: {reply_text}",
            needs,
        )
    if intent == INTENT_PRODUCT_DETAIL:
        reply_text, needs = product_detail_reply(raw_ctx, products, text)
        cur_name = _product_name(cur) if cur else ""
        cur_price = _product_price(cur) if cur else None
        asks_price = any(w in low for w in ("price", "cost", "rate", "evlo", "how much"))
        return Play(
            "product_detail",
            f"The customer is asking about the currently discussed product. Answer directly from its facts: {reply_text}",
            needs,
            must_mention=[cur_name] if cur_name and not needs else [],
            allowed_products=cur_names + prod_names,
            require_price=cur_price if (asks_price and cur_price is not None and not needs) else None,
        )

    # -- 1) recall of an earlier product -------------------------------------
    if sig["recall"]:
        pool = prev or products
        if pool:
            pick = pool[0]
            if len(pool) > 1 and cur and _product_name(pool[0]).lower() == _product_name(cur).lower():
                pick = pool[1]
            pick_name = _product_name(pick)
            return Play(
                "recall",
                f"The customer is asking about a product shown earlier: {_offer_line(pick)}. "
                "Offer it again warmly and ask if they want it.",
                False,
                must_mention=[pick_name] if pick_name else [],
                allowed_products=prev_names + prod_names,
            )
        return Play(
            "recall_none",
            "The customer refers to an earlier product, but no earlier product and no retrieved product is available. "
            "Ask which model they mean, without inventing anything.",
            True,
            allowed_products=prod_names,
        )

    # -- 2) another colour -----------------------------------------------------
    if sig["colour_change"]:
        cur_col = _product_colour(cur).lower() if cur else ""
        alts = [p for p in products if _product_colour(p) and (not cur_col or _product_colour(p).lower() != cur_col)]
        if alts:
            return Play(
                "colour",
                f"The customer wants a colour other than {cur_col or 'the current one'}. "
                f"Options in a different colour: {_listing(alts)}. Mention one or two with the exact price of the "
                "first one and ask if they like it.",
                False,
                must_mention=_names(alts)[:2],
                allowed_products=prod_names + cur_names,
                require_price=_product_price(alts[0]),
            )
        if products:
            return Play(
                "colour_none",
                f"No product in a different colour is available. Current options: {_listing(products)}. "
                "Say honestly that no other colour is available and ask if they want to check another style or budget.",
                True,
                require_refusal=True,
                allowed_products=prod_names,
            )
        return Play(
            "colour_clarify",
            "No products were retrieved. Ask which colour and category they want, without naming any product.",
            True,
        )

    # -- 3) rejection / "too costly" -------------------------------------------
    if sig["rejection"]:
        cur_price = _product_price(cur) if cur else None
        cur_name = _product_name(cur) if cur else ""
        if cur_price is None and products:
            cur_price = _product_price(products[0])
            cur_name = _product_name(products[0])
        cheaper = [
            p for p in products
            if _product_price(p) is not None and cur_price is not None and _product_price(p) < cur_price
        ]
        cheaper.sort(key=lambda p: _product_price(p) or 0)
        if cheaper:
            ref = f"{cur_name} ({format_inr(cur_price)} rupees)" if cur_name and cur_price is not None else "the current product"
            return Play(
                "cheaper",
                f"The customer finds the current product {ref} too costly. "
                f"Cheaper options in RETRIEVED PRODUCTS (strictly lower price): {_listing(cheaper)}. "
                "Suggest the best cheaper option and ask if they want to see it.",
                False,
                must_mention=_names(cheaper)[:2],
                allowed_products=_names(cheaper) + cur_names + prod_names,
                require_price=_product_price(cheaper[0]),
            )
        if cur_price is not None:
            return Play(
                "no_cheaper",
                "IMPORTANT: The customer finds the current product too costly, but NO product in RETRIEVED PRODUCTS "
                f"is cheaper than {format_inr(cur_price)} rupees. Do NOT offer {cur_name or 'the current product'} "
                "or any costlier product as a cheaper option. Say honestly that there is no cheaper option in this "
                "list and ask whether the budget can be increased.",
                True,
                require_refusal=True,
                forbidden_cheaper=prod_names + cur_names + prev_names,
                allowed_products=prod_names + cur_names,
            )
        return Play(
            "no_cheaper",
            "The customer finds the current product too costly. No products were retrieved. "
            "Say honestly there is no cheaper option right now and ask about their budget.",
            True,
            require_refusal=True,
            allowed_products=cur_names,
        )

    # -- 4) something bigger ----------------------------------------------------
    if sig["larger"]:
        cur_key = _size_key(cur) if cur else (0, 0)
        bigger = [p for p in products if cur and _size_key(p) > cur_key]
        if bigger:
            bigger.sort(key=_size_key, reverse=True)
            return Play(
                "larger",
                f"The customer wants something bigger than {_offer_line(cur)}. Bigger options: {_listing(bigger)}. "
                "Mention the best bigger option and ask if they want to see it.",
                False,
                must_mention=_names(bigger)[:2],
                allowed_products=_names(bigger) + cur_names + prod_names,
            )
        if products:
            largest = max(products, key=_size_key)
            cur_txt = f" ({_offer_line(cur)})" if cur else ""
            return Play(
                "no_larger",
                "No option in RETRIEVED PRODUCTS is bigger than the current product"
                f"{cur_txt}. Say honestly none is bigger, and mention the largest available: {_offer_line(largest)}.",
                True,
                must_mention=[_product_name(largest)] if _product_name(largest) else [],
                require_refusal=True,
                allowed_products=prod_names + cur_names,
            )
        return Play(
            "larger_clarify",
            "No products were retrieved. Ask what size or seating capacity they need, without naming any product.",
            True,
        )

    # -- 5) comparison -----------------------------------------------------------
    if sig["comparison"]:
        if len(products) >= 2:
            return Play(
                "compare",
                "Compare these products for the customer using their names, prices and one key difference: "
                f"{_listing(products[:3])}. Ask which one they prefer.",
                None,
                min_product_mentions=2,
                allowed_products=prod_names,
            )
        return Play(
            "compare_unavailable",
            "Fewer than two products were retrieved, so a comparison is not possible. "
            "Ask the customer for more details, without inventing products.",
            True,
            allowed_products=prod_names,
        )

    # -- 5b) alternatives ("Vera options irukka?") ----------------------------
    if intent == INTENT_ALTERNATIVES:
        cur_key = str(cur.get("id") or _product_name(cur)) if cur else ""
        prev_keys = {str(p.get("id") or _product_name(p)) for p in prev}
        if cur_key:
            prev_keys.add(cur_key)
        unseen = [p for p in products if str(p.get("id") or _product_name(p)) not in prev_keys]
        diff_cur = [p for p in products if str(p.get("id") or _product_name(p)) != cur_key]
        alts = unseen or diff_cur
        if alts:
            return Play(
                "alternatives",
                f"The customer wants alternative options different from {_product_name(cur) if cur else 'the current product'}. "
                f"Recommend: {_listing(alts[:2])}. Do NOT repeat the previously discussed product. "
                "Mention the exact price of the first alternative and ask which one they prefer.",
                False,
                must_mention=_names(alts)[:2],
                allowed_products=_names(alts),
                require_price=_product_price(alts[0]),
            )
        return Play(
            "alternatives_none",
            "No other matching alternatives are available for the customer's confirmed preferences. "
            "Say honestly that there are no other options right now and ask if they want to change budget or style.",
            True,
            require_refusal=True,
            allowed_products=cur_names,
        )

    # -- 6) products retrieved -> recommend best match / over budget -------------
    if products:
        budget, seating, category = sig["budget"], sig["seating"], sig["category"]
        colours, styles = sig["colours"], sig["styles"]

        # Never recommend a specific sofa/chair/dining product before seating
        # capacity is explicitly confirmed (unless the user explicitly asked for
        # a variant, colour, style, or comparison).
        if category in _SEATING_CATEGORIES and seating is None and not styles and not colours:
            budget_bit = (
                f"and has confirmed a budget of {format_inr(budget)} rupees"
                if budget is not None
                else "and has NOT mentioned a budget (do NOT mention or assume a budget)"
            )
            seating_opts = (
                "2-seater, 3-seater, or L-shape sofa"
                if category == "sofa"
                else ("4-seater or 6-seater" if category == "dining table" else "how many seats they need")
            )
            return Play(
                "clarify",
                f"The customer wants a {category} {budget_bit}. "
                f"Do NOT recommend a specific product yet because seating capacity is not confirmed. "
                f"Ask ONE short clarifying question about {seating_opts}. Do not name any product.",
                True,
            )

        ranked = sorted(
            products,
            key=lambda p: _score_product(p, budget, seating, category, colours, styles),
            reverse=True,
        )
        best = ranked[0]
        best_price = _product_price(best)

        # "kanjam" = a request for cheap/affordable options counts as a budget signal
        if budget is not None and best_price is not None and all((_product_price(p) or 0) > budget for p in products):
            cheapest = min(products, key=lambda p: _product_price(p) or 0)
            return Play(
                "over_budget",
                f"The customer's budget is {format_inr(budget)} rupees. Every retrieved product is above that budget; "
                f"the cheapest is {_offer_line(cheapest)}. Say the cheapest option is above their budget and ask if "
                "the budget can be increased.",
                True,
                must_mention=[_product_name(cheapest)] if _product_name(cheapest) else [],
                require_refusal=True,
                allowed_products=prod_names,
                require_price=_product_price(cheapest),
            )

        matches: list[str] = []
        if budget is not None:
            matches.append(f"within budget {format_inr(budget)} rupees")
        if seating is not None:
            matches.append(f"{seating}-seater")
        if category:
            matches.append(category)
        if styles:
            matches.append("/".join(styles))
        if colours:
            matches.append("/".join(colours))
        reason = (" It matches: " + ", ".join(matches) + ".") if matches else ""
        second = ""
        if len(ranked) > 1 and _score_product(ranked[1], budget, seating, category, colours, styles)[0] >= \
                _score_product(best, budget, seating, category, colours, styles)[0] - 1:
            second = f" You may also mention {_offer_line(ranked[1])}."
        # Ask ONE brief, category-relevant follow-up (never force living-room wall colour on unrelated categories)
        cat_low = (category or "").lower()
        if "bed" in cat_low:
            followup = (
                "Ask ONE brief question relevant to beds (size like single/queen/king, or storage requirement) "
                "if not already specified."
            )
        elif "study" in cat_low or "desk" in cat_low:
            followup = (
                "Ask ONE brief question relevant to study tables (dimensions, drawers/storage, or usage)."
            )
        elif "dining" in cat_low:
            followup = (
                "Ask ONE brief question relevant to dining tables (seating capacity or dining area dimensions)."
            )
        elif "wardrobe" in cat_low:
            followup = (
                "Ask ONE brief question relevant to wardrobes (door count, mirror, or storage layout)."
            )
        elif "chair" in cat_low:
            followup = (
                "Ask ONE brief question relevant to chairs (office/dining/study usage or material preference)."
            )
        elif not colours:
            followup = (
                "Ask ONE brief question about whether they prefer another colour or want to see dimensions."
            )
        elif not styles:
            followup = (
                "Ask ONE brief question about their preferred design style (modern or classic wood)."
            )
        elif not sig["material"]:
            followup = (
                "Ask ONE brief question about whether they prefer fabric or wooden finish."
            )
        else:
            followup = "Ask if they'd like to know about dimensions, compare options, or see another colour."
        return Play(
            "recommend",
            f"Recommend {_offer_line(best)}.{reason}{second} Mention its exact price and say briefly why it suits "
            f"the customer in natural polite Tanglish. Do NOT repeat or echo the customer's words at the start. {followup}",
            False,
            must_mention=[_product_name(best)] if _product_name(best) else [],
            allowed_products=prod_names,
            require_price=best_price,
        )

    # -- 7) nothing retrieved ------------------------------------------------------
    category, budget = sig["category"], sig["budget"]
    if sig["greeting"] and not category:
        return Play(
            "greeting",
            "Greet the customer warmly as Anbu, the furniture sales assistant, and ask what furniture they are looking for.",
            True,
        )
    specific = (
        bool(sig["seating"])
        or any(h in low for h in SPECIFIC_HINTS)
        or ("?" in low and any(q in low for q in AVAILABILITY_QUESTIONS))
    )
    if category and specific:
        return Play(
            "unavailable",
            f"No products were retrieved. The customer is specifically asking for a {category} like that, and it is "
            f"not available right now. Say sorry, that {category} is not available right now, and ask if they want to "
            "check another category or budget. Do not name any product.",
            True,
            require_refusal=True,
        )
    if category or budget is not None or sig["seating"] is not None or sig["styles"] or sig["colours"]:
        bits: list[str] = []
        if category:
            bits.append(f"wants a {category}")
        if sig["seating"] is not None and not category:
            bits.append(f"wants a {sig['seating']}-seater")
        if budget is not None:
            bits.append(f"has a budget of {format_inr(budget)} rupees")
        if sig["styles"] and not category:
            bits.append("wants a " + "/".join(sig["styles"]) + " style")
        if sig["colours"] and not category:
            bits.append("wants " + "/".join(sig["colours"]) + " colour")

        # Ask ONE relevant clarification question at a time and never assume
        # a preference (especially budget) that the customer has not given.
        if category is None:
            ask = "what kind of furniture they need (sofa, dining table, wardrobe or bed)"
        elif category in _SEATING_CATEGORIES and sig["seating"] is None:
            if category == "sofa":
                ask = "whether they want a 2-seater, 3-seater, or L-shape sofa"
            elif category == "dining table":
                ask = "whether they want a 4-seater or 6-seater dining table"
            else:
                ask = "how many seats they need (2-seater or 3-seater)"
        elif budget is None:
            ask = "their budget"
        else:
            ask = "their style or colour preference"

        no_budget_note = (
            " Do NOT mention or assume a budget."
            if budget is None and ask != "their budget"
            else ""
        )
        subject = f"The customer {' and '.join(bits)}" if bits else "The customer has not told us what they need"
        return Play(
            "clarify",
            f"No products were retrieved yet. {subject}. "
            f"Ask ONE short clarifying question about {ask}.{no_budget_note} Do not name any product.",
            True,
        )
    return Play(
        "clarify",
        "No products were retrieved. Ask ONE short clarifying question about what kind of furniture they need "
        "(sofa, dining table, wardrobe or bed). Do NOT assume a budget or seating capacity. Do not name any product.",
        True,
    )


__all__ = [
    "AVAILABILITY_QUESTIONS",
    "CHEAP_WORDS",
    "Play",
    "REFUSAL_WORDS",
    "SPECIFIC_HINTS",
    "analyse_turn",
]

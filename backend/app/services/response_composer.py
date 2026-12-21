"""Controlled, short Tanglish/English response composer for verified catalogue results.

Used to keep customer-facing responses concise, grammatically natural, free of
customer-message echoing, and 100% grounded in verified catalogue attributes
without replacing Ollama, Qwen3 1.7B, SalesLLM, RAG, or strict filtering.
"""

from __future__ import annotations

from typing import Optional

from app.models.request_models import ExtractedIntent
from app.models.response_models import ProductCard
from app.services.session_service import SessionContext

_ACKNOWLEDGEMENTS = (
    "Kandippa sir!",
    "Seri sir!",
    "Puriyudhu sir!",
    "Ungalukku indha options irukku sir!",
)


def _format_inr(price: Optional[float]) -> str:
    if price is None:
        return "price available illa"
    return f"₹{int(round(price)):,}"


def _pick_ack(turn_index: int, *, include_options_ack: bool = False) -> str:
    pool = _ACKNOWLEDGEMENTS if include_options_ack else _ACKNOWLEDGEMENTS[:3]
    return pool[turn_index % len(pool)]


def _short_product_label(p: ProductCard) -> str:
    """Compact name + exact INR price without copying long English descriptions."""
    return f"{p.product_name} {_format_inr(p.price)}"


def _category_followup(
    intent: ExtractedIntent,
    session: SessionContext,
    products: list[ProductCard],
    *,
    tanglish: bool,
) -> tuple[str, bool]:
    """Return one short, relevant follow-up question (only when helpful)."""
    cat = (session.preferred_category or "").lower()

    if intent.intent == "browse_all":
        if tanglish:
            return "Idhula endha category paakkanum sir?", True
        return "Which category would you like to explore further?", True

    if cat == "sofa" and session.seating_capacity is None and len(products) >= 2:
        if tanglish:
            return "Ungalukku endha seating preference sir?", True
        return "Which seating capacity do you prefer?", True

    if session.preferred_colour is None and len(products) == 1:
        if tanglish:
            return "Vera colour-la paakkanuma sir?", False
        return "Would you like to see another colour?", False

    if cat in {"study table", "bed", "dining table", "wardrobe"} and session.dimensions is None:
        if tanglish:
            return "Idhoda size details venuma sir?", False
        return "Would you like the dimensions?", False

    if len(products) >= 2:
        if tanglish:
            return "Innum vera models paakkanuma sir?", False
        return "Would you like to see more options?", False

    if tanglish:
        return "Ungalukku vera edhavadhu requirement irukka sir?", False
    return "Is there anything else you'd like to check?", False


def compose_controlled_reply(
    *,
    intent: ExtractedIntent,
    session: SessionContext,
    products: list[ProductCard],
    retrieval_error: Optional[str] = None,
    comparison_mode: bool = False,
) -> tuple[str, bool]:
    """Compose a short, natural, grounded response in Tanglish (default) or English."""
    tanglish = intent.language_style != "english"
    turn_idx = len(session.history) // 2

    # 1. Safety & greeting fast paths
    if intent.intent == "security_refusal":
        return (
            "Sorry sir, internal details share panna mudiyaadhu. Furniture paakka help pannalama?"
            if tanglish
            else "Sorry, I cannot share internal configuration. How can I help you with furniture?",
            False,
        )
    if intent.intent == "rude_calm":
        return (
            "Sorry for the inconvenience sir. Enna furniture venum nu sollunga, help panren."
            if tanglish
            else "Sorry for the inconvenience. Please let me know what furniture you are looking for.",
            True,
        )
    if intent.intent == "out_of_scope":
        return (
            "Sorry sir, naan furniture assistant mattum. Sofa, bed, table, chair, wardrobe pathi kelunga!"
            if tanglish
            else "I can only help with furniture shopping — sofas, beds, tables, chairs, wardrobes, and study tables.",
            False,
        )
    if intent.intent == "greeting":
        return (
            "Vanakkam sir! Enna furniture paakureenga? Sofa, bed, study table, dining table, chair, illa wardrobe?"
            if tanglish
            else "Hello! What furniture are you looking for today — sofa, bed, study table, dining table, chair, or wardrobe?",
            True,
        )

    # 2. Honest retrieval failure (never leak raw internal error text to customer)
    if retrieval_error:
        return (
            "Sorry sir, ippo catalogue service connect aagala. Konjam neram kalichu try pannunga."
            if tanglish
            else "Sorry, the catalogue service is temporarily unavailable. Please try again in a moment.",
            False,
        )

    # 3. Direct dimensions / size question on current product
    if intent.intent == "dimensions_detail":
        curr = session.get_product_by_id(session.current_product_id) or (products[0] if products else None)
        if curr and curr.dimensions:
            if tanglish:
                return f"{curr.product_name} size {curr.dimensions} sir. Vera colour-la paakkanuma sir?", False
            return f"The {curr.product_name} measures {curr.dimensions}. Would you like any other details?", False
        if curr:
            if tanglish:
                return f"Sorry sir, {curr.product_name}-oda dimensions catalogue-la illa. Vera details paakkanuma sir?", False
            return f"Sorry, dimensions for {curr.product_name} are not listed in the catalogue.", False
        if tanglish:
            return "Endha product-oda size details venum sir?", True
        return "Which product's dimensions would you like to know?", True

    # 4. Side-by-side comparison
    if comparison_mode and len(products) >= 2:
        p1, p2 = products[0], products[1]
        if tanglish:
            return (
                f"{_pick_ack(turn_idx)} {_short_product_label(p1)} ({p1.colour or 'colour not listed'}) "
                f"and {_short_product_label(p2)} ({p2.colour or 'colour not listed'}). "
                f"Idhoda size details venuma sir?"
            ), False
        return (
            f"Comparing {_short_product_label(p1)} ({p1.colour or 'colour not listed'}) "
            f"with {_short_product_label(p2)} ({p2.colour or 'colour not listed'}). "
            f"Would you like their dimensions?"
        ), False

    # 5. No matching products
    if not products:
        if intent.intent == "more_options":
            return (
                "Sir, unga current filters-ku vera matching models available illa. "
                "Budget konjam increase pannalama, illa different seating options paakkalama?"
                if tanglish
                else "Sorry, there are no other matching models for your current filters. "
                "Would you like to increase the budget or try a different seating option?",
                True,
            )
        if intent.intent == "previous":
            return (
                "Sorry sir, previous product details save aagala. Endha category paakkanum sir?"
                if tanglish
                else "I don't have a previous product in this session yet. Which category would you like to see?",
                True,
            )
        if not session.active_filters():
            return (
                "Enna furniture venum sir? Budget illa category sollunga."
                if tanglish
                else "What furniture, budget, or colour are you looking for?",
                True,
            )
        return (
            "Sorry sir, indha requirements-kku exact match ippo illa. Budget illa colour konjam maathi paakkanuma sir?"
            if tanglish
            else "Sorry, no exact match was found for your requirements. Would you like to adjust the budget or colour?",
            True,
        )

    # 6. Global browse-all summary (short category-wise list)
    if intent.intent == "browse_all":
        cats = list(dict.fromkeys((p.category or "Other") for p in products))
        cat_text = ", ".join(cats)
        budget_part = f"{_format_inr(session.max_price)} budget-kulla " if session.max_price is not None else ""
        if tanglish:
            return (
                f"{budget_part}{len(products)} furniture options irukku sir ({cat_text}). "
                f"Idhula endha category paakkanum sir?",
                True,
            )
        budget_en = f" under {_format_inr(session.max_price)}" if session.max_price is not None else ""
        return (
            f"Found {len(products)} options{budget_en} across {cat_text}. "
            f"Which category would you like to explore?",
            True,
        )

    # 7. Availability yes/no answer (direct answer!)
    if intent.intent == "availability" and products:
        top = products[0]
        col = f"{top.colour} colour-la " if top.colour else ""
        stock = top.availability or "available"
        if tanglish:
            return (
                f"Aama sir! {top.product_name} {col}{stock}-la irukku, price {_format_inr(top.price)}. "
                f"Idhoda size details venuma sir?",
                False,
            )
        col_en = f" in {top.colour}" if top.colour else ""
        return (
            f"Yes, {top.product_name}{col_en} is {stock} at {_format_inr(top.price)}. "
            f"Would you like its dimensions?",
            False,
        )

    # 8. Single verified product recommendation
    if len(products) == 1:
        p = products[0]
        ack = _pick_ack(turn_idx, include_options_ack=False)
        col_part = f"{p.colour} colour-la irukku, " if p.colour else ""
        followup, needs_clar = _category_followup(intent, session, products, tanglish=tanglish)
        if tanglish:
            return (
                f"{ack} Ungalukku {p.product_name} suggest panren. "
                f"{col_part}price {_format_inr(p.price)}. {followup}",
                needs_clar,
            )
        col_en = f" in {p.colour}" if p.colour else ""
        return (
            f"I recommend the {p.product_name}{col_en} at {_format_inr(p.price)}. {followup}",
            needs_clar,
        )

    # 9. Multiple verified products (concise top 2 names + prices)
    top_two = ", ".join(_short_product_label(p) for p in products[:2])
    followup, needs_clar = _category_followup(intent, session, products, tanglish=tanglish)
    if session.max_price is not None:
        if tanglish:
            return (
                f"{_format_inr(session.max_price)} budget-kulla indha options irukku sir! "
                f"{top_two}. {followup}",
                needs_clar,
            )
        return (
            f"Here are matching options under {_format_inr(session.max_price)}: {top_two}. {followup}",
            needs_clar,
        )

    ack = _pick_ack(turn_idx, include_options_ack=True)
    if tanglish:
        return f"{ack} {top_two}. {followup}", needs_clar
    return f"Here are some matching options: {top_two}. {followup}", needs_clar

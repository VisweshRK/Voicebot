"""Unified conversation orchestration shared by /chat and /voice."""

import logging
import re
from typing import Any, Optional

from app.models.request_models import ExtractedIntent
from app.models.response_models import ChatResponse, ProductCard
from app.services.catalogue_client import CatalogueClient
from app.services.llm_client import LLMClient
from app.services.product_filter import apply_strict_filters, normalize_category, normalize_colour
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
}


def rule_based_extract_intent(message: str, session: SessionContext) -> ExtractedIntent:
    """Lightweight Tanglish/English extractor used when LLM is unconfigured or fails."""
    low = message.strip().lower()
    words = set(re.findall(r"[a-z0-9]+", low))

    intent = ExtractedIntent(search_query=message.strip())
    intent.language_style = "tanglish" if (words & _TANGLISH_MARKERS) else "english"

    # Greeting
    if re.fullmatch(r"(?:hi|hello|hey|vanakkam|bro hi|hi bro)[!. ]*", low):
        intent.intent = "greeting"
        return intent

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

    # Budget / max price (supports 20k, 20,000, ₹15000, 15000 kulla, under 20000)
    k_match = re.search(r"(\d+(?:\.\d+)?)\s*k\b", low)
    rs_match = re.search(r"(?:rs\.?|inr|₹|under|below|kulla|budget|within|upto|up to)?\s*(\d{1,2},\d{3}|\d{4,6})\b", low)
    if k_match:
        intent.max_price = float(k_match.group(1)) * 1000.0
    elif rs_match:
        intent.max_price = float(rs_match.group(1).replace(",", ""))

    # Seating capacity
    seat_match = re.search(r"\b(one|two|three|four|five|six|single|[1-6])\s*-?\s*seater\b", low)
    if seat_match:
        intent.seating_capacity = _SEATING_WORDS.get(seat_match.group(1))

    # Colour
    for col in _COLOUR_WORDS:
        if re.search(rf"\b{re.escape(col)}\b", low):
            intent.colour = normalize_colour(col)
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

    # Follow-up cues
    if re.search(r"\bvera\s*colou?r\b|\bother\s*colou?r\b|\bdifferent\s*colou?r\b|\banother\s*colou?r\b", low):
        intent.wants_alternative = True
        intent.refers_to_previous = True
        intent.intent = "alternative"
        if session.preferred_colour and not intent.colour:
            intent.exclude_colour = session.preferred_colour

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
        if session.last_products and not found_category:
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
        if intent.topic_changed:
            logger.info("Topic change detected for session %s -> resetting old constraints", session.session_id)
            session.clear_product_constraints()

        if intent.category:
            session.preferred_category = normalize_category(intent.category)
        if intent.max_price is not None:
            session.max_price = intent.max_price
        if intent.colour:
            session.preferred_colour = normalize_colour(intent.colour)
            # Clear exclusion if user explicitly asks for that colour again
            session.excluded_colours = [c for c in session.excluded_colours if c != session.preferred_colour]
        if intent.exclude_colour:
            excl = normalize_colour(intent.exclude_colour)
            if excl and excl not in session.excluded_colours:
                session.excluded_colours.append(excl)
            if session.preferred_colour == excl:
                session.preferred_colour = None
        if intent.material:
            session.preferred_material = intent.material.strip().lower()
        if intent.seating_capacity is not None:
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

        # 3. Greeting fast path (no unnecessary retrieval)
        if intent.intent == "greeting" and not session.preferred_category:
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

        if intent.intent in {"previous", "second"}:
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
                dimensions=session.dimensions,
                available_only=session.available_only,
            )
            filtered = filter_result.products

            # Respect "Show me another one" exclusions if other candidates remain
            if session.excluded_product_ids and filtered:
                remaining = [p for p in filtered if p.product_id not in session.excluded_product_ids]
                if remaining:
                    filtered = remaining

            # Sort cheapest first when user asked for cheaper options
            if intent.wants_cheaper:
                filtered.sort(key=lambda p: (p.price is None, p.price if p.price is not None else float("inf")))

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
        llm_res = await self._llm.generate_reply(
            user_message=user_message,
            history=session.history,
            session_context=structured_context,
            products=filtered,
            retrieval_error=retrieval_error,
        )
        needs_clarification = False
        if llm_res.status == "ok" and llm_res.text:
            assistant_message = llm_res.text
            needs_clarification = getattr(llm_res, "needs_clarification", False)
            # Never show random furniture cards under non-shopping replies
            # (identity, smalltalk, off-topic, memory recall, order tracking, greeting, repeat).
            if llm_res.play in {"out_of_scope", "memory_recall", "order_tracking", "greeting", "repeat"}:
                filtered = []
                comparison_mode = False
        else:
            if llm_res.error:
                warnings.append(llm_res.error)
            assistant_message, needs_clarification = _build_grounded_fallback_reply(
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

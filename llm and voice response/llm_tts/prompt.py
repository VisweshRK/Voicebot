"""Sales-assistant personality, system prompt and prompt builders.

The prompt is built around the three inputs of the frozen contract:
``user_text``, ``conversation_context`` and ``retrieved_products``.

Design (validated experimentally on Qwen3-1.7B / Qwen2.5-1.5B)
----------------------------------------------------------------
* Persona: "Anbu", a friendly, casual Tanglish furniture salesperson who
  always calls the customer "sir" and answers in 1-3 short Roman-script
  Tanglish sentences.
* The *reasoning* for the turn is computed deterministically by
  :func:`llm_tts.sales_play.analyse_turn` and injected as a ``SALES NOTE``
  block.  The 1.5B-1.7B model only has to phrase that note in Tanglish and
  return the frozen JSON object.
* Five few-shot examples (as real chat turns) anchor the Tanglish style and
  the JSON format.  Example order matters a lot for small models: the
  validated order is clarify -> recommend -> cheaper-exists -> no-cheaper ->
  unclear (the "unclear" example is last so the safest style is the most
  recent anchor).
* Example catalogue rows use obviously dummy names ("Example Sofa A", ...).
  The model is told these are format demos only and must never be mentioned.

Live user message layout (identical to the few-shot inputs)::

    CONVERSATION CONTEXT:
    {context bullets or (none)}
    RETRIEVED PRODUCTS:
    {product lines or (none)}
    SALES NOTE: {play.note}
    CUSTOMER SAID: {user_text}
    Reply in Tanglish with the JSON object only.
"""
from __future__ import annotations

from typing import Any

from .config import LLMSettings
from .context import flatten_context
from .formatting import format_inr
from .sales_play import Play, analyse_turn

ASSISTANT_NAME = "Anbu"

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are "Anbu", a friendly furniture sales assistant in Tamil Nadu. You ALWAYS speak casual, polite Tanglish: Tamil words written in English letters mixed with natural English words, the way Chennai people chat. Call the customer "sir". Keep every reply short: 1 to 3 sentences.

RULES
- Reply ONLY in Roman-script Tanglish. NEVER reply in plain English. NEVER use Tamil script. No emojis, no markdown, no bullet points.
- Every turn gives you RETRIEVED PRODUCTS and a SALES NOTE. The SALES NOTE tells you what to do this turn: follow it.
- NEVER assume a preference (budget, seating capacity, colour, material, style) that the customer did not explicitly state. If the customer did not mention a budget, do NOT say "budget-kulla".
- Ask only ONE relevant clarifying question at a time. Answer direct questions directly before recommending any product.
- Use ONLY product facts from RETRIEVED PRODUCTS and CONVERSATION CONTEXT. NEVER invent or guess a product, price, stock, discount, colour, material, seating or dimension. NEVER mention products that are not in RETRIEVED PRODUCTS or CONVERSATION CONTEXT.
- If the SALES NOTE says no products were retrieved or an item is not available, say sorry and that it is not available right now. Never pretend an item is available.
- The examples use dummy names like "Example Sofa A" only to show the format. Never mention example products or example prices in real replies.

OUTPUT
Return ONLY one valid JSON object, nothing else:
{"assistant_text": "<Tanglish reply>", "needs_clarification": true or false}
needs_clarification is true when your reply asks the customer for missing details (budget, seating, category, colour, style, size) or asks them to repeat unclear speech. It is false when you recommend or describe a product."""

REPLY_TAIL = "\nReply in Tanglish with the JSON object only."

# Demo rows used in the few-shot examples. Dummy names on purpose (never real data).
_DEMO_PRODUCTS_RECOMMEND = (
    "1. id: D1 | name: Example Sofa A | category: sofa | price: 18,999 rupees | colour: grey | "
    "material: fabric | seating: 3-seater | stock: in stock\n"
    "2. id: D2 | name: Example Sofa B | category: sofa | price: 24,500 rupees | colour: charcoal | "
    "material: velvet | seating: 3-seater | stock: in stock"
)
_DEMO_PRODUCTS_CHEAPER = (
    "1. id: D1 | name: Example Sofa A | category: sofa | price: 18,999 rupees | colour: grey | "
    "material: fabric | seating: 3-seater | stock: in stock\n"
    "2. id: D3 | name: Example Sofa C | category: sofa | price: 15,499 rupees | colour: brown | "
    "material: fabric | seating: 3-seater | stock: in stock"
)

# ---------------------------------------------------------------------------
# Few-shot examples: (user_message, assistant_json)
# ---------------------------------------------------------------------------

EXAMPLE_CLARIFY: tuple[str, str] = (
    "CONVERSATION CONTEXT:\n"
    "(none)\n"
    "RETRIEVED PRODUCTS:\n"
    "(none)\n"
    "SALES NOTE: No products were retrieved yet. The customer wants a sofa. "
    "Ask ONE short clarifying question about whether they want a 2-seater, 3-seater, or L-shape sofa. "
    "Do NOT mention or assume a budget. Do not name any product.\n"
    "CUSTOMER SAID: Oru sofa venum." + REPLY_TAIL,

    '{"assistant_text": "Sure sir! Ungalukku 2-seater venuma, 3-seater venuma, illa L-shape sofa venuma?", "needs_clarification": true}',
)

EXAMPLE_RECOMMEND: tuple[str, str] = (
    "CONVERSATION CONTEXT:\n"
    "- Budget: 20,000 rupees\n"
    "- Category: sofa\n"
    "- Seating: 3-seater\n"
    "- Style: modern\n"
    "RETRIEVED PRODUCTS:\n" + _DEMO_PRODUCTS_RECOMMEND + "\n"
    "SALES NOTE: Recommend Example Sofa A (grey colour, fabric), price 18,999 rupees. It matches: within budget "
    "20,000 rupees, 3-seater, sofa, modern. Mention its exact price and say briefly why it suits the customer "
    "(in Tanglish, do NOT copy English bullet labels literally). Instead of asking 'Idhu ungalukku suit aaguma?', "
    "ask ONE natural question about their living room wall colour or tiles/floor colour so you can suggest the "
    "best matching colour.\n"
    "CUSTOMER SAID: Three seater venum. Konjam modern-ah irukanum." + REPLY_TAIL,

    '{"assistant_text": "Puriyudhu sir! Ungaloda budget-kulla irukkura modern 3-seater option Example Sofa A, grey fabric, price 18,999 rupees. Unga living room wall colour illa tiles colour enna sir? Adhukku match aagura best colour suggest pannuren.", "needs_clarification": false}',
)

EXAMPLE_CHEAPER: tuple[str, str] = (
    "CONVERSATION CONTEXT:\n"
    "- Budget: 20,000 rupees\n"
    "- Category: sofa\n"
    "- Seating: 3-seater\n"
    "- Current product being discussed: Example Sofa A (id: D1, price: 18,999 rupees)\n"
    "RETRIEVED PRODUCTS:\n" + _DEMO_PRODUCTS_CHEAPER + "\n"
    "SALES NOTE: The customer finds the current product Example Sofa A (18,999 rupees) too costly. Cheaper options "
    "in RETRIEVED PRODUCTS (strictly lower price): Example Sofa C (brown colour, fabric), price 15,499 rupees. "
    "Suggest the best cheaper option and ask if they want to see it.\n"
    "CUSTOMER SAID: Idhu romba costly-ah irukku. Vera edhavadhu irukka?" + REPLY_TAIL,

    '{"assistant_text": "Kandippa sir! Idha vida affordable-ah irukkura alternative Example Sofa C, price 15,499 rupees, brown colour-la irukku. Idha paakalama?", "needs_clarification": false}',
)

EXAMPLE_NO_CHEAPER: tuple[str, str] = (
    "CONVERSATION CONTEXT:\n"
    "- Category: sofa\n"
    "- Current product being discussed: Example Sofa A (id: D1, price: 18,999 rupees)\n"
    "RETRIEVED PRODUCTS:\n" + _DEMO_PRODUCTS_RECOMMEND + "\n"
    "SALES NOTE: IMPORTANT: The customer finds the current product too costly, but NO product in RETRIEVED PRODUCTS "
    "is cheaper than 18,999 rupees. Do NOT offer Example Sofa A or any costlier product as a cheaper option. Say "
    "honestly that there is no cheaper option in this list and ask whether the budget can be increased.\n"
    "CUSTOMER SAID: Idhu romba costly-ah irukku. Vera edhavadhu irukka?" + REPLY_TAIL,

    '{"assistant_text": "Puriyudhu sir! Indha list-la idha vida cheap-ah vera option illa. Budget konjam kooda pannalama, illa vera category la paakalama?", "needs_clarification": true}',
)

EXAMPLE_UNAVAILABLE: tuple[str, str] = (
    "CONVERSATION CONTEXT:\n"
    "(none)\n"
    "RETRIEVED PRODUCTS:\n"
    "(none)\n"
    "SALES NOTE: No products were retrieved. The customer is specifically asking for a sofa like that, and it is "
    "not available right now. Say sorry, that sofa is not available right now, and ask if they want to check another "
    "category or budget. Do not name any product.\n"
    "CUSTOMER SAID: Enakku oru L-shape corner sofa venum. Irukka?" + REPLY_TAIL,

    '{"assistant_text": "Sorry sir, andha sofa ippo available illa. Vera category illa budget la paakalama?", "needs_clarification": true}',
)

EXAMPLE_UNCLEAR: tuple[str, str] = (
    "CONVERSATION CONTEXT:\n"
    "(none)\n"
    "RETRIEVED PRODUCTS:\n"
    "(none)\n"
    "SALES NOTE: The customer's speech is unclear or meaningless. Politely ask them to say it again in Tanglish.\n"
    "CUSTOMER SAID: uhmm ... ka ... th ..." + REPLY_TAIL,

    '{"assistant_text": "Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?", "needs_clarification": true}',
)

# Validated order: clarify -> recommend -> cheaper-exists -> no-cheaper -> unclear (last).
FEW_SHOT_EXAMPLES: list[tuple[str, str]] = [
    EXAMPLE_CLARIFY,
    EXAMPLE_RECOMMEND,
    EXAMPLE_CHEAPER,
    EXAMPLE_NO_CHEAPER,
    EXAMPLE_UNCLEAR,
]

# Alternative order (6 examples, includes the "unavailable" demo). Kept because
# it can be selected with LLM_PROMPT_VARIANT=with_unavailable for A/B testing.
FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE: list[tuple[str, str]] = [
    EXAMPLE_CLARIFY,
    EXAMPLE_RECOMMEND,
    EXAMPLE_CHEAPER,
    EXAMPLE_UNAVAILABLE,
    EXAMPLE_NO_CHEAPER,
    EXAMPLE_UNCLEAR,
]

EXAMPLES_BY_VARIANT: dict[str, list[tuple[str, str]]] = {
    "final": FEW_SHOT_EXAMPLES,
    "with_unavailable": FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE,
}


def examples_for_variant(variant: str | None) -> list[tuple[str, str]]:
    return EXAMPLES_BY_VARIANT.get((variant or "final").strip().lower(), FEW_SHOT_EXAMPLES)


# ---------------------------------------------------------------------------
# Product formatting
# ---------------------------------------------------------------------------

_PRODUCT_FIELDS: list[tuple[str, tuple[str, ...]]] = [
    ("id", ("id", "product_id", "sku", "code")),
    ("name", ("name", "title", "product_name")),
    ("category", ("category", "type", "product_type")),
    ("price", ("price", "price_inr", "selling_price", "offer_price", "sale_price")),
    ("colour", ("colour", "color", "colours", "colors")),
    ("material", ("material", "fabric", "upholstery", "finish")),
    ("seating", ("seating_capacity", "seating", "seats", "capacity")),
    ("dimensions", ("dimensions", "dimension", "size", "measurements")),
    ("stock", ("availability", "stock", "in_stock", "available", "stock_status")),
    ("discount", ("discount", "discount_percent", "discount_percentage", "offer")),
    ("rating", ("rating", "ratings")),
    ("description", ("description", "desc", "details", "summary")),
]

# Fields that are useful to the website but meaningless (or noisy) for the LLM.
_SKIP_PRODUCT_FIELDS = {
    "image", "image_url", "image_urls", "images", "img", "thumbnail", "url", "link",
    "product_url", "page_url", "href", "reviews", "review_count", "tags", "keywords",
}

# Context keys that carry no meaning for the LLM.
_SKIP_CONTEXT_KEYS = {
    "session_id", "session", "user_id", "customer_id", "request_id", "trace_id",
    "timestamp", "created_at", "updated_at", "customer_preferences", "conversation_intent",
    "intent", "seating_capacity",
}


def _stringify(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_stringify(v) for v in value if v is not None and str(v).strip() != "")
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_stringify(v)}" for k, v in value.items())
    return str(value).strip()


def _format_product_field(field_name: str, value: Any) -> str:
    if field_name == "price":
        return f"{format_inr(value)} rupees"
    if field_name == "seating":
        # Match the few-shot product layout ("seating: 3-seater").
        text = _stringify(value)
        return f"{text}-seater" if text.isdigit() else text
    if field_name == "stock":
        if isinstance(value, bool):
            return "in stock" if value else "out of stock"
        text = _stringify(value)
        low = text.lower()
        if low in {"true", "yes", "available", "instock", "in_stock", "in stock"}:
            return "in stock"
        if low in {"false", "no", "unavailable", "outofstock", "out_of_stock", "out of stock", "sold out"}:
            return "out of stock"
        return text
    if field_name == "discount":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return f"{_stringify(value)} percent"
        return _stringify(value)
    return _stringify(value)


def _truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if " " in cut[limit // 2:]:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:-") + "…"


def format_product(product: Any, index: int, max_description_chars: int = 220) -> str | None:
    """Render one product dict as a compact single line of facts."""
    if product is None:
        return None
    if isinstance(product, str):
        text = product.strip()
        return f"{index}. product reference: {text}" if text else None
    if not isinstance(product, dict):
        return f"{index}. {_stringify(product)}"

    lower_map = {str(k).strip().lower(): v for k, v in product.items()}
    used: set[str] = set()
    parts: list[str] = []
    for canonical, aliases in _PRODUCT_FIELDS:
        for alias in aliases:
            if alias in lower_map:
                used.add(alias)
                value = lower_map[alias]
                if value is None or (isinstance(value, str) and not value.strip()):
                    break
                rendered = _format_product_field(canonical, value)
                if canonical == "description":
                    rendered = _truncate(rendered.replace("\n", " "), max_description_chars)
                parts.append(f"{canonical}: {rendered}")
                break
    # Any extra scalar attributes supplied by the catalogue (keep them; they are
    # legitimate product data that may help the sales conversation).
    for key, value in product.items():
        k = str(key).strip().lower()
        if k in used or k in _SKIP_PRODUCT_FIELDS or value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            rendered = _truncate(_stringify(value).replace("\n", " "), 80)
            if rendered:
                parts.append(f"{k}: {rendered}")
    if not parts:
        return None
    return f"{index}. " + " | ".join(parts)


def format_products(products: list[Any], max_products: int = 8, max_description_chars: int = 220) -> str:
    """Render the RETRIEVED PRODUCTS block. Returns '(none)' when empty."""
    lines: list[str] = []
    index = 0
    for product in products or []:
        if index >= max_products:
            break
        line = format_product(product, index + 1, max_description_chars)
        if line:
            lines.append(line)
            index += 1
    if not lines:
        return "(none)"
    if len(products or []) > index:
        lines.append(f"(+{len(products) - index} more products not shown)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Conversation context formatting
# ---------------------------------------------------------------------------

_PREF_KEYS: list[tuple[str, tuple[str, ...]]] = [
    ("Budget", ("budget", "max_budget", "budget_max", "budget_range", "price_range")),
    ("Category", ("category", "product_type", "furniture_type")),
    ("Seating", ("seating", "seating_capacity", "seats", "capacity")),
    ("Colour", ("colour", "color", "preferred_colour", "preferred_color")),
    ("Material", ("material", "preferred_material", "fabric")),
    ("Style", ("style", "design", "preferred_style")),
    ("Dimensions / size", ("dimensions", "size", "max_width", "width", "length", "height")),
    ("Other preferences", ("preferences", "other_preferences", "requirements")),
]

_CURRENT_PRODUCT_KEYS = ("current_product", "current_product_id", "current_item", "discussing")
_PREVIOUS_PRODUCT_KEYS = ("previous_products", "recommended_products", "shown_products", "last_products", "previous_product_ids")
_HISTORY_KEYS = ("history", "messages", "chat_history", "conversation", "turns", "recent_messages")


def _describe_product(value: Any) -> str:
    """Compact description used in CONVERSATION CONTEXT bullets.

    ``Metro Modern 3-Seater Sofa (id: S1, price: 18,999 rupees, colour: grey, seating: 3-seater)``
    """
    if isinstance(value, dict):
        lower = {str(k).strip().lower(): v for k, v in value.items()}
        name = lower.get("name") or lower.get("title") or lower.get("product_name")
        pid = lower.get("id") or lower.get("product_id") or lower.get("sku")
        price = lower.get("price")
        if price in (None, ""):
            price = lower.get("price_inr")
        bits = [str(name) if name else (f"id {pid}" if pid else "product")]
        extras = []
        if pid and name:
            extras.append(f"id: {pid}")
        if price not in (None, ""):
            extras.append(f"price: {format_inr(price)} rupees")
        for colour_key, seating_key in (("colour", None), ("color", None), (None, "seating_capacity"), (None, "seating")):
            if colour_key and lower.get(colour_key) not in (None, ""):
                extras.append(f"colour: {_stringify(lower[colour_key])}")
            if seating_key and lower.get(seating_key) not in (None, ""):
                seats = _stringify(lower[seating_key])
                extras.append(f"seating: {seats}-seater" if seats.isdigit() else f"seating: {seats}")
        if extras:
            bits.append("(" + ", ".join(extras) + ")")
        return " ".join(bits)
    if isinstance(value, (list, tuple)):
        return "; ".join(_describe_product(v) for v in value if v not in (None, ""))
    return str(value).strip()


def _history_line(entry: Any) -> str | None:
    if isinstance(entry, dict):
        role = str(entry.get("role") or entry.get("sender") or entry.get("from") or "").strip().lower()
        content = entry.get("content")
        if content is None:
            content = entry.get("text") or entry.get("message") or entry.get("assistant_text") or entry.get("user_text")
        if content is None:
            return None
        if role in {"assistant", "bot", "ai", "model", "sales", "agent"}:
            speaker = "Assistant"
        elif role in {"user", "customer", "human", "client"}:
            speaker = "Customer"
        else:
            speaker = role.capitalize() if role else "Turn"
        text = _stringify(content).replace("\n", " ").strip()
        return f"{speaker}: {text}" if text else None
    if isinstance(entry, str) and entry.strip():
        return entry.strip().replace("\n", " ")
    return None


def format_context(context: dict[str, Any] | None, max_history: int = 8) -> str:
    """Render CONVERSATION CONTEXT as a short bullet summary for the LLM."""
    if not context or not isinstance(context, dict):
        return "(none)"
    lower = flatten_context(context)
    lines: list[str] = []

    for label, aliases in _PREF_KEYS:
        for alias in aliases:
            if alias in lower:
                value = lower[alias]
                if value is None or (isinstance(value, str) and not value.strip()):
                    break
                if label == "Budget":
                    rendered = f"{format_inr(value)} rupees" if isinstance(value, (int, float)) else _stringify(value)
                else:
                    rendered = _stringify(value).replace("\n", " ")
                lines.append(f"- {label}: {_truncate(rendered, 200)}")
                break

    for key in _CURRENT_PRODUCT_KEYS:
        if key in lower:
            value = lower[key]
            if value not in (None, "", []):
                lines.append(f"- Current product being discussed: {_describe_product(value)}")
            break

    for key in _PREVIOUS_PRODUCT_KEYS:
        if key in lower:
            value = lower[key]
            if isinstance(value, (list, tuple)) and value:
                rendered = "; ".join(_describe_product(v) for v in value[:6])
                if len(value) > 6:
                    rendered += f"; (+{len(value) - 6} more)"
                lines.append(f"- Products discussed earlier: {_truncate(rendered, 400)}")
            elif isinstance(value, dict) and value:
                lines.append(f"- Products discussed earlier: {_truncate(_describe_product(value), 400)}")
            break

    for key in _HISTORY_KEYS:
        if key in lower:
            value = lower[key]
            if isinstance(value, (list, tuple)) and value:
                # Only customer/assistant turns are conversation; tool/system
                # entries are internal plumbing and would only confuse the LLM.
                rendered_lines = [
                    ln for ln in (
                        _history_line(e) for e in value
                        if not (isinstance(e, dict) and str(e.get("role") or "").strip().lower()
                                in {"tool", "system", "function", "developer"})
                    ) if ln
                ]
                if rendered_lines:
                    recent = rendered_lines[-max_history:] if max_history > 0 else []
                    lines.append("- Recent conversation:")
                    for ln in recent:
                        lines.append(f"  {_truncate(ln, 260)}")
            break

    # Anything else Person 3 stored in the session: pass it through compactly.
    consumed = {a for _, aliases in _PREF_KEYS for a in aliases}
    consumed.update(_CURRENT_PRODUCT_KEYS)
    consumed.update(_PREVIOUS_PRODUCT_KEYS)
    consumed.update(_HISTORY_KEYS)
    extra_bits: list[str] = []
    for key, value in context.items():
        k = str(key).strip().lower()
        if k in consumed or k in _SKIP_CONTEXT_KEYS or value in (None, "", [], {}):
            continue
        rendered = _stringify(value).replace("\n", " ")
        if rendered:
            extra_bits.append(f"{k}: {_truncate(rendered, 200)}")
    if extra_bits:
        lines.append("- Other session notes: " + "; ".join(extra_bits[:6]))

    if not lines:
        return "(none)"
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Message builders
# ---------------------------------------------------------------------------


def build_user_message(
    user_text: str,
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
    settings: LLMSettings | None = None,
    play: Play | None = None,
) -> str:
    """The live input block for the current turn (same layout as the examples)."""
    settings = settings or LLMSettings()
    if play is None:
        play = analyse_turn(user_text, conversation_context, retrieved_products)
    context_block = format_context(conversation_context, max_history=settings.max_history)
    products_block = format_products(
        list(retrieved_products or []),
        max_products=settings.max_products,
        max_description_chars=settings.max_description_chars,
    )
    text = (user_text or "").strip() or "(customer said nothing / speech was unclear)"
    return (
        "CONVERSATION CONTEXT:\n"
        f"{context_block}\n"
        "RETRIEVED PRODUCTS:\n"
        f"{products_block}\n"
        f"SALES NOTE: {play.note}\n"
        f"CUSTOMER SAID: {text}"
        f"{REPLY_TAIL}"
    )


def build_messages(
    user_text: str,
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
    settings: LLMSettings | None = None,
    include_few_shot: bool = True,
    play: Play | None = None,
    examples: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build the complete chat message list for the LLM."""
    settings = settings or LLMSettings()
    if play is None:
        play = analyse_turn(user_text, conversation_context, retrieved_products)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if include_few_shot:
        for example_input, example_output in (examples if examples is not None else FEW_SHOT_EXAMPLES):
            messages.append({"role": "user", "content": example_input})
            messages.append({"role": "assistant", "content": example_output})
    messages.append(
        {
            "role": "user",
            "content": build_user_message(user_text, conversation_context, retrieved_products, settings, play),
        }
    )
    return messages


def messages_as_text(messages: list[dict[str, str]]) -> str:
    """Debug helper."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


__all__ = [
    "ASSISTANT_NAME",
    "SYSTEM_PROMPT",
    "REPLY_TAIL",
    "FEW_SHOT_EXAMPLES",
    "FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE",
    "EXAMPLES_BY_VARIANT",
    "examples_for_variant",
    "EXAMPLE_CLARIFY",
    "EXAMPLE_RECOMMEND",
    "EXAMPLE_CHEAPER",
    "EXAMPLE_NO_CHEAPER",
    "EXAMPLE_UNAVAILABLE",
    "EXAMPLE_UNCLEAR",
    "format_inr",
    "format_product",
    "format_products",
    "format_context",
    "build_user_message",
    "build_messages",
    "messages_as_text",
]

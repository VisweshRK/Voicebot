"""Sales persona, system prompt, few-shot examples and prompt builders."""
from __future__ import annotations

import json

import pytest

from conftest import L1, RECOMMEND_CTX, RECOMMEND_PRODUCTS, RECOMMEND_TEXT, S1, S2, S3, S4

from llm_tts.config import LLMSettings
from llm_tts.guard import validate_reply
from llm_tts.prompt import (
    ASSISTANT_NAME,
    EXAMPLES_BY_VARIANT,
    EXAMPLE_CHEAPER,
    EXAMPLE_CLARIFY,
    EXAMPLE_NO_CHEAPER,
    EXAMPLE_RECOMMEND,
    EXAMPLE_UNAVAILABLE,
    EXAMPLE_UNCLEAR,
    FEW_SHOT_EXAMPLES,
    FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE,
    REPLY_TAIL,
    SYSTEM_PROMPT,
    build_messages,
    build_user_message,
    examples_for_variant,
    format_context,
    format_product,
    format_products,
    messages_as_text,
)
from llm_tts.sales_play import analyse_turn


# Demo products used by the few-shot examples (same values as prompt._DEMO_PRODUCTS_*).
D1 = {"id": "D1", "name": "Example Sofa A", "category": "sofa", "price": 18999, "colour": "grey",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}
D2 = {"id": "D2", "name": "Example Sofa B", "category": "sofa", "price": 24500, "colour": "charcoal",
      "material": "velvet", "seating_capacity": 3, "availability": "in stock"}
D3 = {"id": "D3", "name": "Example Sofa C", "category": "sofa", "price": 15499, "colour": "brown",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}


# ---------------------------------------------------------------------------
# System prompt content (the behavioural requirements from the roadmap)
# ---------------------------------------------------------------------------

def test_persona_and_name():
    assert ASSISTANT_NAME == "Anbu"
    assert "Anbu" in SYSTEM_PROMPT
    assert "furniture sales assistant" in SYSTEM_PROMPT.lower()


@pytest.mark.parametrize("phrase", [
    "Roman-script Tanglish",      # language + script
    'Call the customer "sir"',    # polite address
    "1 to 3 sentences",           # brevity
    "NEVER invent",               # no invented catalogue facts
    "Use ONLY product facts from RETRIEVED PRODUCTS and CONVERSATION CONTEXT",
    "SALES NOTE",                 # follows the per-turn play
    '{"assistant_text": "<Tanglish reply>", "needs_clarification": true or false}',
    "needs_clarification is true when",
])
def test_system_prompt_states_required_rules(phrase):
    assert phrase in SYSTEM_PROMPT


def test_system_prompt_forbids_tamil_script_markdown_and_example_leaks():
    for phrase in ("NEVER use Tamil script", "No emojis, no markdown", "Never mention example products"):
        assert phrase in SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------

def test_few_shot_variants_sizes_and_order():
    assert len(FEW_SHOT_EXAMPLES) == 5
    assert len(FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE) == 6
    assert FEW_SHOT_EXAMPLES[0] is EXAMPLE_CLARIFY
    assert FEW_SHOT_EXAMPLES[-1] is EXAMPLE_UNCLEAR  # safest style is the most recent anchor
    assert EXAMPLE_UNAVAILABLE in FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE
    assert EXAMPLE_UNAVAILABLE not in FEW_SHOT_EXAMPLES
    assert set(EXAMPLES_BY_VARIANT) == {"final", "with_unavailable"}
    assert examples_for_variant("final") == FEW_SHOT_EXAMPLES
    assert examples_for_variant("with_unavailable") == FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE
    assert examples_for_variant(None) == FEW_SHOT_EXAMPLES
    assert examples_for_variant("no-such-variant") == FEW_SHOT_EXAMPLES


@pytest.mark.parametrize("example", FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE,
                         ids=["clarify", "recommend", "cheaper", "unavailable", "no_cheaper", "unclear"])
def test_every_example_input_has_the_live_layout(example):
    user_msg, assistant_msg = example
    for marker in ("CONVERSATION CONTEXT:\n", "RETRIEVED PRODUCTS:\n", "SALES NOTE: ", "CUSTOMER SAID: "):
        assert marker in user_msg
    assert user_msg.endswith(REPLY_TAIL)
    assert user_msg.index("CONVERSATION CONTEXT:") < user_msg.index("RETRIEVED PRODUCTS:")
    assert user_msg.index("RETRIEVED PRODUCTS:") < user_msg.index("SALES NOTE: ")
    assert user_msg.index("SALES NOTE: ") < user_msg.index("CUSTOMER SAID: ")


@pytest.mark.parametrize("example", FEW_SHOT_EXAMPLES_WITH_UNAVAILABLE,
                         ids=["clarify", "recommend", "cheaper", "unavailable", "no_cheaper", "unclear"])
def test_every_example_answer_is_valid_contract_json(example):
    _, assistant_msg = example
    obj = json.loads(assistant_msg)
    assert set(obj) == {"assistant_text", "needs_clarification"}
    assert isinstance(obj["assistant_text"], str) and obj["assistant_text"]
    assert isinstance(obj["needs_clarification"], bool)
    assert "sir" in obj["assistant_text"].lower()
    # Pure JSON, no markdown fences or commentary around it.
    assert assistant_msg.strip().startswith("{") and assistant_msg.strip().endswith("}")
    assert "```" not in assistant_msg


def test_examples_are_consistent_with_play_and_guard():
    """Each demo answer must satisfy the guard for the play of its own demo input."""
    cases = [
        (EXAMPLE_CLARIFY, "Bro enakku oru nalla sofa venum. Budget 20k kulla irukanum.", {}, []),
        (EXAMPLE_RECOMMEND, "Three seater venum. Konjam modern-ah irukanum.",
         {"budget": 20000, "category": "sofa", "seating": 3, "style": "modern"}, [D1, D2]),
        (EXAMPLE_CHEAPER, "Idhu romba costly-ah irukku. Vera edhavadhu irukka?",
         {"budget": 20000, "category": "sofa", "seating": 3, "current_product": D1}, [D1, D3]),
        (EXAMPLE_NO_CHEAPER, "Idhu romba costly-ah irukku. Vera edhavadhu irukka?",
         {"category": "sofa", "current_product": D1}, [D1, D2]),
        (EXAMPLE_UNAVAILABLE, "Enakku oru L-shape corner sofa venum. Irukka?", {}, []),
        (EXAMPLE_UNCLEAR, "uhmm ... ka ... th ...", {}, []),
    ]
    expected_kinds = ["clarify", "recommend", "cheaper", "no_cheaper", "unavailable", "repeat"]
    for (example, text, ctx, products), kind in zip(cases, expected_kinds):
        play = analyse_turn(text, ctx, products)
        assert play.kind == kind
        reply = json.loads(example[1])
        result = validate_reply(reply["assistant_text"], play, text, ctx, products)
        assert result.ok, f"{kind}: {result.issues} {result.details}"
        if play.needs_clarification is not None:
            assert reply["needs_clarification"] is play.needs_clarification


# ---------------------------------------------------------------------------
# format_product / format_products
# ---------------------------------------------------------------------------

def test_format_product_renders_compact_single_line():
    line = format_product(S1, 1)
    assert line == (
        "1. id: S1 | name: Metro Modern 3-Seater Sofa | category: sofa | price: 18,999 rupees | "
        "colour: grey | material: fabric | seating: 3-seater | stock: in stock"
    )


def test_format_product_accepts_field_aliases():
    p = {"sku": "X9", "title": "Alias Sofa", "type": "sofa", "price_inr": "12,345", "color": "blue",
         "seats": "2", "available": False}
    line = format_product(p, 3)
    assert line.startswith("3. id: X9 | name: Alias Sofa | category: sofa | price: 12,345 rupees")
    assert "colour: blue" in line
    assert "seating: 2-seater" in line
    assert "stock: out of stock" in line


def test_format_product_skips_website_only_fields_and_keeps_extra_scalars():
    p = {"id": "W1", "name": "Aero Wardrobe", "price": 16999, "image_url": "/img/w1.jpg",
         "url": "https://shop/w1", "tags": ["new"], "warranty": "1 year", "rating": 4.5}
    line = format_product(p, 1)
    assert "image_url" not in line and "/img/w1.jpg" not in line and "https://" not in line
    assert "tags" not in line
    assert "warranty: 1 year" in line
    assert "rating: 4.5" in line


def test_format_product_truncates_long_descriptions():
    p = {"id": "D", "name": "Long Desc Sofa", "description": "word " * 100}
    line = format_product(p, 1, max_description_chars=40)
    desc_part = line.split("description: ", 1)[1]
    assert desc_part.endswith("…")
    assert len(desc_part) <= 40


def test_format_product_edge_inputs():
    assert format_product(None, 1) is None
    assert format_product("", 1) is None
    assert format_product("S1 (as referenced by RAG)", 1) == "1. product reference: S1 (as referenced by RAG)"
    assert format_product({}, 1) is None
    assert format_product({"name": "Only Name"}, 2) == "2. name: Only Name"


def test_format_products_none_empty_and_limit():
    assert format_products([]) == "(none)"
    assert format_products(None) == "(none)"  # type: ignore[arg-type]
    assert format_products([None, {}]) == "(none)"
    text = format_products([S1, S2, S3, S4, L1], max_products=3)
    lines = text.splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("1. id: S1") and lines[2].startswith("3. id: S3")
    assert lines[3] == "(+2 more products not shown)"


# ---------------------------------------------------------------------------
# format_context
# ---------------------------------------------------------------------------

def test_format_context_empty():
    assert format_context(None) == "(none)"
    assert format_context({}) == "(none)"
    assert format_context({"session_id": "abc", "timestamp": "now"}) == "(none)"


def test_format_context_preferences_order_and_rendering():
    ctx = RECOMMEND_CTX  # category sofa, budget 20000, seating 3, style modern
    text = format_context(ctx)
    assert text.splitlines() == [
        "- Budget: 20,000 rupees",
        "- Category: sofa",
        "- Seating: 3",
        "- Style: modern",
    ]


def test_format_context_current_previous_and_history():
    ctx = {
        "current_product": S1,
        "previous_products": [S1, S2],
        "history": [
            {"role": "user", "content": "Oru sofa venum"},
            {"role": "assistant", "assistant_text": "Sure sir! Enna budget?"},
            "plain history line",
            {"role": "tool", "content": "ignored?"},
        ],
        "max_budget": 30000,
        "preferred_colour": "grey",
    }
    text = format_context(ctx, max_history=2)
    lines = text.splitlines()
    assert "- Budget: 30,000 rupees" in lines
    assert "- Colour: grey" in lines
    assert "- Current product being discussed: Metro Modern 3-Seater Sofa (id: S1, price: 18,999 rupees, colour: grey, seating: 3-seater)" in lines
    prev_line = next(ln for ln in lines if ln.startswith("- Products discussed earlier: "))
    assert "Metro Modern 3-Seater Sofa (id: S1, price: 18,999 rupees, colour: grey, seating: 3-seater)" in prev_line
    assert "Urban Charcoal 3-Seater Sofa (id: S2, price: 24,500 rupees, colour: charcoal, seating: 3-seater)" in prev_line
    assert "- Recent conversation:" in lines
    recent = [ln.strip() for ln in lines[lines.index("- Recent conversation:") + 1:]]
    assert recent == ["Assistant: Sure sir! Enna budget?", "plain history line"]  # last 2 only


def test_format_context_extra_notes_and_skip_keys():
    ctx = {"budget": 15000, "session_id": "s-1", "customer_name": "Ravi", "notes": "wants delivery tomorrow"}
    text = format_context(ctx)
    assert "- Budget: 15,000 rupees" in text
    assert "session_id" not in text
    assert "- Other session notes: " in text
    assert "customer_name: Ravi" in text and "notes: wants delivery tomorrow" in text


def test_format_context_accepts_seating_capacity_and_recommended_products():
    text = format_context({"seating_capacity": "3", "recommended_products": {"name": "Willow Queen Bed", "price": 28999}})
    assert "- Seating: 3" in text
    assert "- Products discussed earlier: Willow Queen Bed (price: 28,999 rupees)" in text


# ---------------------------------------------------------------------------
# build_user_message / build_messages
# ---------------------------------------------------------------------------

def test_build_user_message_layout_for_a_real_turn():
    msg = build_user_message(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert msg.startswith("CONVERSATION CONTEXT:\n- Budget: 20,000 rupees\n- Category: sofa\n- Seating: 3\n- Style: modern\n")
    assert "\nRETRIEVED PRODUCTS:\n1. id: S1 | name: Metro Modern 3-Seater Sofa" in msg
    assert "\nSALES NOTE: Recommend Metro Modern 3-Seater Sofa (grey colour, fabric), price 18,999 rupees." in msg
    assert "\nCUSTOMER SAID: Konjam modern-ah irukanum" in msg
    assert msg.endswith(REPLY_TAIL)


def test_build_user_message_uses_none_blocks_and_empty_speech_placeholder():
    msg = build_user_message("", {}, [])
    assert "CONVERSATION CONTEXT:\n(none)\nRETRIEVED PRODUCTS:\n(none)\n" in msg
    assert "SALES NOTE: The customer's speech is unclear" in msg
    assert "CUSTOMER SAID: (customer said nothing / speech was unclear)" in msg


def test_build_user_message_respects_product_and_history_budgets():
    settings = LLMSettings(max_products=2, max_history=1)
    products = [S1, S2, S3, S4, L1]
    ctx = {"history": [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}]}
    msg = build_user_message("Three seater venum", ctx, products, settings=settings)
    assert msg.count("\n1. id:") == 1 and "id: S1" in msg and "id: S2" in msg
    assert "id: S3" not in msg
    assert "(+3 more products not shown)" in msg
    assert "first" not in msg and "second" in msg


def test_build_messages_structure():
    msgs = build_messages(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert len(msgs) == 1 + 2 * len(FEW_SHOT_EXAMPLES) + 1
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    for i, (user_ex, assistant_ex) in enumerate(FEW_SHOT_EXAMPLES, start=1):
        assert msgs[2 * i - 1] == {"role": "user", "content": user_ex}
        assert msgs[2 * i] == {"role": "assistant", "content": assistant_ex}
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"] == build_user_message(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert all(set(m) == {"role", "content"} for m in msgs)


def test_build_messages_without_few_shot_and_with_custom_examples():
    two = build_messages("Vanakkam", {}, [], include_few_shot=False)
    assert [m["role"] for m in two] == ["system", "user"]
    custom = build_messages("Vanakkam", {}, [], examples=[("in", "out")])
    assert [m["role"] for m in custom] == ["system", "user", "assistant", "user"]
    assert custom[1]["content"] == "in" and custom[2]["content"] == "out"


def test_build_messages_uses_prompt_variant_examples():
    settings = LLMSettings(prompt_variant="with_unavailable")
    msgs = build_messages("Vanakkam", {}, [], settings=settings,
                          examples=examples_for_variant(settings.prompt_variant))
    assert len(msgs) == 1 + 2 * 6 + 1
    assert any("L-shape corner sofa" in m["content"] for m in msgs)


def test_messages_as_text_is_debuggable():
    msgs = build_messages("Vanakkam", {}, [], include_few_shot=False)
    text = messages_as_text(msgs)
    assert "[system]" in text and "[user]" in text and SYSTEM_PROMPT in text

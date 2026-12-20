"""Signal parsers and the deterministic rule-based Tanglish responder."""
from __future__ import annotations

import pytest

from conftest import L1, RECOMMEND_CTX, RECOMMEND_PRODUCTS, RECOMMEND_TEXT, S1, S2, S3, S4

from llm_tts.fallback import (
    is_unclear,
    parse_budget,
    parse_category,
    parse_colours,
    parse_seating,
    parse_styles,
    rule_based_reply,
)
from llm_tts.schema import LLMReply


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("20k kulla irukanum", 20000),
    ("12k kulla three seater sofa venum", 12000),
    ("Budget 25,000 within", 25000),
    ("budget 25000", 25000),
    ("1.5 lakh", 150000),
    ("2 lakh budget", 200000),
    ("₹18,999", 18999),
    ("Rs. 30,000 only", 30000),
    ("under 15000", 15000),
    ("20,000-kulla", 20000),
    ("Oru sofa venum", None),
    ("Three seater venum", None),
    ("", None),
])
def test_parse_budget(text, expected):
    assert parse_budget(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Three seater venum", 3),          # regression: space-separated word number
    ("three-seater sofa", 3),
    ("3 seater", 3),
    ("2-seater", 2),
    ("six seater dining table venum", 6),
    ("rendu seater", 2),
    ("Oru sofa venum", None),
    ("seater venum", None),
    ("", None),
])
def test_parse_seating(text, expected):
    assert parse_seating(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Oru sofa venum", "sofa"),
    ("couch venum", "sofa"),
    ("dining table venum", "dining table"),
    ("coffee table venum", "coffee table"),
    ("cot venum", "bed"),
    ("double bed venum", "bed"),
    ("wardrobe venum", "wardrobe"),
    ("recliner venum", "recliner"),
    ("car venum", None),
    ("", None),
])
def test_parse_category(text, expected):
    assert parse_category(text) == expected


def test_parse_colours_and_normalisation():
    assert parse_colours("blue sofa venum") == ["blue"]
    assert parse_colours("gray or grey?") == ["grey"]
    assert parse_colours("red and blue") == ["red", "blue"]
    assert parse_colours("Oru sofa venum") == []


def test_parse_styles():
    assert parse_styles("Konjam modern-ah irukanum") == ["modern"]
    assert parse_styles("contemporary style") == ["modern"]
    assert parse_styles("wooden dining table") == ["wooden"]
    assert parse_styles("Oru sofa venum") == []


@pytest.mark.parametrize("text,expected", [
    ("", True),
    ("   ", True),
    ("...", True),
    ("uhmm ... ka ... th ...", True),
    ("hmm", True),
    ("a", True),
    ("uh uh", True),
    ("Oru sofa venum", False),
    ("Vanakkam", False),
    ("k", True),
])
def test_is_unclear(text, expected):
    assert is_unclear(text) is expected


# ---------------------------------------------------------------------------
# rule_based_reply - the safety net must always produce a grounded, useful reply
# ---------------------------------------------------------------------------

def test_rule_reply_unclear_asks_to_repeat():
    reply = rule_based_reply("uhmm ... ka ... th ...", {}, [])
    assert isinstance(reply, LLMReply)
    assert reply.needs_clarification is True
    assert "puriyala" in reply.assistant_text.lower()
    assert reply.assistant_text.endswith("?")


def test_rule_reply_too_costly_offers_strictly_cheaper():
    reply = rule_based_reply("Idhu romba costly-ah irukku. Vera edhavadhu irukka?",
                             {"category": "sofa", "current_product": S1}, [S1, S2, S3, S4])
    assert reply.needs_clarification is False
    assert "Cozy Nest 3-Seater Sofa" in reply.assistant_text
    assert "15,499" in reply.assistant_text
    assert "Urban Charcoal" not in reply.assistant_text
    assert "24,500" not in reply.assistant_text


def test_rule_reply_too_costly_without_cheaper_is_honest():
    reply = rule_based_reply("Idhu romba costly-ah irukku.", {"current_product": S3}, [S3, S1])
    assert reply.needs_clarification is True
    low = reply.assistant_text.lower()
    assert "illa" in low
    assert reply.assistant_text.endswith("?")


def test_rule_reply_another_colour_uses_different_colour_only():
    reply = rule_based_reply("Idhu grey-la dhaan irukka? Vera colour la irukka?",
                             {"current_product": S1}, [S1, S4, S2])
    assert reply.needs_clarification is False
    assert "Ocean Blue 3-Seater Sofa" in reply.assistant_text
    assert "19,999" in reply.assistant_text
    assert "Metro Modern" not in reply.assistant_text


def test_rule_reply_larger_offers_bigger_option():
    reply = rule_based_reply("Idha vida perusa edhavadhu irukka?", {"current_product": L1}, [L1, S1, S2])
    assert reply.needs_clarification is False
    assert "Urban Charcoal 3-Seater Sofa" in reply.assistant_text  # biggest by (seats, price)
    assert "24,500" in reply.assistant_text
    assert "Snug" not in reply.assistant_text


def test_rule_reply_recall_uses_previously_shown_product():
    ctx = {"current_product": S2, "previous_products": [S1, S2]}
    reply = rule_based_reply("Adhu venam, munnadi kaamicha model nalla irundhuchu.", ctx, [])
    assert reply.needs_clarification is False
    assert "Metro Modern 3-Seater Sofa" in reply.assistant_text
    assert "18,999" in reply.assistant_text


def test_rule_reply_recommends_best_grounded_match():
    reply = rule_based_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert reply.needs_clarification is False
    assert "Metro Modern 3-Seater Sofa" in reply.assistant_text
    assert "18,999" in reply.assistant_text
    assert reply.assistant_text.startswith("Sure sir!")


def test_rule_reply_greeting():
    reply = rule_based_reply("Vanakkam", {}, [])
    assert reply.needs_clarification is True
    assert "Vanakkam sir!" in reply.assistant_text
    assert "Anbu" in reply.assistant_text
    assert "furniture" in reply.assistant_text.lower()
    assert reply.assistant_text.endswith("?")


def test_rule_reply_unavailable_product_is_honest_and_invents_nothing():
    reply = rule_based_reply("Enakku oru king size water bed venum. Irukka?", {}, [])
    assert reply.needs_clarification is True
    low = reply.assistant_text.lower()
    assert "sorry" in low and "illa" in low
    assert "?" in reply.assistant_text
    assert not any(ch.isdigit() for ch in reply.assistant_text)  # no invented price


def test_rule_reply_vague_request_asks_for_requirements():
    reply = rule_based_reply("Oru sofa venum", {}, [])
    assert reply.needs_clarification is True
    low = reply.assistant_text.lower()
    assert "sofa" in low
    assert ("budget" in low or "seat" in low) and reply.assistant_text.endswith("?")


def test_rule_reply_budget_only_asks_which_furniture():
    reply = rule_based_reply("20k kulla irukanum", {}, [])
    assert reply.needs_clarification is True
    assert "20,000" in reply.assistant_text
    assert "sofa" in reply.assistant_text.lower()


def test_rule_reply_over_budget_is_honest():
    reply = rule_based_reply("12k kulla three seater sofa venum", {"category": "sofa", "seating": 3},
                             [S3, S1, S4])
    assert reply.needs_clarification is True
    assert "Cozy Nest 3-Seater Sofa" in reply.assistant_text
    assert "15,499" in reply.assistant_text
    assert reply.assistant_text.endswith("?")


def test_rule_reply_accepts_context_current_product_id():
    ctx = {"current_product_id": "S1"}
    reply = rule_based_reply("Vera colour la irukka?", ctx, [S1, S4])
    assert "Ocean Blue 3-Seater Sofa" in reply.assistant_text

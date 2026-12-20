"""Grounding guard: validates generated replies against the turn's Play + facts."""
from __future__ import annotations

from conftest import (
    L1,
    NO_PRODUCTS_OK,
    NO_PRODUCTS_PARROT,
    NO_PRODUCTS_TEXT,
    RECOMMEND_CTX,
    RECOMMEND_PRODUCTS,
    RECOMMEND_TEXT,
    RECOMMEND_TEXT_BAD,
    RECOMMEND_TEXT_OK,
    S1,
    S2,
    S3,
    S4,
)

from llm_tts.guard import (
    GuardResult,
    _has_honest_refusal,
    correction_message,
    mentioned_products,
    mentions_product,
    name_variants,
    tanglish_marker_count,
    validate_reply,
)
from llm_tts.sales_play import Play, analyse_turn

METRO = "Metro Modern 3-Seater Sofa"
URBAN = "Urban Charcoal 3-Seater Sofa"
COZY = "Cozy Nest 3-Seater Sofa"
OCEAN = "Ocean Blue 3-Seater Sofa"

T1 = {"id": "T1", "name": "Sheesham Wood 6-Seater Dining Table", "category": "dining table", "price": 32999,
      "colour": "brown", "material": "sheesham wood", "seating_capacity": 6, "availability": "in stock"}
T2 = {"id": "T2", "name": "Compact 4-Seater Dining Table", "category": "dining table", "price": 22499,
      "colour": "walnut", "material": "engineered wood", "seating_capacity": 4, "availability": "in stock"}


def _recommend_play() -> Play:
    return analyse_turn(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)


def _issues(text: str, play: Play, user_text: str = "", ctx=None, products=None) -> list[str]:
    return validate_reply(text, play, user_text, ctx or {}, products or []).issues


# ---------------------------------------------------------------------------
# Product-name matching helpers
# ---------------------------------------------------------------------------

def test_name_variants():
    assert name_variants(METRO) == {"metro modern 3 seater sofa", "metro modern", "metro modern 3", "metro"}
    assert name_variants("") == set()
    # reserved generic first words are never a short form on their own
    compact = name_variants("Compact 4-Seater Dining Table")
    assert "compact" not in compact
    assert {"compact 4 seater dining table", "compact 4", "compact 4 seater"} == compact
    assert "snug" in name_variants("Snug 2-Seater Loveseat")


def test_mentions_product_full_and_short_forms():
    assert mentions_product("Puriyudhu sir! Metro Modern 3-Seater Sofa nalla irukku.", METRO)
    assert mentions_product("Metro Modern option irukku", METRO)
    assert mentions_product("Metro-va? Adhu nalla irukku.", METRO)
    assert not mentions_product("Urban sofa irukku", METRO)
    assert not mentions_product("Idhu oru sofa", METRO)
    assert not mentions_product("anything", "")
    assert not mentions_product("Compact sofa irukku", "Compact 4-Seater Dining Table")


def test_mentioned_products_preserves_order_and_dedupes():
    text = "Cozy Nest 3-Seater Sofa and Metro Modern 3-Seater Sofa and Metro irukku."
    assert mentioned_products(text, [METRO, OCEAN, COZY, METRO]) == [METRO, COZY]


def test_tanglish_marker_count():
    assert tanglish_marker_count("Sure sir! The sofa costs 18,999 rupees.") == 0
    assert tanglish_marker_count("Puriyudhu sir! Idhu nalla irukku.") == 4  # puriyudhu, idhu, nalla, irukku
    assert tanglish_marker_count("") == 0


def test_honest_refusal_ignores_or_illa_follow_ups():
    assert _has_honest_refusal(NO_PRODUCTS_OK.lower()) is True
    assert _has_honest_refusal(NO_PRODUCTS_PARROT.lower()) is False
    assert _has_honest_refusal("illa paakalama?") is False
    assert _has_honest_refusal("illa vera category la paakalama?") is False
    assert _has_honest_refusal("idha vida cheap-ah vera option illa. budget konjam kooda pannalama?") is True
    assert _has_honest_refusal("sorry sir, andha sofa ippo available illa. vera category illa budget la paakalama?") is True


# ---------------------------------------------------------------------------
# validate_reply - accepted replies
# ---------------------------------------------------------------------------

def test_accepts_grounded_recommendation():
    res = validate_reply(RECOMMEND_TEXT_OK, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.ok is True and bool(res) is True
    assert res.issues == []


def test_accepts_honest_unavailable_reply():
    play = analyse_turn(NO_PRODUCTS_TEXT, {}, [])
    assert play.kind == "unavailable"
    res = validate_reply(NO_PRODUCTS_OK, play, NO_PRODUCTS_TEXT, {}, [])
    assert res.ok, res.issues


def test_accepts_numbers_that_come_from_context_or_user_text():
    text = "Puriyudhu sir! 20,000 budget-kulla Metro Modern 3-Seater Sofa price 18,999 rupees irukku. Suit aaguma?"
    res = validate_reply(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.ok, res.issues


def test_accepts_valid_greeting_with_offer():
    play = analyse_turn("Vanakkam", {}, [])
    text = "Vanakkam sir! Naan Anbu, furniture sales assistant. Ungalukku enna furniture venum?"
    res = validate_reply(text, play, "Vanakkam", {}, [])
    assert res.ok, res.issues


def test_accepts_honest_no_cheaper_reply_with_negated_cheap_word():
    play = analyse_turn("Idhu romba costly-ah irukku. Vera edhavadhu irukka?", {"current_product": S3}, [S3, S1, S2])
    assert play.kind == "no_cheaper"
    text = "Idha vida cheap-ah Metro Modern 3-Seater Sofa illa sir. Budget konjam kooda pannalama?"
    res = validate_reply(text, play, "Idhu romba costly", {"current_product": S3}, [S3, S1, S2])
    assert res.ok, res.issues


# ---------------------------------------------------------------------------
# validate_reply - rejected replies
# ---------------------------------------------------------------------------

def test_rejects_empty_and_punctuation_only():
    play = _recommend_play()
    assert _issues("", play) == ["empty"]
    assert _issues("   ...", play) == ["empty"]
    assert _issues("a", play) == ["empty"]


def test_rejects_tamil_script():
    text = "இது நல்லா இருக்கு sir! Metro Modern 3-Seater Sofa price 18,999 rupees."
    issues = _issues(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert "tamil_script" in issues


def test_rejects_too_long_reply():
    text = " ".join(["idhu", "nalla", "irukku"] * 26) + "?"
    issues = _issues(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert "too_long" in issues


def test_rejects_markdown_table_and_prompt_leaks():
    play = analyse_turn("Vanakkam", {}, [])
    for leak in ("As per the SALES NOTE, sofa venum?", "```json\n{}\n```", "Example Sofa A is best?"):
        assert "leak" in _issues("Vanakkam sir! " + leak, play, "Vanakkam", {}, [])


def test_rejects_plain_english_reply():
    text = "Sure sir! The Metro Modern 3-Seater Sofa costs 18,999 rupees. Shall I show it to you?"
    issues = _issues(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert "not_tanglish" in issues


def test_rejects_invented_price_and_missing_required_price():
    res = validate_reply(RECOMMEND_TEXT_BAD, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.ok is False
    assert res.issues == ["invented_number", "missing_price"]
    assert res.details["numbers"] == ["17,499"]
    assert res.details["expected_price"] == 18999


def test_rejects_missing_required_product():
    text = "Puriyudhu sir! Idha ungalukku suit aaguma? Price 18,999 rupees."
    res = validate_reply(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.issues == ["missing_product"]
    assert res.details["expected_products"] == [METRO]


def test_rejects_missing_exact_price():
    text = "Puriyudhu sir! Metro Modern 3-Seater Sofa ungalukku suit aaguma?"
    res = validate_reply(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.issues == ["missing_price"]
    assert res.details["expected_price"] == 18999


def test_rejects_comparison_that_mentions_only_one_product():
    play = analyse_turn("Compare pannunga dining table", {"category": "dining table"}, [T2, T1])
    text = "Sir, Compact 4-Seater Dining Table price 22,499 rupees nalla irukku. Edhu venum?"
    res = validate_reply(text, play, "Compare pannunga dining table", {"category": "dining table"}, [T2, T1])
    assert res.issues == ["too_few_products"]
    assert res.details["product_mentions"] == 1 and res.details["min_product_mentions"] == 2


def test_rejects_parroted_customer_line_as_refusal():
    play = analyse_turn(NO_PRODUCTS_TEXT, {}, [])
    res = validate_reply(NO_PRODUCTS_PARROT, play, NO_PRODUCTS_TEXT, {}, [])
    assert res.issues == ["missing_refusal"]


def test_or_illa_follow_up_alone_is_not_a_refusal():
    play = analyse_turn("Idhu romba costly-ah irukku. Vera edhavadhu irukka?", {"current_product": S3}, [S3, S1, S2])
    text = "Puriyudhu sir! Idha vida cheap-ah vera option illa paakalama?"
    res = validate_reply(text, play, "Idhu romba costly", {"current_product": S3}, [S3, S1, S2])
    assert res.issues == ["missing_refusal"]


def test_rejects_clarification_without_a_question_mark():
    play = analyse_turn("Oru sofa venum", {}, [])
    text = "Sure sir, ungalukku sofa options irukku."
    res = validate_reply(text, play, "Oru sofa venum", {}, [])
    assert res.issues == ["missing_question"]


def test_rejects_greeting_without_concrete_offer():
    play = analyse_turn("Vanakkam", {}, [])
    for text in ("Vanakkam sir! Kudhu kudhu venuma?", "Vanakkam sir! Ungalukku enna venum?"):
        res = validate_reply(text, play, "Vanakkam", {}, [])
        assert res.issues == ["missing_greeting_offer"], text


def test_rejects_costlier_product_presented_as_cheaper():
    ctx = {"current_product": S3}
    play = analyse_turn("Idhu romba costly-ah irukku. Vera edhavadhu irukka?", ctx, [S3, S1, S2])
    text = "Puriyudhu sir! Idha vida cheap-ah Metro Modern 3-Seater Sofa irukku, price 18,999 rupees. Paakalama?"
    res = validate_reply(text, play, "Idhu romba costly", ctx, [S3, S1, S2])
    assert "forbidden_cheaper" in res.issues
    assert res.details["forbidden_products"] == [METRO]
    assert "missing_refusal" in res.issues


def test_multiple_issues_are_reported_together():
    text = "Sure sir! The Metro Modern 3-Seater Sofa costs 17,499 rupees."
    res = validate_reply(text, _recommend_play(), RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert set(res.issues) >= {"not_tanglish", "invented_number", "missing_price"}
    assert bool(res) is False


# ---------------------------------------------------------------------------
# Corrective retry message
# ---------------------------------------------------------------------------

def test_correction_message_explains_each_issue():
    play = _recommend_play()

    def msg(issue: str, details: dict | None = None) -> str:
        return correction_message(play, GuardResult(False, [issue], details or {}))

    assert msg("empty").startswith("CORRECTION: your previous reply was rejected")
    assert "Do NOT use Tamil script" in msg("tamil_script")
    assert "1 to 3 short sentences" in msg("too_long")
    assert "Never mention example products" in msg("leak")
    assert "Do not reply in plain English" in msg("not_tanglish")
    m = msg("invented_number", {"numbers": ["17,499"]})
    assert "17,499" in m and "RETRIEVED PRODUCTS" in m
    assert METRO in msg("missing_product", {"expected_products": [METRO]})
    assert "at least 2 different products" in msg("too_few_products", {"min_product_mentions": 2})
    m = msg("missing_price", {"expected_price": 18999})
    assert "18,999 rupees" in m
    assert "honestly say it is not available" in msg("missing_refusal")
    m = msg("forbidden_cheaper", {"forbidden_products": [METRO, URBAN]})
    assert "Do NOT present Metro Modern 3-Seater Sofa, Urban Charcoal 3-Seater Sofa" in m
    assert "clarifying question" in msg("missing_question")
    assert "Greet the customer as Anbu" in msg("missing_greeting_offer")
    for issue in ("empty", "not_tanglish", "missing_price", "missing_question"):
        assert msg(issue).endswith("Rewrite the reply correctly following the SALES NOTE. Return ONLY the JSON object.")

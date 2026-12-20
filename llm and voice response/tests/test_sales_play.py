"""Deterministic per-turn sales reasoning (analyse_turn -> Play)."""
from __future__ import annotations

import pytest

from conftest import L1, RECOMMEND_CTX, RECOMMEND_PRODUCTS, RECOMMEND_TEXT, S1, S2, S3, S4

from llm_tts.sales_play import Play, analyse_turn

T1 = {"id": "T1", "name": "Sheesham Wood 6-Seater Dining Table", "category": "dining table", "price": 32999,
      "colour": "brown", "material": "sheesham wood", "seating_capacity": 6, "availability": "in stock"}
T2 = {"id": "T2", "name": "Compact 4-Seater Dining Table", "category": "dining table", "price": 22499,
      "colour": "walnut", "material": "engineered wood", "seating_capacity": 4, "availability": "in stock"}

METRO = "Metro Modern 3-Seater Sofa"
URBAN = "Urban Charcoal 3-Seater Sofa"
COZY = "Cozy Nest 3-Seater Sofa"
OCEAN = "Ocean Blue 3-Seater Sofa"
GRAND = "Grand Family 3-Seater Sofa"
SNUG = "Snug 2-Seater Loveseat"
SHEESHAM = "Sheesham Wood 6-Seater Dining Table"
COMPACT = "Compact 4-Seater Dining Table"


# ---------------------------------------------------------------------------
# repeat (unclear / empty speech)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["", "   ", "uhmm ... ka ... th ...", "hmm", "speech was unclear (low confidence)"])
def test_unclear_or_empty_speech_is_repeat(text):
    play = analyse_turn(text, {}, [])
    assert play.kind == "repeat"
    assert play.is_repeat is True
    assert play.needs_clarification is True
    assert "say it again" in play.note.lower() or "unclear" in play.note.lower()


# ---------------------------------------------------------------------------
# recall
# ---------------------------------------------------------------------------

def test_recall_picks_earlier_product_not_current_one():
    ctx = {"category": "sofa", "current_product": S2, "previous_products": [S1, S2]}
    play = analyse_turn("Adhu venam, munnadi kaamicha model nalla irundhuchu.", ctx, [])
    assert play.kind == "recall"
    assert play.needs_clarification is False
    assert play.must_mention == [METRO]
    assert "18,999" in play.note and METRO in play.note
    assert set(play.allowed_products) == {METRO, URBAN}
    assert play.require_refusal is False


def test_recall_skips_current_product_when_it_is_first_in_history():
    ctx = {"current_product": S2, "previous_products": [S2, S1]}
    play = analyse_turn("Adhu venam, munnadi kaamicha model nalla irundhuchu.", ctx, [])
    assert play.kind == "recall"
    assert play.must_mention == [METRO]


def test_recall_falls_back_to_retrieved_products():
    play = analyse_turn("Adhu venam, munnadi kaamicha model nalla irundhuchu.", {}, [S3])
    assert play.kind == "recall"
    assert play.must_mention == [COZY]
    assert play.needs_clarification is False


def test_recall_without_any_product_asks_which_model():
    play = analyse_turn("Adhu venam, munnadi kaamicha model nalla irundhuchu.", {}, [])
    assert play.kind == "recall_none"
    assert play.needs_clarification is True
    assert play.must_mention == []
    assert play.require_refusal is False


# ---------------------------------------------------------------------------
# another colour
# ---------------------------------------------------------------------------

def test_colour_change_offers_first_two_other_colours_and_requires_price():
    ctx = {"category": "sofa", "current_product": S1, "shown_products": [S1]}
    play = analyse_turn("Idhu grey-la dhaan irukka? Vera colour la irukka?", ctx, [S1, S4, S2])
    assert play.kind == "colour"
    assert play.needs_clarification is False
    assert play.must_mention == [OCEAN, URBAN]
    assert play.require_price == 19999
    assert "exact price of the first one" in play.note
    assert set(play.allowed_products) == {METRO, OCEAN, URBAN}


def test_colour_change_with_only_same_colour_is_honest_refusal():
    play = analyse_turn("Vera colour la irukka?", {"current_product": S1}, [S1])
    assert play.kind == "colour_none"
    assert play.needs_clarification is True
    assert play.require_refusal is True
    assert "no other colour" in play.note


def test_colour_change_without_products_asks_clarifying_question():
    play = analyse_turn("Vera colour la irukka?", {}, [])
    assert play.kind == "colour_clarify"
    assert play.needs_clarification is True
    assert play.must_mention == []


# ---------------------------------------------------------------------------
# too costly -> cheaper / no cheaper
# ---------------------------------------------------------------------------

def test_too_costly_offers_only_strictly_cheaper_products():
    ctx = {"category": "sofa", "seating": 3, "budget": 20000, "current_product": S1}
    play = analyse_turn("Idhu romba costly-ah irukku. Vera edhavadhu irukka?", ctx, [S4, S3, S2, S1])
    assert play.kind == "cheaper"
    assert play.needs_clarification is False
    assert play.must_mention == [COZY]        # only S3 is < 18,999
    assert play.require_price == 15499
    assert play.forbidden_cheaper == []
    assert "15,499" in play.note and "24,500" not in play.note and "19,999" not in play.note


def test_too_costly_without_current_product_uses_first_retrieved_as_reference():
    play = analyse_turn("Idhu romba costly", {}, [S1, S3, S2])
    assert play.kind == "cheaper"
    assert play.must_mention == [COZY]
    assert play.require_price == 15499


def test_too_costly_when_nothing_is_cheaper_is_honest_refusal():
    ctx = {"category": "sofa", "current_product": S3}
    play = analyse_turn("Idhu romba costly-ah irukku. Vera edhavadhu irukka?", ctx, [S3, S1, S2])
    assert play.kind == "no_cheaper"
    assert play.needs_clarification is True
    assert play.require_refusal is True
    assert set(play.forbidden_cheaper) == {COZY, METRO, URBAN}
    assert "NO product" in play.note and "15,499" in play.note


def test_too_costly_without_products_is_honest_and_asks_budget():
    play = analyse_turn("Idhu romba costly", {}, [])
    assert play.kind == "no_cheaper"
    assert play.needs_clarification is True
    assert play.require_refusal is True
    assert play.forbidden_cheaper == []


# ---------------------------------------------------------------------------
# larger
# ---------------------------------------------------------------------------

def test_larger_offers_bigger_options_sorted_by_seats_then_price():
    ctx = {"category": "sofa", "current_product": L1}
    play = analyse_turn("Idha vida perusa edhavadhu irukka?", ctx, [L1, S3, S1, S2])
    assert play.kind == "larger"
    assert play.needs_clarification is False
    assert play.must_mention == [URBAN, METRO]   # (3 seats, 24,500) then (3 seats, 18,999)
    assert "Snug" in play.note
    assert "24,500" in play.note


def test_larger_when_current_is_already_largest_reports_largest():
    ctx = {"current_product": S2}
    play = analyse_turn("Idha vida perusa edhavadhu irukka?", ctx, [S2, S1])
    assert play.kind == "no_larger"
    assert play.needs_clarification is True
    assert play.require_refusal is True
    assert play.must_mention == [URBAN]


def test_larger_without_products_asks_size_question():
    play = analyse_turn("Idha vida perusa edhavadhu irukka?", {}, [])
    assert play.kind == "larger_clarify"
    assert play.needs_clarification is True


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def test_compare_two_products_requires_both_mentions():
    play = analyse_turn("Indha rendu dining table-um compare pannunga.", {"category": "dining table"}, [T2, T1])
    assert play.kind == "compare"
    assert play.needs_clarification is None   # the LLM decides (a comparison may or may not ask)
    assert play.min_product_mentions == 2
    assert set(play.allowed_products) == {COMPACT, SHEESHAM}
    assert "22,499" in play.note and "32,999" in play.note


def test_compare_with_fewer_than_two_products_asks_for_details():
    play = analyse_turn("Compare pannunga sofa", {}, [S1])
    assert play.kind == "compare_unavailable"
    assert play.needs_clarification is True


# ---------------------------------------------------------------------------
# products retrieved -> recommend / over budget
# ---------------------------------------------------------------------------

def test_recommend_picks_best_scoring_product_with_exact_price():
    play = analyse_turn(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert play.kind == "recommend"
    assert play.needs_clarification is False
    assert play.must_mention == [METRO]
    assert play.require_price == 18999
    assert set(play.allowed_products) == {METRO, OCEAN}
    assert "Recommend Metro Modern 3-Seater Sofa (grey colour, fabric), price 18,999 rupees." in play.note
    assert "It matches: within budget 20,000 rupees, 3-seater, sofa, modern." in play.note
    # Ocean Blue scores 12 vs Metro's 14, so the note focuses on the single best match.
    assert "You may also mention" not in play.note


def test_recommend_mentions_runner_up_only_when_scores_are_close():
    runner_up = dict(S4, name="Ocean Modern 3-Seater Sofa", price=19500)  # scores 14, same as S1
    play = analyse_turn(RECOMMEND_TEXT, RECOMMEND_CTX, [S1, runner_up])
    assert play.kind == "recommend"
    assert play.must_mention == [METRO]
    assert "You may also mention Ocean Modern 3-Seater Sofa" in play.note


def test_recommend_respects_seating_preference():
    play = analyse_turn("Three seater venum", {"category": "sofa", "budget": 20000}, [L1, S3, S1])
    assert play.kind == "recommend"
    assert play.must_mention == [COZY]        # 3-seater at 15,499 beats the 2-seater
    assert play.require_price == 15499


def test_over_budget_names_cheapest_and_asks_about_increasing_budget():
    play = analyse_turn("12k kulla three seater sofa venum", {"category": "sofa", "seating": 3}, [S3, S1, S4])
    assert play.kind == "over_budget"
    assert play.needs_clarification is True
    assert play.require_refusal is True
    assert play.must_mention == [COZY]
    assert play.require_price == 15499
    assert "budget is 12,000 rupees" in play.note
    assert "the cheapest is Cozy Nest 3-Seater Sofa" in play.note
    assert "budget can be increased" in play.note


# ---------------------------------------------------------------------------
# nothing retrieved -> greeting / unavailable / clarify
# ---------------------------------------------------------------------------

def test_greeting_when_only_a_greeting_was_said():
    play = analyse_turn("Vanakkam", {}, [])
    assert play.kind == "greeting"
    assert play.needs_clarification is True
    assert "Anbu" in play.note and "furniture" in play.note


def test_unavailable_specific_product_is_honest_refusal():
    play = analyse_turn("Enakku oru king size water bed venum. Irukka?", {}, [])
    assert play.kind == "unavailable"
    assert play.needs_clarification is True
    assert play.require_refusal is True
    assert play.must_mention == []
    assert "Do not name any product" in play.note


@pytest.mark.parametrize("text,ctx,note_bits", [
    ("Oru sofa venum", {}, ["wants a sofa", "2-seater, 3-seater, or L-shape sofa", "Do NOT mention or assume a budget"]),
    ("20k kulla irukanum", {}, ["has a budget of 20,000 rupees", "what kind of furniture they need"]),
    ("Three seater venum", {}, ["wants a 3-seater", "what kind of furniture they need"]),
    ("Konjam modern-ah irukanum", {}, ["wants a modern style", "what kind of furniture they need"]),
    ("Oru sofa venum", {"category": "sofa", "budget": 20000}, ["wants a sofa", "2-seater, 3-seater, or L-shape sofa"]),
])
def test_clarify_asks_about_the_missing_requirements(text, ctx, note_bits):
    play = analyse_turn(text, ctx, [])
    assert play.kind == "clarify"
    assert play.needs_clarification is True
    assert play.must_mention == [] and play.require_price is None
    assert "Do not name any product" in play.note
    for bit in note_bits:
        assert bit in play.note


def test_play_dataclass_defaults():
    play = Play("x", "note")
    assert play.needs_clarification is None
    assert play.must_mention == [] and play.allowed_products == [] and play.forbidden_cheaper == []
    assert play.require_refusal is False and play.min_product_mentions == 0 and play.require_price is None
    assert play.is_repeat is False

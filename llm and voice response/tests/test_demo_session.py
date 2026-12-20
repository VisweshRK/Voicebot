"""Demo stand-ins for Person 3: sample catalogue retrieval + conversation session."""
from __future__ import annotations

import json

import pytest

from llm_tts.demo_session import (
    SAMPLE_PRODUCTS_PATH,
    ConversationSession,
    SampleCatalogue,
    load_sample_products,
)

ALL_IDS = ["S1", "S2", "S3", "S4", "S5", "L1", "R1", "T1", "T2", "W1", "C1", "B1"]


def ids(products):
    return [p["id"] for p in products]


@pytest.fixture(scope="module")
def catalogue():
    return SampleCatalogue()


# ---------------------------------------------------------------------------
# Catalogue loading / access
# ---------------------------------------------------------------------------

def test_sample_catalogue_has_twelve_valid_products():
    products = load_sample_products()
    assert len(products) == 12
    assert [p["id"] for p in products] == ALL_IDS
    assert len(set(p["id"] for p in products)) == 12
    for p in products:
        assert p["name"] and p["category"] and isinstance(p["price"], int) and p["price"] > 0
        assert p["availability"] == "in stock"
        assert p["colour"] and p["material"] and p["description"]
        assert p["image_url"].startswith("/images/products/")
    assert SAMPLE_PRODUCTS_PATH.is_file()


def test_load_sample_products_custom_path_and_validation(tmp_path):
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps([{"id": "X1", "name": "Test Sofa", "price": 1000}, "not-a-dict"]), encoding="utf-8")
    assert load_sample_products(custom) == [{"id": "X1", "name": "Test Sofa", "price": 1000}]
    bad = tmp_path / "bad.json"
    bad.write_text('{"id": "X1"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON list"):
        load_sample_products(bad)


def test_catalogue_accessors_return_copies(catalogue):
    everything = catalogue.all()
    assert ids(everything) == ALL_IDS
    everything[0]["name"] = "MUTATED"
    everything.pop()
    assert catalogue.get("S1")["name"] == "Metro Modern 3-Seater Sofa"
    assert len(catalogue.all()) == 12

    s1 = catalogue.get("S1")
    s1["price"] = 1
    assert catalogue.get("S1")["price"] == 18999
    assert catalogue.get("nope") is None
    assert ids(catalogue.by_ids("S1", "T1", "nope")) == ["S1", "T1"]


def test_catalogue_respects_custom_product_list_and_stock():
    products = [
        {"id": "A", "name": "Modern Sofa A", "category": "sofa", "price": 10000, "colour": "grey",
         "seating_capacity": 3, "availability": "in stock"},
        {"id": "B", "name": "Modern Sofa B", "category": "sofa", "price": 12000, "colour": "blue",
         "seating_capacity": 3, "availability": "out of stock"},
    ]
    cat = SampleCatalogue(products)
    assert ids(cat.retrieve("Modern sofa venum", {}, limit=5)) == ["A"]


# ---------------------------------------------------------------------------
# Retrieval heuristic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,ctx", [
    ("Oru sofa venum", {}),                                   # too vague
    ("sofa venum", {"category": "sofa"}),                     # category only is still too vague
    ("uhmm ... ka ... th ...", {}),                           # unclear speech
    ("", {}),                                                 # empty
    ("Adhu venam, munnadi kaamicha model nalla irundhuchu", {"previous_products": [{"id": "S1"}]}),  # recall
    ("Enakku oru king size water bed venum", {}),             # variant not in catalogue
    ("Enakku oru L-shape corner sofa venum", {}),             # variant not in catalogue
    ("Vera colour la irukka?", {}),                           # colour change without a current product
    ("Idhu romba costly", {}),                                # cheaper without a current product
    ("Idha vida perusa edhavadhu?", {}),                      # larger without a current product
])
def test_retrieve_returns_nothing_for_vague_recall_or_missing(catalogue, text, ctx):
    assert catalogue.retrieve(text, ctx) == []


def test_retrieve_budget_only_with_category_context(catalogue):
    # Without seating capacity confirmed for a sofa, do not prematurely narrow to L1.
    assert catalogue.retrieve("20k kulla irukanum", {"category": "sofa"}) == []
    assert ids(catalogue.retrieve("20k kulla irukanum", {"category": "sofa", "seating_capacity": 3})) == ["S3", "S1", "S4"]


def test_retrieve_three_seater_within_budget(catalogue):
    got = catalogue.retrieve("Three seater venum", {"category": "sofa", "budget": 20000})
    assert ids(got) == ["S3", "S1", "S4"]
    assert all(p["seating_capacity"] == 3 and p["price"] <= 20000 for p in got)


def test_retrieve_modern_styles(catalogue):
    got = catalogue.retrieve("Konjam modern-ah irukanum", {"category": "sofa", "budget": 20000, "seating": 3})
    assert ids(got) == ["S1", "S4"]


def test_retrieve_another_colour_keeps_current_product_first(catalogue):
    got = catalogue.retrieve("Vera colour la irukka?", {"current_product": catalogue.get("S1")})
    assert ids(got) == ["S1", "S4", "S5", "S3", "S2"]
    assert [p["colour"] for p in got[1:]] == ["blue", "beige", "brown", "charcoal"]  # one per colour, closest price first


def test_retrieve_cheaper_lists_same_seating_sofas_by_price(catalogue):
    got = catalogue.retrieve("Idhu romba costly", {"current_product": catalogue.get("S1")})
    assert ids(got) == ["S3", "S1", "S4", "S5", "S2"]
    assert [p["price"] for p in got[:4]] == sorted(p["price"] for p in got[:4])


def test_retrieve_larger_returns_current_plus_bigger_sofas(catalogue):
    got = catalogue.retrieve("Idha vida perusa edhavadhu?", {"current_product": catalogue.get("L1")})
    assert ids(got) == ["L1", "S3", "S1", "S4", "S5"]


def test_retrieve_specific_variant_matches_product_text(catalogue):
    # "6 seater" is a seating hint; the 6-seater dining table is found via seating capacity.
    assert ids(catalogue.retrieve("6 seater dining table venum")) == ["T1"]
    # "queen size" / "storage" are variant hints matched against the catalogue text.
    got = catalogue.retrieve("Queen size bed venum")
    assert ids(got) == ["B1"]


def test_retrieve_dining_table_listing_and_compare(catalogue):
    assert catalogue.retrieve("Dining table venum") == []                           # too vague -> clarify
    assert ids(catalogue.retrieve("6 seater dining table venum")) == ["T1"]
    assert ids(catalogue.retrieve("Dining tables compare pannunga")) == ["T2", "T1"]  # two options, cheapest first
    assert ids(catalogue.retrieve("Compare pannunga dining table")) == ["T2", "T1"]


def test_retrieve_over_budget_returns_cheapest_candidates(catalogue):
    got = catalogue.retrieve("12k kulla three seater sofa venum", {"category": "sofa", "seating": 3})
    assert ids(got) == ["S3", "S1", "S4"]
    assert all(p["price"] > 12000 for p in got)


def test_retrieve_unknown_colour_or_style_relaxes_those_filters(catalogue):
    got = catalogue.retrieve("red colour sofa venum")
    assert ids(got) == ["L1", "S3", "S1", "S4", "S5"]  # no red sofa: keep category, fall back to all sofas
    blue = catalogue.retrieve("blue colour sofa venum")
    assert ids(blue) == ["S4"]
    recliner = catalogue.retrieve("recliner venum")
    assert ids(recliner) == ["R1"]


def test_retrieve_limit_is_respected(catalogue):
    assert ids(catalogue.retrieve("red colour sofa venum", limit=2)) == ["L1", "S3"]
    assert ids(catalogue.retrieve("red colour sofa venum", limit=1)) == ["L1"]
    assert ids(catalogue.retrieve("red colour sofa venum", limit=0)) == ["L1"]  # clamped to >= 1


def test_retrieve_accepts_current_product_id(catalogue):
    got = catalogue.retrieve("Vera colour la irukka?", {"current_product_id": "S1"})
    assert ids(got)[0] == "S1" and len(got) == 5


# ---------------------------------------------------------------------------
# ConversationSession
# ---------------------------------------------------------------------------

def test_session_absorbs_preferences_and_builds_context():
    s = ConversationSession()
    ctx, products = s.prepare("Oru sofa venum")
    assert ctx["customer_preferences"] == {
        "category": "sofa",
        "budget": None,
        "seating_capacity": None,
        "colour": None,
        "material": None,
        "style": None,
    }
    assert ctx["current_product"] is None and ctx["previous_products"] == []
    assert products == []

    ctx, products = s.prepare("20k kulla irukanum")
    assert ctx["customer_preferences"]["budget"] == 20000
    assert ctx["customer_preferences"]["category"] == "sofa"
    assert ctx["customer_preferences"]["seating_capacity"] is None
    assert products == []

    ctx, products = s.prepare("Three seater venum")
    assert ctx["customer_preferences"]["seating_capacity"] == 3
    assert ids(products) == ["S3", "S1", "S4"]

    ctx, products = s.prepare("Konjam modern-ah irukanum")
    assert ctx["customer_preferences"]["style"] == "modern"
    assert ids(products) == ["S1", "S4"]
    assert s.last_context == ctx and s.last_retrieved == products


def test_session_context_is_a_copy():
    s = ConversationSession()
    s.prepare("Three seater sofa 20k kulla")
    ctx = s.context()
    ctx["customer_preferences"]["budget"] = 1
    ctx["customer_preferences"]["category"] = "bed"
    assert s.budget == 20000 and s.category == "sofa"
    assert s.context()["customer_preferences"]["budget"] == 20000


def test_session_record_tracks_current_and_shown_products_deduplicated():
    s = ConversationSession()
    s.prepare("Three seater sofa 20k kulla")
    s.record("Three seater sofa 20k kulla",
             "Sure sir! Cozy Nest 3-Seater Sofa (brown colour, fabric), price 15,499 rupees nalla irukku. Idha paakalama?")
    assert s.current_product["id"] == "S3"
    assert ids(s.shown_products) == ["S3"]

    s.prepare("Konjam modern-ah irukanum")
    s.record("Konjam modern-ah irukanum",
             "Puriyudhu sir! Metro Modern 3-Seater Sofa, price 18,999 rupees. Idhu suit aaguma?")
    assert s.current_product["id"] == "S1"
    assert ids(s.shown_products) == ["S3", "S1"]

    # Mentioning S3 again updates current_product but does not duplicate shown_products.
    s.record("Adhu venam", "Seri sir, Cozy Nest 3-Seater Sofa 15,499 rupees dhaan.")
    assert s.current_product["id"] == "S3"
    assert ids(s.shown_products) == ["S3", "S1"]

    ctx = s.context()
    assert ctx["current_product"]["id"] == "S3"
    assert ids(ctx["previous_products"]) == ["S3", "S1"]
    assert [h["role"] for h in s.history] == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert s.history[0] == {"role": "user", "content": "Three seater sofa 20k kulla"}


def test_session_record_without_mention_keeps_first_retrieved_as_current():
    s = ConversationSession()
    s.prepare("Three seater sofa 20k kulla")  # [S3, S1, S4]
    s.record("Three seater sofa 20k kulla", "Sure sir, indha options paakalam. Edhu venum?")
    assert s.current_product["id"] == "S3"
    assert s.shown_products == []


def test_session_record_without_mention_does_not_replace_existing_current():
    s = ConversationSession()
    s.seed(current_product=s.catalogue.get("S5"))
    s.prepare("Konjam modern-ah irukanum")
    s.record("Konjam modern-ah irukanum", "Sure sir, andha model nalla irukku.")
    assert s.current_product["id"] == "S5"


def test_session_reset_clears_everything():
    s = ConversationSession()
    s.prepare("Three seater sofa 20k kulla")
    s.record("Three seater sofa 20k kulla", "Cozy Nest 3-Seater Sofa 15,499 rupees.")
    s.reset()
    assert s.context() == {
        "customer_preferences": {
            "category": None,
            "budget": None,
            "seating_capacity": None,
            "colour": None,
            "material": None,
            "style": None,
        },
        "current_product": None,
        "previous_products": [],
        "conversation_intent": "product_discovery",
    }
    assert s.current_product is None and s.shown_products == [] and s.history == []
    assert s.last_context == {} and s.last_retrieved == []


def test_session_seed_sets_fields_and_validates_names():
    s = ConversationSession()
    seeded = s.seed(budget=20000, category="sofa", current_product=s.catalogue.get("S1"),
                    shown_products=[s.catalogue.get("S1"), s.catalogue.get("S4")])
    assert seeded is s
    assert s.current_product["id"] == "S1" and isinstance(s.current_product, dict)
    assert ids(s.shown_products) == ["S1", "S4"]
    assert s.context()["customer_preferences"]["budget"] == 20000
    assert s.context()["customer_preferences"]["category"] == "sofa"
    with pytest.raises(AttributeError, match="unknown session field"):
        s.seed(no_such_field=1)


def test_session_full_flow_follow_up_turns():
    s = ConversationSession()
    _, p1 = s.prepare("Three seater sofa 20k kulla")
    assert ids(p1) == ["S3", "S1", "S4"]
    s.record("Three seater sofa 20k kulla", "Cozy Nest 3-Seater Sofa (brown colour, fabric), price 15,499 rupees.")
    assert s.current_product["id"] == "S3"
    ctx, p2 = s.prepare("Vera colour la irukka?")
    assert ctx["current_product"]["id"] == "S3"
    # S3 is brown; alternatives with a different colour, same seating, closest price first
    assert ids(p2)[0] == "S3" and len(p2) == 5
    assert all(p["colour"] != "brown" for p in p2[1:])
    s.record("Vera colour la irukka?", "Ocean Blue 3-Seater Sofa (blue colour, fabric), price 19,999 rupees.")
    assert s.current_product["id"] == "S4"
    ctx, p3 = s.prepare("Idhu romba costly")
    assert ids(p3)[0] == "S3"  # cheapest same-seating sofa first
    assert s.current_product["id"] == "S4"

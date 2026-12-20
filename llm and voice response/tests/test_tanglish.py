"""Tanglish (Roman Tamil) -> Tamil script (+ embedded English) for TTS."""
from __future__ import annotations

import pytest

from llm_tts.tanglish import (
    ENGLISH_KEEP,
    TANGLISH_LEXICON,
    has_tamil_script,
    number_to_tamil,
    prepare_text_for_tts,
    should_transliterate,
    tanglish_to_tamil,
    transliterate_token,
    transliterate_word,
)

P = "\u0bb0\u0bc2\u0baa\u0bbe\u0baf\u0bcd"  # ரூபாய்


# ---------------------------------------------------------------------------
# number_to_tamil (Indian numbering)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (0, "பூஜ்யம்"),
    (5, "ஐந்து"),
    (19, "பத்தொன்பது"),
    (20, "இருபது"),
    (21, "இருபது ஒன்று"),
    (100, "நூறு"),
    (999, "தொள்ளாயிரம் தொண்ணூறு ஒன்பது"),
    (1000, "ஆயிரம்"),
    (18999, "பதினெட்டு ஆயிரம் தொள்ளாயிரம் தொண்ணூறு ஒன்பது"),
    (100000, "இலட்சம்"),
    (250000, "இரண்டு இலட்சம் ஐம்பது ஆயிரம்"),
    (10 ** 7, "கோடி"),
    (-5, "மைனஸ் ஐந்து"),
])
def test_number_to_tamil(value, expected):
    assert number_to_tamil(value) == expected


def test_number_to_tamil_rounds_floats_and_handles_huge_numbers():
    assert number_to_tamil(18999.0) == number_to_tamil(18999)
    assert number_to_tamil(1.6) == "இரண்டு"
    # absurdly large values fall back to digit-by-digit (no crash)
    digits = number_to_tamil(1234567890)
    assert digits.startswith("ஒன்று இரண்டு மூன்று")


# ---------------------------------------------------------------------------
# Rule-based transliteration
# ---------------------------------------------------------------------------

def test_transliterate_word_basic_cases():
    assert transliterate_word("ka") == "க"
    assert transliterate_word("nalla") == "நல்ல"
    assert transliterate_word("venum") == "வெனும்"
    assert transliterate_word("KA") == transliterate_word("ka")
    assert transliterate_word("") == ""


def test_transliterate_word_unknown_characters_pass_through():
    assert "2" in transliterate_word("ka2")
    assert transliterate_word("ka-") == "க-"


# ---------------------------------------------------------------------------
# transliterate_token
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("token,expected", [
    ("idhu", "இது"),               # lexicon wins
    ("kaamicha", "காட்டின"),        # lexicon (not the naive rule output)
    ("second", "second"),          # ENGLISH_KEEP stays Latin
    ("sofa", "sofa"),
    ("a", "a"),                    # single letters stay
    ("Metro", "Metro"),            # capitalised product/brand words stay
    ("S1", "S1"),
    ("modern-ah", "modern-ஆ"),      # hyphenated compound: English + Tanglish suffix
    ("budget-friendly", "budget-friendly"),
    ("vanakkam", "வணக்கம்"),
])
def test_transliterate_token(token, expected):
    assert transliterate_token(token) == expected


def test_transliterate_token_unknown_lowercase_word_uses_rules():
    out = transliterate_token("kaamikalaam")
    assert has_tamil_script(out) and out != "kaamikalaam"
    assert transliterate_token("xyzzy") == transliterate_word("xyzzy")


def test_lexicon_and_keep_sets_are_consistent():
    assert len(TANGLISH_LEXICON) > 100
    # Values are Tamil script, except a few explicit English keeps.
    keeps = {"friends", "family", "guests"}
    assert all(v and (has_tamil_script(v) or v in keeps) for v in TANGLISH_LEXICON.values())
    assert {"sir", "sofa", "furniture", "budget", "modern", "fabric", "rupees"} & ENGLISH_KEEP
    # Every lexicon key is lowercase (lookup is done on token.lower()).
    assert all(k == k.lower() for k in TANGLISH_LEXICON)


# ---------------------------------------------------------------------------
# tanglish_to_tamil
# ---------------------------------------------------------------------------

def test_full_sentence_maps_tanglish_and_keeps_embedded_english():
    out = tanglish_to_tamil("Vanakkam sir! Ungalukku enna furniture venum?")
    assert out == "வணக்கம் sir! உங்களுக்கு என்ன furniture வேணும்?"
    assert has_tamil_script(out)


def test_rupee_amounts_become_tamil_words():
    out = tanglish_to_tamil("Idhu 18,999 rupees.", number_words=True)
    assert out == f"இது {number_to_tamil(18999)} {P}."
    assert "18" not in out and "rupees" not in out


@pytest.mark.parametrize("text", [
    "Price Rs. 18,999 only",
    "Price ₹18,999 only",
    "INR 18999 only",
    "Rs 18999 only",
])
def test_all_rupee_prefix_forms_are_spelled_out_and_keep_spacing(text):
    out = tanglish_to_tamil(text, number_words=True)
    assert out.endswith(f"{P} only")
    assert number_to_tamil(18999) in out
    assert "Rs" not in out and "INR" not in out and "₹" not in out and "18" not in out


def test_k_suffix_and_kulla_ku_forms():
    out = tanglish_to_tamil("20k kulla irukanum", number_words=True)
    # "irukanum" is not in the lexicon: it goes through the rule-based transliterator.
    assert out == f"இருபது ஆயிரம் {P}க்குள் இருகனும்"
    assert "20k" not in out and "kulla" not in out
    assert tanglish_to_tamil("20000-ku mela", number_words=True) == f"இருபது ஆயிரம் {P}க்கு மேல"
    assert tanglish_to_tamil("20k ku mela", number_words=True) == f"இருபது ஆயிரம் {P}க்கு மேல"
    assert tanglish_to_tamil("Rs. 20k kulla", number_words=True) == f"இருபது ஆயிரம் {P}க்குள்"


def test_seater_and_percentage_forms():
    assert tanglish_to_tamil("Idhu 2-seater sofa.", number_words=True) == "இது இரண்டு இருக்கை sofa."
    assert tanglish_to_tamil("3 seater venum", number_words=True) == "மூன்று இருக்கை வேணும்"
    assert tanglish_to_tamil("10% discount", number_words=True) == "பத்து சதவீதம் discount"
    assert tanglish_to_tamil("10 percent discount", number_words=True) == "பத்து சதவீதம் discount"


def test_product_names_and_capitalised_seater_suffix_are_kept_intact():
    assert tanglish_to_tamil("Metro Modern 3-Seater Sofa") == "Metro Modern three Seater Sofa"
    out = tanglish_to_tamil("Metro Modern 3-Seater Sofa nalla irukku.")
    assert out == "Metro Modern three Seater Sofa நல்ல இருக்கு."
    assert tanglish_to_tamil("Metro Modern 3-Seater Sofa", number_words=True) == "Metro Modern 3-Seater Sofa"


def test_hyphenated_tanglish_suffix_is_spoken_as_separate_word():
    assert tanglish_to_tamil("Konjam modern-ah irukanum.") == "கொஞ்சம் modern ஆ இருகனும்."


def test_number_words_false_spells_english_words_without_hyphens():
    out = tanglish_to_tamil("Idhu 18,999 rupees, 2-seater, 20k kulla.", number_words=False)
    assert out == "இது eighteen thousand nine hundred ninety nine rupees, two seater, twenty thousand குள்ள."
    assert tanglish_to_tamil("Cozy Nest 3-seater sofa, price 15,499 rupees.") == (
        "Cozy Nest three seater sofa, price fifteen thousand four hundred ninety nine rupees."
    )
    assert tanglish_to_tamil("Price ₹15,000 only") == "Price fifteen thousand rupees only"


def test_lakh_and_crore_amounts():
    assert tanglish_to_tamil("1.5 lakh", number_words=True) == "இரண்டு லட்சம்"
    assert tanglish_to_tamil("2 crore", number_words=True) == "இரண்டு கோடி"


def test_common_reply_phrases_are_spoken_correctly():
    out = tanglish_to_tamil("Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?")
    assert out == "Sorry sir, எனக்கு கொஞ்சம் புரியல. கொஞ்சம் clear ஆ, once more சொல்லுங்க?"
    out = tanglish_to_tamil("Puriyudhu sir! Idha paakalama?")
    assert out == "புரியுது sir! இதை பாக்கலாமா?"


def test_punctuation_spacing_and_empty_input():
    assert tanglish_to_tamil("") == ""
    assert tanglish_to_tamil("   ") == ""
    out = tanglish_to_tamil("Vanakkam   sir !")
    assert "  " not in out and out == "வணக்கம் sir!"
    emoji = tanglish_to_tamil("Vanakkam sir! 😊")
    assert emoji.startswith("வணக்கம் sir! ") and "😊" in emoji


def test_has_tamil_script():
    assert has_tamil_script("வணக்கம்") is True
    assert has_tamil_script("Vanakkam sir!") is False
    assert has_tamil_script("") is False
    assert has_tamil_script(None) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# should_transliterate / prepare_text_for_tts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode,backend,voice,expected", [
    ("auto", "indicf5", None, True),
    ("auto", "indicf5", "indicf5", True),
    ("auto", "edge-tts", "ta-IN-PallaviNeural", True),
    ("auto", "edge-tts", "ta-IN-ValluvarNeural", True),
    ("auto", "edge-tts", "en-US-AriaNeural", False),
    ("auto", "edge-tts", None, False),
    ("auto", "sapi", "Microsoft Zira Desktop", False),
    ("auto", "sapi", None, False),
    ("auto", "unknown", "ta-IN-PallaviNeural", False),
    ("always", "sapi", "Microsoft Zira Desktop", True),
    ("always", "edge-tts", "en-US-AriaNeural", True),
    ("always", "indicf5", None, True),
    ("never", "indicf5", None, False),
    ("never", "edge-tts", "ta-IN-PallaviNeural", False),
    ("NEVER ", "indicf5", None, False),
    ("AUTO", "indicf5", None, True),
    ("", "edge-tts", "ta-IN-PallaviNeural", True),
])
def test_should_transliterate(mode, backend, voice, expected):
    assert should_transliterate(mode, backend, voice) is expected


def test_prepare_text_for_tts():
    assert prepare_text_for_tts("Vanakkam sir!", mode="auto", backend="edge-tts", voice="ta-IN-PallaviNeural") == (
        "வணக்கம் sir!", True)
    assert prepare_text_for_tts("Vanakkam sir!", mode="auto", backend="sapi", voice="Microsoft Zira") == (
        "Vanakkam sir!", False)
    assert prepare_text_for_tts("Vanakkam sir!", mode="always", backend="sapi") == ("வணக்கம் sir!", True)
    assert prepare_text_for_tts("Vanakkam sir!", mode="never", backend="edge-tts", voice="ta-IN-PallaviNeural") == (
        "Vanakkam sir!", False)
    assert prepare_text_for_tts("  Vanakkam   sir!  ", mode="never") == ("Vanakkam sir!", False)
    assert prepare_text_for_tts("", mode="always") == ("", False)
    assert prepare_text_for_tts(None, mode="always") == ("", False)  # type: ignore[arg-type]


def test_prepare_text_for_tts_number_words_flag_is_forwarded():
    spoken, changed = prepare_text_for_tts(
        "Idhu 18,999 rupees.", mode="always", backend="indicf5", number_words=False)
    assert changed is True and spoken == "இது eighteen thousand nine hundred ninety nine rupees."
    spoken_ta, changed_ta = prepare_text_for_tts(
        "Idhu 18,999 rupees.", mode="always", backend="indicf5", number_words=True)
    assert changed_ta is True and "18,999" not in spoken_ta and "ரூபாய்" in spoken_ta

"""Tanglish (Roman-script Tamil) normalisation for Text-to-Speech.

Why this module exists
----------------------
The assistant replies in *Roman-script Tanglish* (e.g. "Puriyudhu sir! Idha
vida affordable-ah irukkura alternative ... 15,499 rupees.").  Tamil neural
voices (Edge TTS ``ta-IN-*``, AI4Bharat IndicF5) are trained on Tamil script
mixed with English words.  Feeding them raw Roman Tanglish makes them read
Tamil words with English pronunciation rules ("irukku" -> "eye-rook-koo").

This module converts a reply into text that sounds right when spoken by a
Tamil voice:

* common Tanglish words are mapped to Tamil script using a curated lexicon
  (:data:`TANGLISH_LEXICON`);
* English / loan words and product names (``sofa``, ``budget``, ``Metro``)
  are left in Latin script - Tamil neural voices pronounce embedded English
  correctly;
* rupee amounts, ``kulla`` / ``ku`` suffixes, ``2-seater``, percentages and
  other numbers are spelled out in Tamil words
  (:func:`number_to_tamil`);
* unknown lowercase words go through a small rule-based transliterator
  (:func:`transliterate_word`), which is best-effort - the lexicon is the
  main quality lever.

It is intentionally dependency-free and deterministic (easy to unit test).
Set ``TTS_TRANSLITERATE=never`` to bypass it, ``=always`` to force it.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Lexicon: Roman Tanglish (lowercase) -> Tamil script
# ---------------------------------------------------------------------------

TANGLISH_LEXICON: dict[str, str] = {
    # -- pronouns / people ----------------------------------------------------
    "naan": "நான்", "naanga": "நாங்க", "enakku": "எனக்கு", "enaku": "எனக்கு",
    "ennoda": "என்னோட", "enoda": "என்னோட", "en": "என்",
    "ungalukku": "உங்களுக்கு", "ungaluku": "உங்களுக்கு", "ungaloda": "உங்களோட",
    "unga": "உங்க", "ungala": "உங்களை", "neenga": "நீங்க", "unakku": "உனக்கு",
    "avan": "அவன்", "avanga": "அவங்க", "adhu": "அது", "idhu": "இது",
    "idha": "இதை", "adha": "அதை", "indha": "இந்த", "andha": "அந்த",
    "idhuku": "இதுக்கு", "adhuku": "அதுக்கு", "idhula": "இதுல", "adhula": "அதுல",
    "idho": "இதோ", "adho": "அதோ", "idhukkum": "இதுக்கும்", "adhukkum": "அதுக்கும்",
    # -- question words ---------------------------------------------------------
    "enna": "என்ன", "edhu": "எது", "edhavadhu": "எதாவது", "edhuvadhu": "எதாவது",
    "edhuvum": "எதுவும்", "edhum": "எதுவும்", "evlo": "எவ்வளவு", "evvalavu": "எவ்வளவு",
    "evlavu": "எவ்வளவு", "eppadi": "எப்படி", "epdi": "எப்படி", "engae": "எங்கே",
    "enga": "எங்க", "yaaru": "யார்", "yen": "ஏன்", "eppo": "எப்போ", "endha": "எந்த",
    "edhu-va": "எதுவா",
    # -- common verbs / helpers ---------------------------------------------------
    "iruku": "இருக்கு", "irukku": "இருக்கு", "irukkura": "இருக்குற", "irukura": "இருக்குற",
    "irukkum": "இருக்கும்", "irukum": "இருக்கும்", "irukka": "இருக்கா", "irukkaa": "இருக்கா",
    "irundha": "இருந்தா", "irundhuchu": "இருந்துச்சு", "irundhadhu": "இருந்தது",
    "irukom": "இருக்கோம்", "irukkaanga": "இருக்காங்க", "iruka": "இருக்க",
    "illa": "இல்ல", "illai": "இல்லை", "illaye": "இல்லையே", "illatha": "இல்லாத",
    "illama": "இல்லாம", "illana": "இல்லைனா", "illai-na": "இல்லைனா", "illaya": "இல்லையா",
    "venum": "வேணும்", "venuma": "வேணுமா", "vendum": "வேண்டும்", "vendam": "வேண்டாம்",
    "vendaam": "வேண்டாம்", "venam": "வேணாம்", "venumaa": "வேணுமா",
    "paakalam": "பாக்கலாம்", "paakalama": "பாக்கலாமா", "paakalamaa": "பாக்கலாமா",
    "paakuren": "பாக்குறேன்", "paakunga": "பாக்குங்க", "paakalaam": "பாக்கலாம்",
    "paatha": "பாத்தா", "paathom": "பாத்தோம்", "paakurom": "பாக்குறோம்", "paathu": "பாத்து",
    "paakkurom": "பாக்குறோம்", "paakka": "பாக்க", "paakalam-ah": "பாக்கலாமா",
    "kaamikiren": "காட்டுறேன்", "kaamikkiren": "காட்டுறேன்", "kaatturen": "காட்டுறேன்",
    "kaatren": "காட்டுறேன்", "kaamikalaam": "காட்டலாம்", "kaamicha": "காட்டின",
    "kaattina": "காட்டின", "kaattunga": "காட்டுங்க", "kaamikkanum": "காட்டணும்",
    "sollunga": "சொல்லுங்க", "sollren": "சொல்றேன்", "solren": "சொல்றேன்",
    "solluven": "சொல்வேன்", "sollalaam": "சொல்லலாம்", "sollunga": "சொல்லுங்க",
    "solliten": "சொல்லிட்டேன்", "sollunga-ah": "சொல்லுங்களா", "sonneenga": "சொன்னீங்க",
    "puriyudhu": "புரியுது", "puriyuthu": "புரியுது", "puriyala": "புரியல",
    "puriyale": "புரியல", "puriyum": "புரியும்", "puriyudha": "புரியுதா",
    "purinjadhu": "புரிஞ்சது", "puriyala-ah": "புரியலையா",
    "kandippa": "கண்டிப்பா", "kandipa": "கண்டிப்பா",
    "aaguma": "ஆகுமா", "aguma": "ஆகுமா", "aagum": "ஆகும்", "agum": "ஆகும்", "aagadhu": "ஆகாது",
    "pidikkuma": "பிடிக்குமா", "pidichirukka": "பிடிச்சிருக்கா", "pidikum": "பிடிக்கும்",
    "theriyala": "தெரியல", "theriyum": "தெரியும்", "theriyuma": "தெரியுமா",
    "kidaikala": "கிடைக்கல", "kidaikkala": "கிடைக்கல", "kidaikuma": "கிடைக்குமா",
    "kidaikkuma": "கிடைக்குமா", "kidaikkum": "கிடைக்கும்", "kidaikadhu": "கிடைக்காது",
    "kidaikathu": "கிடைக்காது", "kidaikkadhu": "கிடைக்காது",
    "vaanga": "வாங்க", "vanga": "வாங்க", "vaanganum": "வாங்கணும்",
    "pannunga": "பண்ணுங்க", "pannalama": "பண்ணலாமா", "pannalam": "பண்ணலாம்",
    "pannuren": "பண்றேன்", "panren": "பண்றேன்", "pannidalam": "பண்ணிடலாம்",
    "panna": "பண்ண", "pannanum": "பண்ணணும்", "pannirukom": "பண்ணிருக்கோம்",
    "vanakkam": "வணக்கம்", "nandri": "நன்றி", "mudiyala": "முடியல", "mudiyum": "முடியும்",
    "mudinjadhu": "முடிஞ்சது", "vandhu": "வந்து", "pogalam": "போகலாம்", "poidalam": "போயிடலாம்",
    "seri": "சரி", "sari": "சரி", "seriya": "சரியா", "sariya": "சரியா",
    "super": "சூப்பர்", "semma": "செம்ம", "nalla": "நல்ல", "nalladhu": "நல்லது",
    "romba": "ரொம்ப", "konjam": "கொஞ்சம்", "konja": "கொஞ்சம்", "romba-ah": "ரொம்ப",
    "jaasti": "ஜாஸ்தி", "jasthi": "ஜாஸ்தி", "jasti": "ஜாஸ்தி", "adhigam": "அதிகம்",
    "kammi": "கம்மி", "kuraivu": "குறைவு", "kuraiva": "குறைவா",
    "periyadhu": "பெரியது", "perusa": "பெருசா", "perusu": "பெருசு", "periya": "பெரிய",
    "chinna": "சின்ன", "pudhu": "புது", "pazhasa": "பழச", "puthusa": "புதுசா",
    "vera": "வேற", "veru": "வேறு", "innum": "இன்னும்", "ippo": "இப்போ", "ipo": "இப்போ",
    "ippove": "இப்பவே", "aprom": "அப்புறம்", "apram": "அப்புறம்", "mudhalla": "முதல்ல",
    "modhalla": "முதல்ல", "munnadi": "முன்னாடி", "munnaadi": "முன்னாடி", "pinnadi": "பின்னாடி",
    "mela": "மேல", "keela": "கீழ", "kizha": "கீழ", "kulla": "குள்ள", "ulla": "உள்ள",
    "veliya": "வெளிய", "kooda": "கூட", "mattum": "மட்டும்", "thaan": "தான்", "dhaan": "தான்",
    "aana": "ஆனா", "aanaa": "ஆனா", "aanaal": "ஆனால்", "adhaan": "அதான்", "idhaan": "இதான்",
    "oru": "ஒரு", "rendu": "ரெண்டு", "moonu": "மூணு", "naalu": "நாலு", "anju": "அஞ்சு",
    "aaru": "ஆறு", "ezhu": "ஏழு", "ettu": "எட்டு", "onbadhu": "ஒன்பது", "pathu": "பத்து",
    "nooru": "நூறு", "aayiram": "ஆயிரம்", "onnu": "ஒன்னு", "ellam": "எல்லாம்",
    "ellathayum": "எல்லாத்தையும்", "ella": "எல்லா", "rendum": "ரெண்டும்", "moonum": "மூணும்",
    "aama": "ஆமா", "aamaa": "ஆமா", "kaasu": "காசு", "panam": "பணம்", "vishayam": "விஷயம்",
    "vishayangal": "விஷயங்கள்", "pechhu": "பேச்சு", "pechu": "பேச்சு", "kadai": "கடை",
    "veedu": "வீடு", "friends": "friends", "family": "family", "guests": "guests",
    "nambalukku": "நமக்கு", "namakku": "நமக்கு", "avanga": "அவங்க", "adhula": "அதுல",
    "kekkuren": "கேக்குறேன்", "kelunga": "கேளுங்க", "kekkunga": "கேக்குங்க",
    "vaikalam": "வைக்கலாம்", "vaikalaam": "வைக்கலாம்", "vaikanum": "வைக்கணும்",
    "eduthukalam": "எடுத்துக்கலாம்", "eduthukonga": "எடுத்துக்கோங்க",
    "kaattalaam": "காட்டலாம்", "kaattalam": "காட்டலாம்",
    # -- suffixes / particles (used after kept English words, e.g. sofa-va) -------
    "ah": "ஆ", "aa": "ஆ", "la": "ல", "le": "ல", "ku": "கு", "kku": "க்கு", "um": "உம்",
    "vum": "வும்", "va": "வா", "oda": "ஓட", "il": "இல்", "ilae": "இல்ல", "ae": "ஏ",
    "nga": "ங்க", "ngala": "ங்களை", "kaga": "க்காக", "ukkaga": "க்காக",
    # -- money / units -------------------------------------------------------------
    "rubai": "ரூபாய்", "rubay": "ரூபாய்",
    "percent": "சதவீதம்", "lakh": "லட்சம்",
    "lakhs": "லட்சம்", "laksham": "லட்சம்", "crore": "கோடி", "thousand": "ஆயிரம்",
    "vida": "விட", "vidha": "விட",
}

# Words that must stay in Latin script (English / loans / product words).
# Unknown capitalised words (product names, brands) are also kept as-is.
ENGLISH_KEEP: frozenset[str] = frozenset({
    "sure", "ok", "okay", "yes", "no", "please", "thanks", "thank", "hi", "hello", "hey",
    "furniture", "sofa", "sofas", "couch", "chair", "chairs", "recliner", "recliners", "table", "tables",
    "bed", "beds", "cot", "wardrobe", "almirah", "dining", "kitchen", "office", "study",
    "swing", "bench", "mattress", "cushion", "cushions", "bookshelf", "shelf", "unit",
    "tv", "wood", "wooden", "teak", "sheesham", "plywood", "engineered", "metal", "steel",
    "fabric", "velvet", "leather", "foam", "polish", "finish",
    "grey", "gray", "blue", "brown", "beige", "teal", "charcoal", "walnut", "black", "white",
    "red", "green", "yellow", "pink", "orange", "purple", "maroon", "cream", "ivory", "olive",
    "modern", "contemporary", "minimal", "minimalist", "traditional", "royal", "luxury",
    "classic", "style", "design", "model", "models", "option", "options", "alternative",
    "alternatives", "choice", "collection", "range", "category", "budget", "price", "prices",
    "rupee", "rupees", "rs", "inr",
    "rate", "offer", "discount", "stock", "available", "availability", "delivery", "warranty",
    "quality", "material", "size", "sizes", "dimension", "dimensions", "length", "width",
    "height", "seater", "seat", "seats", "single", "double", "king", "queen", "family",
    "compact", "grand", "urban", "metro", "cozy", "nest", "ocean", "snug", "loveseat",
    "comfort", "comfortable", "premium", "standard", "normal", "simple", "easy", "perfect",
    "match", "matches", "compare", "comparison", "difference", "list", "total", "best",
    "good", "great", "nice", "fine", "new", "old", "big", "large", "small", "cheap",
    "cheaper", "affordable", "costly", "expensive", "low", "high", "top", "first", "second",
    "third", "last", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "and", "or", "the", "a", "an", "is", "are", "am", "in", "on", "of", "for", "to",
    "with", "without", "plus", "minus", "extra", "only", "also", "but", "so", "if", "not",
    "gst", "emi", "cod", "upi", "online", "showroom", "store", "shop", "home", "room",
    "living", "bedroom", "hall", "whatsapp", "phone", "number", "call", "visit", "today",
    "tomorrow", "morning", "evening", "night", "sir", "madam", "bro", "buddy", "dear",
    "thanks", "welcome", "congrats", "wow", "oh", "ah", "um", "hmm", "uh", "hm",
    "colour", "colors", "colours", "suit", "suits", "clear", "clearly", "once", "more",
    "confirm", "check", "suggest", "recommend", "choose", "select", "buy", "order", "photo",
    "picture", "image", "detail", "details", "information", "info", "seating", "capacity",
    "look", "looks", "better", "bigger", "larger", "smaller", "both", "each", "every",
    "other", "another", "different", "same", "requirement", "requirements", "space", "corner",
    "shape", "storage", "solid",
    "hydraulic", "massage", "gaming", "study", "dressing", "glass", "marble", "base", "back",
    "arm", "armrest", "depth", "weight", "kg", "cm", "inch", "inches", "feet", "mm",
    "months", "years", "year", "month", "days", "day", "week", "card", "cash", "pay",
    "payment", "percentage", "sale", "deal", "combo", "set", "pair", "piece", "pieces",
    "item", "items", "product", "products", "brand", "brands", "outlet", "branch", "city",
    "area", "address", "map", "open", "closed", "timing", "hours", "am", "pm", "awesome",
    "amazing", "excellent", "fantastic", "wonderful", "lovely", "beautiful", "cute", "cool",
    "soft", "hard", "strong", "durable", "quick", "fast", "slow", "right", "left", "front",
    "side", "middle", "center", "centre", "inside", "outside", "near", "far", "here", "there",
    "now", "then", "too", "very", "really", "actually", "basically", "normally", "usually",
    "specially", "especially", "definitely", "surely", "probably", "maybe", "almost", "around",
    "about", "approx", "approximately", "less", "than", "from", "onwards", "above", "below",
    "under", "over", "between", "within", "including", "excluding", "equals", "unavailable",
    "finish", "finishes", "polish", "texture", "pattern", "print", "plain", "designer",
    "premium", "luxury", "budget-friendly", "low", "high", "wide", "long", "short", "tall",
    "round", "square", "rectangular", "light", "dark", "bright", "shade", "look", "feel",
})

_LATIN_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*", re.UNICODE)
_TAMIL_RANGE_RE = re.compile(r"[\u0B80-\u0BFF]")

# ---------------------------------------------------------------------------
# Numbers -> Tamil words
# ---------------------------------------------------------------------------

_TAMIL_ONES = [
    "பூஜ்யம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது",
    "பத்து", "பதினொன்று", "பன்னிரண்டு", "பதின்மூன்று", "பதினான்கு", "பதினைந்து", "பதினாறு",
    "பதினேழு", "பதினெட்டு", "பத்தொன்பது",
]
_TAMIL_TENS = ["", "பத்து", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது", "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு"]
_TAMIL_HUNDREDS = ["", "நூறு", "இருநூறு", "முந்நூறு", "நானூறு", "ஐநூறு", "அறுநூறு", "எழுநூறு", "எண்ணூறு", "தொள்ளாயிரம்"]


def _two_digit_words(n: int) -> str:
    if n < 20:
        return _TAMIL_ONES[n]
    tens, ones = divmod(n, 10)
    return _TAMIL_TENS[tens] if ones == 0 else f"{_TAMIL_TENS[tens]} {_TAMIL_ONES[ones]}"


def number_to_tamil(value: int | float) -> str:
    """Spell a non-negative integer in Tamil words (Indian numbering).

    18999 -> "பதினெட்டு ஆயிரம் தொள்ளாயிரம் தொண்ணூறு ஒன்பது"
    """
    n = int(round(float(value)))
    if n < 0:
        return "மைனஸ் " + number_to_tamil(-n)
    if n == 0:
        return _TAMIL_ONES[0]
    if n >= 10 ** 9:
        return " ".join(_TAMIL_ONES[int(d)] for d in str(n))  # absurdly large: digit by digit
    parts: list[str] = []
    crore, n = divmod(n, 10 ** 7)
    lakh, n = divmod(n, 10 ** 5)
    thousand, n = divmod(n, 1000)
    hundred, n = divmod(n, 100)
    if crore:
        parts.append("கோடி" if crore == 1 else f"{_two_digit_words(crore)} கோடி")
    if lakh:
        parts.append("இலட்சம்" if lakh == 1 else f"{_two_digit_words(lakh)} இலட்சம்")
    if thousand:
        parts.append("ஆயிரம்" if thousand == 1 else f"{_two_digit_words(thousand)} ஆயிரம்")
    if hundred:
        parts.append(_TAMIL_HUNDREDS[hundred])
    if n:
        parts.append(_two_digit_words(n))
    return " ".join(parts)


def _to_number(raw: str) -> float:
    return float(raw.replace(",", ""))


# ---------------------------------------------------------------------------
# Numbers -> English words (so Tamil neural voices read prices/seats in English)
# ---------------------------------------------------------------------------

_EN_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _en_two_digit(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    return _EN_TENS[tens] if ones == 0 else f"{_EN_TENS[tens]} {_EN_ONES[ones]}"


def _en_hundreds(n: int) -> str:
    hundreds, rem = divmod(n, 100)
    parts: list[str] = []
    if hundreds:
        parts.append(f"{_EN_ONES[hundreds]} hundred")
    if rem:
        parts.append(_en_two_digit(rem))
    return " ".join(parts)


def number_to_english(value: int | float) -> str:
    """Spell a non-negative integer in English words (Indian numbering).

    Examples::

        15000 -> "fifteen thousand"
        15499 -> "fifteen thousand four hundred ninety nine"
        150000 -> "one lakh fifty thousand"
    """
    n = int(round(float(value)))
    if n < 0:
        return "minus " + number_to_english(-n)
    if n == 0:
        return _EN_ONES[0]
    if n >= 10 ** 9:
        return " ".join(_EN_ONES[int(d)] for d in str(n))
    parts: list[str] = []
    crore, n = divmod(n, 10 ** 7)
    lakh, n = divmod(n, 10 ** 5)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(f"{_en_hundreds(crore)} crore")
    if lakh:
        parts.append(f"{_en_hundreds(lakh)} lakh")
    if thousand:
        parts.append(f"{_en_hundreds(thousand)} thousand")
    if n:
        parts.append(_en_hundreds(n))
    return " ".join(parts)


def _format_english_number(raw: str) -> str:
    return number_to_english(_to_number(raw))


def _replace_number_expressions_english(text: str) -> str:
    """Convert digits and hyphenated units to spoken English words.

    Prevents Tamil neural voices (e.g. ``ta-IN-PallaviNeural``) from reading
    digits in Tamil or pronouncing ``3-seater`` as ``three minus seater``.
    """

    def num(raw: str) -> str:
        return _format_english_number(raw)

    def scaled_num(digits: str, k_suffix: str | None) -> str:
        val = _to_number(digits) * (1000 if k_suffix else 1)
        return number_to_english(val)

    # "₹15,499" / "Rs. 15,499" / "INR 15499" / "Rs. 20k"
    text = re.sub(
        r"(?:₹|\brs\.?\s*|\binr\s*)(\d[\d,]*(?:\.\d+)?)(?:\s*(k)\b)?",
        lambda m: f"{scaled_num(m.group(1), m.group(2))} rupees",
        text, flags=re.IGNORECASE,
    )
    # "15,499 rupees" / "15,499 rs" / "20k rupees"
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)(?:\s*(k))?\s*[- ]?\s*(?:rupees?|rs\.?)\b",
        lambda m: f"{scaled_num(m.group(1), m.group(2))} rupees",
        text, flags=re.IGNORECASE,
    )
    # "10%" -> "ten percent"
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*%",
        lambda m: f"{num(m.group(1))} percent",
        text,
    )
    # "3-seater" / "3-Seater" / "2-Door" -> "three seater" / "two Door" (no "minus"!)
    text = re.sub(
        r"(?<![A-Za-z0-9])(\d+)\s*-\s*([A-Za-z]+)",
        lambda m: f"{num(m.group(1))} {m.group(2)}",
        text,
    )
    # "20k" / "20K" -> "twenty thousand"
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)\s*(k)\b",
        lambda m: scaled_num(m.group(1), m.group(2)),
        text, flags=re.IGNORECASE,
    )
    # Remaining standalone numbers: "15,000" -> "fifteen thousand"
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", lambda m: num(m.group(0)), text)
    return text


def _format_tamil_number(raw: str) -> str:
    num = _to_number(raw)
    return number_to_tamil(num)


# ---------------------------------------------------------------------------
# Rule-based transliteration (fallback for words not in the lexicon)
# ---------------------------------------------------------------------------

_VOWEL_TABLE: dict[str, tuple[str, str]] = {
    # token: (independent, dependent sign)   "" sign = inherent 'a'
    "a": ("அ", ""), "aa": ("ஆ", "ா"), "aah": ("ஆ", "ா"),
    "i": ("இ", "ி"), "ee": ("ஈ", "ீ"), "ii": ("ஈ", "ீ"),
    "u": ("உ", "ு"), "oo": ("ஊ", "ூ"), "uu": ("ஊ", "ூ"),
    "e": ("எ", "ெ"), "ae": ("ஏ", "ே"), "ea": ("ஏ", "ே"), "ai": ("ஐ", "ை"),
    "o": ("ஒ", "ொ"), "oa": ("ஓ", "ோ"), "au": ("ஔ", "ௌ"),
}
_CONSONANT_TABLE: dict[str, str] = {
    "k": "க்", "kh": "க்", "g": "க்", "gh": "க்", "q": "க்",
    "ch": "ச்", "c": "க்", "s": "ஸ்", "sh": "ஷ்", "j": "ஜ்", "z": "ஸ்",
    "t": "ட்", "th": "த்", "d": "ட்", "dh": "ட்",
    "n": "ன்", "p": "ப்", "b": "ப்", "ph": "ஃப்", "f": "ஃப்",
    "m": "ம்", "y": "ய்", "r": "ர்", "l": "ல்", "v": "வ்", "w": "வ்",
    "h": "ஹ்", "x": "க்ஸ்", "zh": "ழ்", "ng": "ங்க்", "nj": "ஞ்ச்",
}
_MAX_TOKEN = 3


def _match_vowel(word: str, i: int) -> tuple[str, str, int] | None:
    for size in (3, 2, 1):
        tok = word[i:i + size]
        if tok in _VOWEL_TABLE:
            return tok, _VOWEL_TABLE[tok][0], size
    return None


def _match_consonant(word: str, i: int) -> tuple[str, str, int] | None:
    for size in (3, 2, 1):
        tok = word[i:i + size]
        if tok in _CONSONANT_TABLE:
            return tok, _CONSONANT_TABLE[tok], size
    return None


def transliterate_word(word: str) -> str:
    """Rule-based Roman -> Tamil transliteration for a single lowercase word.

    Best-effort only; used for words missing from :data:`TANGLISH_LEXICON`.
    """
    w = word.lower()
    out: list[str] = []
    i = 0
    n = len(w)
    first = True
    while i < n:
        v = _match_vowel(w, i)
        c = _match_consonant(w, i)
        if v and (not c or len(v[0]) >= len(c[0])):
            tok, independent, size = v
            out.append(independent if first else _VOWEL_TABLE[tok][0])
            first = False
            i += size
            continue
        if c:
            tok, virama, size = c
            base = virama[:-1] if virama.endswith("்") else virama
            if tok == "n" and first:
                base = "ந"
            nv = _match_vowel(w, i + size)
            if nv is not None:
                sign = _VOWEL_TABLE[nv[0]][1]
                if tok == "n":
                    # word-initial n = ந; medial n before a vowel = ன
                    base = "ந" if first else "ன"
                out.append(base + sign)
                first = False
                i += size + nv[2]
                continue
            # consonant without a vowel -> virama (word final or before another consonant)
            out.append(virama)
            first = False
            i += size
            continue
        # unknown character
        out.append(w[i])
        first = False
        i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Full text normalisation
# ---------------------------------------------------------------------------

def _replace_number_expressions(text: str) -> str:
    """Rewrite rupee amounts / seaters / percentages in Tamil words."""

    def num(raw: str) -> str:
        return _format_tamil_number(raw)

    # "20k kulla", "20k-kulla", "20,000 kulla" -> "... ரூபாய்க்குள்"
    text = re.sub(
        r"(?:(?:₹|\brs\.?|\binr)\s*)?(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*[- ]?\s*kulla\b",
        lambda m: f"{num(str(_to_number(m.group(1)) * (1000 if m.group(2) else 1)))} ரூபாய்க்குள்",
        text, flags=re.IGNORECASE,
    )
    # "20,000-ku" / "20000 ku" -> "... ரூபாய்க்கு"
    text = re.sub(
        r"(?:(?:₹|\brs\.?|\binr)\s*)?(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*[- ]\s*ku\b",
        lambda m: f"{num(str(_to_number(m.group(1)) * (1000 if m.group(2) else 1)))} ரூபாய்க்கு",
        text, flags=re.IGNORECASE,
    )
    # "Rs. 18,999" / "₹18,999" / "INR 18999"
    text = re.sub(
        r"(?:₹|\brs\.?\s*|\binr\s*)(\d[\d,]*(?:\.\d+)?)(k)?\b\s*",
        lambda m: f"{num(str(_to_number(m.group(1)) * (1000 if m.group(2) else 1)))} ரூபாய் ",
        text, flags=re.IGNORECASE,
    )
    # "18,999 rupees" / "15,499 rs" / "20k rupees"
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*[- ]?\s*(?:rupees?|rs\.?|rubai|rubay)\b",
        lambda m: f"{num(str(_to_number(m.group(1)) * (1000 if m.group(2) else 1)))} ரூபாய்",
        text, flags=re.IGNORECASE,
    )
    # percentages: "10%" / "10 percent"
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)",
        lambda m: f"{num(m.group(1))} சதவீதம்",
        text, flags=re.IGNORECASE,
    )
    # lowercase "2-seater" / "3 seater" (product names keep "3-Seater" as-is)
    text = re.sub(
        r"\b([1-9])\s*[- ]\s*seat(?:er|ers)?\b",
        lambda m: f"{_TAMIL_ONES[int(m.group(1))]} இருக்கை",
        text,
    )
    # any remaining number (e.g. standalone "20k") -> Tamil words
    text = re.sub(
        r"(\d[\d,]*(?:\.\d+)?)\s*(k)\b",
        lambda m: num(str(_to_number(m.group(1)) * 1000)),
        text, flags=re.IGNORECASE,
    )
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", lambda m: num(m.group(0)), text)
    return text


def transliterate_token(token: str) -> str:
    """Map a single Latin token (word or hyphenated compound) to spoken text."""
    low = token.lower()
    if low in TANGLISH_LEXICON:
        return TANGLISH_LEXICON[low]
    if low in ENGLISH_KEEP:
        return token
    if "-" in token:
        parts = token.split("-")
        mapped = [transliterate_token(p) for p in parts if p]
        return "-".join(mapped)
    # Product names / brands: capitalised words not in the Tanglish lexicon stay English.
    if token[0].isupper():
        return token
    if len(low) <= 1:
        return token
    # Unknown lowercase word: probably a Tanglish word missing from the lexicon.
    return transliterate_word(low)


def tanglish_to_tamil(text: str, number_words: bool = False) -> str:
    """Convert a Tanglish reply into Tamil-script (+embedded English) text."""
    if not text:
        return ""
    out = text.strip()
    if number_words:
        # Product names such as "3-Seater" / "2-Door" are spoken as English; shield
        # them from Tamil number rewriting (private-use placeholders contain no digits).
        protected: list[str] = []

        def _protect(match: re.Match[str]) -> str:
            protected.append(match.group(0))
            return chr(0xE000 + len(protected) - 1)

        out = re.sub(r"(?<![A-Za-z0-9])\d+-[A-Z][A-Za-z0-9]*", _protect, out)
        out = _replace_number_expressions(out)
        for idx, token in enumerate(protected):
            out = out.replace(chr(0xE000 + idx), token)
    else:
        # Spell numbers, prices and hyphenated units in English words so Tamil
        # neural voices read "15,000" as "fifteen thousand" and "3-seater" as
        # "three seater" (instead of Tamil digits or "three minus seater").
        out = _replace_number_expressions_english(out)
        # Protect generated English number words from the Tanglish lexicon
        # (e.g. "thousand" / "lakh" / "crore" would otherwise map to Tamil).
        en_num_words = (
            "zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
            "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
            "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
            "hundred|thousand|lakh|crore|minus|percent|rupees"
        )
        en_protected: list[str] = []

        def _protect_en(match: re.Match[str]) -> str:
            en_protected.append(match.group(0))
            return chr(0xE000 + len(en_protected) - 1)

        out = re.sub(rf"\b(?:{en_num_words})\b", _protect_en, out, flags=re.IGNORECASE)
        out = out.replace("₹", " rupees ")
        pieces_en: list[str] = []
        pos_en = 0
        for m in _LATIN_TOKEN_RE.finditer(out):
            pieces_en.append(out[pos_en:m.start()])
            pieces_en.append(transliterate_token(m.group(0)))
            pos_en = m.end()
        pieces_en.append(out[pos_en:])
        result = "".join(pieces_en)
        for idx, token in enumerate(en_protected):
            result = result.replace(chr(0xE000 + idx), token)
        result = re.sub(r"(?<=[A-Za-z])-(?=[\u0B80-\u0BFF])", " ", result)
        result = re.sub(r"(?<=[\u0B80-\u0BFF])-(?=[A-Za-z])", " ", result)
        result = re.sub(r"[ \t]+", " ", result)
        result = re.sub(r"\s+([,.;:!?])", r"\1", result)
        return result.strip()
    # protect standalone rupee symbol / dashes
    out = out.replace("₹", " rupees " if not number_words else " ரூபாய் ")
    pieces: list[str] = []
    pos = 0
    for m in _LATIN_TOKEN_RE.finditer(out):
        pieces.append(out[pos:m.start()])
        pieces.append(transliterate_token(m.group(0)))
        pos = m.end()
    pieces.append(out[pos:])
    result = "".join(pieces)
    # "modern-ஆ" / "sofa-வா" -> "modern ஆ"
    result = re.sub(r"(?<=[A-Za-z])-(?=[\u0B80-\u0BFF])", " ", result)
    result = re.sub(r"(?<=[\u0B80-\u0BFF])-(?=[A-Za-z])", " ", result)
    result = re.sub(r"[ \t]+", " ", result)
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)
    return result.strip()


def has_tamil_script(text: str) -> bool:
    return bool(_TAMIL_RANGE_RE.search(text or ""))


def _voice_is_tamil(voice: str | None) -> bool:
    low = (voice or "").lower()
    if low.startswith("ta-") or low.startswith("ta_"):
        return True
    return any(key in low for key in ("tamil", "pallavi", "valluvar"))


def should_transliterate(mode: str, backend: str = "", voice: str | None = None) -> bool:
    """Decide whether text should be transliterated to Tamil script for TTS."""
    mode = (mode or "auto").strip().lower()
    if mode == "never":
        return False
    if mode == "always":
        return True
    # auto
    if backend == "indicf5":
        return True
    if backend == "edge-tts":
        return _voice_is_tamil(voice)
    return False  # sapi & unknown backends: keep Roman text


def prepare_text_for_tts(
    text: str,
    mode: str = "auto",
    backend: str = "edge-tts",
    voice: str | None = None,
    number_words: bool = False,
) -> tuple[str, bool]:
    """Return ``(text_to_speak, transliterated)`` for a TTS backend/voice."""
    raw = " ".join((text or "").split())
    if not raw:
        return "", False
    if should_transliterate(mode, backend, voice):
        return tanglish_to_tamil(raw, number_words=number_words), True
    return raw, False


__all__ = [
    "ENGLISH_KEEP",
    "TANGLISH_LEXICON",
    "has_tamil_script",
    "number_to_english",
    "number_to_tamil",
    "prepare_text_for_tts",
    "should_transliterate",
    "tanglish_to_tamil",
    "transliterate_token",
    "transliterate_word",
]

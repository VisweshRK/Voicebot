"""Deterministic Tamil/Tanglish normalization for furniture search."""
import json
import re
import sys
import unicodedata
from pathlib import Path

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from rapidfuzz import fuzz, process

LEXICON = json.loads(Path(__file__).with_name("furniture_lexicon.json").read_text(encoding="utf-8-sig"))
SPOKEN_ENGLISH = json.loads(Path(__file__).with_name("spoken_english.json").read_text(encoding="utf-8-sig"))
TAMIL = re.compile(r"[\u0b80-\u0bff]+")
TOKEN = re.compile(r"[a-z]+(?:-[a-z]+)*|[\u0b80-\u0bff]+|\d+(?:\.\d+)?|[^\s]", re.I)
PROTECTED = set("venum venam kulla oru enakku irukanum konjam romba idhuku munnadi kaamicha nalla irundhuchu perusa edhavadhu budget costly colour color modern three seater".split())

def romanize(word):
    word = word.translate(str.maketrans({"ன": "ந", "ற": "ர", "ழ": "ல", "ஶ": "ச"}))
    result = transliterate(word, sanscript.TAMIL, sanscript.ITRANS)
    result = "".join(c for c in unicodedata.normalize("NFKD", result)
                     if not unicodedata.combining(c)).lower()
    for before, after in [("~ngh", "ng"), ("~njh", "nj"), ("~n", "n"),
                          ("gh", "k"), ("jh", "ch"), ("dh", "th"),
                          ("bh", "b"), ("ph", "p")]:
        result = result.replace(before, after)
    return re.sub(r"[^a-z]", "", result)

def simple_roman(word):
    # Common colloquial Tanglish spellings used by the sales team & SraVaani.
    return {
        "எனக்கு": "enakku", "என்னக்கு": "enakku", "ஒரு": "oru", "வேணும்": "venum",
        "வேண்டும்": "venum", "வேணாம்": "venam", "வேண்டாம்": "vendam",
        "குள்ள": "kulla", "உள்ள": "ulla", "இருக்கா": "irukka", "இருக்கு": "irukku",
        "இருக்கேன்": "irukken", "இருக்கீங்க": "irukeenga", "இருக்கானு": "irukka",
        "எவ்வளவு": "evlo", "எவ்ளோ": "evlo", "என்ன": "enna", "என்னது": "ennadhu",
        "நீங்க": "neenga", "நீ": "nee", "நான்": "naan", "உன்": "un", "உங்க": "unga",
        "பேர்": "peru", "பெயர்": "peru", "யார்": "yaar", "யாரு": "yaaru",
        "கூட": "kooda", "கிட்ட": "kitta", "பேசுறீங்க": "pesuringa", "பேசுங்க": "pesunga",
        "பேசிட்டு": "pesittu", "பேசுற": "pesura", "சொல்லுங்க": "sollunga", "சொன்னேன்": "sonnen",
        "பண்ணுங்க": "pannunga", "பண்ணலாம்": "pannalam", "பார்க்கலாம்": "paakalam",
        "பாக்கலாம்": "paakalam", "வேற": "vera", "வேறு": "vera", "இந்த": "indha",
        "இது": "idhu", "அது": "adhu", "இதை": "idha", "அதை": "adha", "விட": "vida",
        "ரொம்ப": "romba", "கொஞ்சம்": "konjam", "நல்ல": "nalla", "பெருசா": "perusa",
        "சின்ன": "chinna", "முன்னாடி": "munnadi", "எப்படி": "eppadi", "எப்போ": "eppo",
        "ஹலோ": "hello", "ஹாய்": "hi", "வணக்கம்": "vanakkam", "நன்றி": "nandri",
        "சரி": "seri", "இல்ல": "illa", "இல்லை": "illa", "ஆமா": "aama",
        "பட்ஜெட்குள்ள": "budget kulla", "தௌசண்ட்குள்ள": "thousand kulla",
        "டுவெண்ட்டிதௌசண்ட்குள்ள": "20000 kulla",
    }.get(word, romanize(word))

variants = {}
for canonical, words in LEXICON.items():
    for word in [canonical, *words]:
        variants[simple_roman(word) if TAMIL.search(word) else word.lower()] = canonical
for canonical, words in SPOKEN_ENGLISH.items():
    for word in words:
        variants[word.lower()] = canonical
        variants[simple_roman(word)] = canonical

ROMAN_TAMIL = {"ennaku": "enakku", "enaku": "enakku", "venumm": "venum"}

EN_NUM = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
EN_NUM.update(dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))))
TA_NUM = {"ஒன்று": 1, "ஒரு": 1, "இரண்டு": 2, "மூன்று": 3, "நான்கு": 4,
          "ஐந்து": 5, "ஆறு": 6, "ஏழு": 7, "எட்டு": 8, "ஒன்பது": 9,
          "பத்து": 10, "பதினொன்று": 11, "பன்னிரண்டு": 12, "பதின்மூன்று": 13,
          "பதினான்கு": 14, "பதினைந்து": 15, "பதினாறு": 16, "பதினேழு": 17,
          "பதினெட்டு": 18, "பத்தொன்பது": 19, "இருபது": 20, "முப்பது": 30,
          "நாற்பது": 40, "ஐம்பது": 50, "அறுபது": 60, "எழுபது": 70,
          "எண்பது": 80, "தொண்ணூறு": 90}
TA_AMOUNTS = {"ஆயிரம்": 1000, "லட்சம்": 100000, "இலட்சம்": 100000}
# Generate common joined Tamil number forms, including இருபதாயிரம்.
for stem, n in {"ஓர்": 1, "இரண்டா": 2, "மூவா": 3, "நாலா": 4, "ஐயா": 5,
                "ஆறா": 6, "ஏழா": 7, "எட்டா": 8, "ஒன்பதா": 9, "பத்தா": 10,
                "பதினொன்றா": 11, "பன்னிரண்டா": 12, "இருபதா": 20,
                "முப்பதா": 30, "நாற்பதா": 40, "ஐம்பதா": 50,
                "அறுபதா": 60, "எழுபதா": 70, "எண்பதா": 80, "தொண்ணூறா": 90}.items():
    TA_NUM[stem + "யிரம்"] = n * 1000
    TA_NUM[stem + "யிரத்து"] = n * 1000
TA_NUM.update({"இருபதாயிரம்": 20000, "முப்பதாயிரம்": 30000,
               "நாற்பதாயிரம்": 40000, "ஐம்பதாயிரம்": 50000,
               "பத்தாயிரம்": 10000, "ஆயிரம்": 1000, "லட்சம்": 100000,
               "பதினைந்தாயிரம்": 15000, "இருபத்தையாயிரம்": 25000,
               "இருபத்தஞ்சாயிரம்": 25000, "ஒன்றரை": 1.5,
               "irubathayiram": 20000, "irupathayiram": 20000,
               "muppathayiram": 30000, "paththayiram": 10000})
SCALES = {"k": 1000, "thousand": 1000, "lakh": 100000, "lakhs": 100000,
          "aayiram": 1000, "ayiram": 1000, "latcham": 100000, **TA_AMOUNTS}

def normalize_text(raw: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", raw.lower())
    text = re.sub(r"(\d+(?:\.\d+)?)\s*k\b", r"\1 k", text)
    tokens = TOKEN.findall(text)
    out = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        value = EN_NUM.get(token, TA_NUM.get(token))
        if token == "ஒரு" and not (i + 1 < len(tokens) and tokens[i + 1] in SCALES):
            value = None
        if re.fullmatch(r"\d+(?:\.\d+)?", token):
            value = float(token) if "." in token else int(token)
        if value is not None:
            if (token in EN_NUM and 20 <= value <= 90 and value % 10 == 0
                    and i + 1 < len(tokens) and 0 < EN_NUM.get(tokens[i + 1], 0) < 10):
                value += EN_NUM[tokens[i + 1]]
                i += 1
            if i + 1 < len(tokens) and tokens[i + 1] in SCALES:
                value *= SCALES[tokens[i + 1]]
                i += 1
            out.append(str(int(value)) if int(value) == value else str(value))
        elif token in {"சிட்டார்", "சிட்டர்", "சீட்டர்"} and out and out[-1] in {"1", "2", "3", "4", "5", "6", "7", "8"}:
            # A number followed by this spelling commonly refers to seating.
            out.append("seater")
        elif token in ROMAN_TAMIL:
            out.append(ROMAN_TAMIL[token])
        elif token in variants:
            out.append(variants[token])
        elif TAMIL.fullmatch(token):
            r = simple_roman(token)
            out.append(variants.get(r, r))
        elif re.fullmatch(r"[a-z]+", token) and len(token) >= 5 and token not in PROTECTED:
            candidates = [v for v in variants if v.isascii() and v.isalpha() and len(v) >= 5]
            match = process.extractOne(token, candidates, scorer=fuzz.ratio, score_cutoff=92)
            out.append(variants[match[0]] if match else token)
        elif re.fullmatch(r"[a-z]+(?:-[a-z]+)*|\d+(?:\.\d+)?", token):
            out.append(token)
        i += 1
    return _collapse_spoken_numbers(" ".join(out))


def _collapse_spoken_numbers(text: str) -> str:
    """Turn normalized English number phrases like 'twenty thousand' -> '20000'."""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        val = EN_NUM.get(tok)
        if val is not None and (i + 1 < len(tokens) and tokens[i + 1] in {"thousand", "lakh", "lakhs", "k", "seater"}):
            if 20 <= val <= 90 and val % 10 == 0 and i + 2 < len(tokens) and 0 < EN_NUM.get(tokens[i + 1], 0) < 10:
                val += EN_NUM[tokens[i + 1]]
                i += 1
            nxt = tokens[i + 1]
            if nxt in {"thousand", "k"}:
                out.append(str(val * 1000))
                i += 2
                continue
            if nxt in {"lakh", "lakhs"}:
                out.append(str(val * 100000))
                i += 2
                continue
            if nxt == "seater":
                out.append(f"{val}")
                out.append("seater")
                i += 2
                continue
        out.append(tok)
        i += 1
    return " ".join(out)

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for example in ["எனக்கு ஒரு சோபா வேணும் இருபதாயிரம் குள்ள",
                    "twenty k budget la kattil venum"]:
        print(normalize_text(example))

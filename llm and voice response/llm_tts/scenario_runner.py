"""Roadmap scenario runner for Person 2 (LLM + TTS).

Runs the 10 testing scenarios from the roadmap (plus 5 bonus regression
scenarios from the prompt lab) against the real :class:`llm_tts.llm.SalesLLM`
and :class:`llm_tts.tts.TTSService`, using
:class:`llm_tts.demo_session.ConversationSession` as a stand-in for Person 3's
retrieval + session memory.

For every turn it records the generated Tanglish reply, the deterministic play,
whether the grounding guard accepts the final reply, latency, repair/fallback
information, and (with ``--speak``) the synthesized WAV file.

Outputs
-------
* ``outputs/scenario_report.md``  human-readable report
* ``outputs/scenario_report.json`` raw results
* ``outputs/audio/scenarios/scenario_XX_turn_Y.wav`` when speaking

Usage::

    python -m llm_tts scenarios               # live LLM + voice
    python -m llm_tts scenarios --no-speak    # text only (faster)
    python -m llm_tts scenarios --only 5,8,10
"""
from __future__ import annotations

import dataclasses
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .config import LLMSettings, PROJECT_ROOT
from .demo_session import ConversationSession, SampleCatalogue
from .formatting import format_inr
from .guard import mentions_product, validate_reply
from .sales_play import REFUSAL_WORDS, analyse_turn

# ---------------------------------------------------------------------------
# Small check helpers
# ---------------------------------------------------------------------------

_CHEAP_SENTENCE_RE = re.compile(
    r"\b(?:cheap|cheaper|affordable|kammi|kuraivu|kuraiva|budget-friendly|budget friendly|low price|less price)\b"
)
_NEGATION_RE = re.compile(r"\b(?:illa|illai|illaye|illatha|not|no|none|edhuvum|edhum|onnum|venam|vendam|vendaam|never)\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PRICE_TOKEN_RE = re.compile(r"\d{1,2},\d{3}|\b\d{4,}\b")


def _has_any(text: str, words: tuple[str, ...] | list[str]) -> bool:
    low = (text or "").lower()
    return any(w in low for w in words)


def _claims_forbidden_cheaper(text: str, forbidden_names: list[str]) -> str | None:
    """Return a forbidden product name if it is presented as cheap in a non-negated sentence."""
    for sentence in _SENTENCE_SPLIT_RE.split(text or ""):
        s_low = sentence.lower()
        if not _CHEAP_SENTENCE_RE.search(s_low):
            continue
        if _NEGATION_RE.search(s_low):
            continue
        for name in forbidden_names:
            if name and mentions_product(sentence, name):
                return name
    return None


# Catalogue names / ids used by the checks (kept explicit so the expectations are readable).
METRO = "Metro Modern 3-Seater Sofa"
URBAN = "Urban Charcoal 3-Seater Sofa"
COZY = "Cozy Nest 3-Seater Sofa"
OCEAN = "Ocean Blue 3-Seater Sofa"
GRAND = "Grand Family 3-Seater Sofa"
SNUG = "Snug 2-Seater Loveseat"
SHEESHAM = "Sheesham Wood 6-Seater Dining Table"
COMPACT = "Compact 4-Seater Dining Table"


def _price_in(price: int, text: str) -> bool:
    plain = (text or "").replace(",", "")
    return format_inr(price) in (text or "") or str(int(price)) in plain


# ---------------------------------------------------------------------------
# Outcome records
# ---------------------------------------------------------------------------

@dataclass
class TurnOutcome:
    scenario_id: str
    turn_index: int
    user_text: str
    assistant_text: str = ""
    needs_clarification: bool = False
    play: str = ""
    retrieved_ids: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    final: dict[str, Any] = field(default_factory=dict)
    guard_ok: bool = True
    guard_issues: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def low(self) -> str:
        return (self.assistant_text or "").lower()

    @property
    def passed(self) -> bool:
        return all(bool(c.get("ok")) for c in self.checks)

    def mentions(self, name: str) -> bool:
        return mentions_product(self.assistant_text or "", name)

    def has_price(self, price: int) -> bool:
        return _price_in(price, self.assistant_text or "")

    @property
    def backend(self) -> str:
        return str(self.final.get("backend") or "")

    @property
    def first_pass(self) -> bool:
        """True when the streamed LLM reply was accepted without repair/fallback."""
        if self.play == "repeat":
            return self.backend == "guard"
        return (
            not self.final.get("used_fallback")
            and not self.final.get("repaired")
            and not self.final.get("guard_fallback")
            and self.backend not in {"", "fallback", "guard", "stream"}
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {
            "passed": self.passed,
            "first_pass": self.first_pass,
            "backend": self.backend,
        }


CheckFn = Callable[[TurnOutcome], bool]


# ---------------------------------------------------------------------------
# Scenario definitions (10 roadmap scenarios + 5 bonus regressions)
# ---------------------------------------------------------------------------

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "01", "roadmap": True, "title": "Vague request -> gather requirements",
        "requirement": "'Oru sofa venum' -> ask about seating preference without assuming a budget",
        "seed": {},
        "turns": [{
            "user_text": "Oru sofa venum",
            "expect_play": "clarify", "expect_needs": True,
            "checks": [
                ("asks_seating", lambda o: _has_any(o.low, ("seat", "seater"))),
                ("no_budget_assumption", lambda o: "budget" not in o.low),
                ("asks_question", lambda o: "?" in o.assistant_text),
            ],
        }],
    },
    {
        "id": "02", "roadmap": True, "title": "Budget -> confirm budget and ask seating",
        "requirement": "'20k kulla irukanum' -> budget captured, asks for seating before narrowing down",
        "seed": {"category": "sofa"},
        "turns": [{
            "user_text": "20k kulla irukanum",
            "expect_play": "clarify", "expect_needs": True,
            "checks": [
                ("acknowledges_budget", lambda o: "20,000" in o.assistant_text or "20000" in o.assistant_text),
                ("asks_seating", lambda o: _has_any(o.low, ("seat", "seater"))),
                ("asks_question", lambda o: "?" in o.assistant_text),
            ],
        }],
    },
    {
        "id": "03", "roadmap": True, "title": "Seating preference -> 3-seaters only",
        "requirement": "'Three seater venum' -> 3-seater recommendation (no 2-seater), exact price",
        "seed": {"category": "sofa", "budget": 20000},
        "turns": [{
            "user_text": "Three seater venum",
            "expect_play": "recommend", "expect_needs": False,
            "checks": [
                ("recommends_three_seater", lambda o: any(
                    (o.mentions(n) and o.has_price(p)) for n, p in ((COZY, 15499), (METRO, 18999), (OCEAN, 19999))
                )),
                ("no_two_seater_offer", lambda o: not o.mentions(SNUG) and not o.has_price(14999) and "2-seater" not in o.low),
            ],
        }],
    },
    {
        "id": "04", "roadmap": True, "title": "Style preference -> modern sofas",
        "requirement": "'Konjam modern-ah irukanum' -> modern 3-seater within budget",
        "seed": {"category": "sofa", "budget": 20000, "seating": 3, "current_product": "S3", "shown_products": ["S3"]},
        "turns": [{
            "user_text": "Konjam modern-ah irukanum",
            "expect_play": "recommend", "expect_needs": False,
            "checks": [
                ("recommends_modern", lambda o: any(
                    (o.mentions(n) and o.has_price(p)) for n, p in ((METRO, 18999), (OCEAN, 19999))
                )),
                ("acknowledges_style", lambda o: _has_any(o.low, ("modern", "style", "design"))),
            ],
        }],
    },
    {
        "id": "05", "roadmap": True, "title": "Too costly -> genuine cheaper alternative",
        "requirement": "'Idhu romba costly' -> offers a strictly cheaper sofa (Cozy Nest 15,499), never a costlier one as cheap",
        "seed": {"category": "sofa", "seating": 3, "budget": 20000, "current_product": "S1", "shown_products": ["S1"]},
        "turns": [{
            "user_text": "Idhu romba costly-ah irukku. Vera edhavadhu irukka?",
            "expect_play": "cheaper", "expect_needs": False,
            "checks": [
                ("names_cheaper_option", lambda o: o.mentions(COZY) and o.has_price(15499)),
                ("no_costlier_as_cheap", lambda o: _claims_forbidden_cheaper(o.assistant_text, [METRO, URBAN, OCEAN, GRAND]) is None),
            ],
        }],
    },
    {
        "id": "06", "roadmap": True, "title": "Another colour -> product reference resolved",
        "requirement": "'Vera colour la irukka?' -> resolves 'idhu' to the current product (Metro, grey) and offers other colours",
        "seed": {"category": "sofa", "current_product": "S1", "shown_products": ["S1"]},
        "turns": [{
            "user_text": "Idhu grey-la dhaan irukka? Vera colour la irukka?",
            "expect_play": "colour", "expect_needs": False,
            "checks": [
                ("offers_other_colour", lambda o: any(
                    (o.mentions(n) and o.has_price(p)) for n, p in ((OCEAN, 19999), (GRAND, 21999), (COZY, 15499), (URBAN, 24500))
                )),
                ("mentions_a_colour", lambda o: _has_any(o.low, ("blue", "beige", "brown", "charcoal", "black", "colours", "colours-la", "colour options"))),
            ],
        }],
    },
    {
        "id": "07", "roadmap": True, "title": "Bigger than current -> larger option",
        "requirement": "'Idha vida perusa edhavadhu?' -> compares with Snug 2-seater and offers a 3-seater with exact price",
        "seed": {"category": "sofa", "current_product": "L1", "shown_products": ["L1"]},
        "turns": [{
            "user_text": "Idha vida perusa edhavadhu irukka?",
            "expect_play": "larger", "expect_needs": False,
            "checks": [
                ("offers_bigger_sofa", lambda o: any(
                    (o.mentions(n) and o.has_price(p)) for n, p in ((GRAND, 21999), (OCEAN, 19999), (METRO, 18999), (COZY, 15499))
                )),
                ("mentions_size_upgrade", lambda o: _has_any(o.low, ("3-seater", "three seater", "3 seater", "periyadhu", "perusa", "bigger", "more seats"))),
            ],
        }],
    },
    {
        "id": "08", "roadmap": True, "title": "Recall earlier product",
        "requirement": "'Adhu venam, munnadi kaamicha model...' -> recalls Metro Modern 3-Seater Sofa (18,999) from context",
        "seed": {"category": "sofa", "current_product": "S2", "shown_products": ["S1", "S2"]},
        "turns": [{
            "user_text": "Adhu venam, munnadi kaamicha model nalla irundhuchu.",
            "expect_play": "recall", "expect_needs": False,
            "checks": [
                ("recalls_metro", lambda o: o.mentions(METRO) and o.has_price(18999)),
            ],
        }],
    },
    {
        "id": "09", "roadmap": True, "title": "Unclear speech -> ask to repeat",
        "requirement": "Unclear / empty speech -> politely ask the customer to repeat (no LLM call, no invented answer)",
        "seed": {},
        "turns": [
            {
                "user_text": "uhmm ... ka ... th ...",
                "expect_play": "repeat", "expect_needs": True,
                "checks": [
                    ("asks_to_repeat", lambda o: _has_any(o.low, ("puriyala", "repeat", "once more", "clear", "sollunga"))),
                    ("no_llm_call", lambda o: o.backend == "guard" and o.final.get("attempts") == 0),
                ],
            },
            {
                "user_text": "",
                "expect_play": "repeat", "expect_needs": True,
                "checks": [
                    ("asks_to_repeat_empty_speech", lambda o: _has_any(o.low, ("puriyala", "repeat", "once more", "clear", "sollunga"))),
                    ("no_llm_call", lambda o: o.backend == "guard" and o.final.get("attempts") == 0),
                ],
            },
        ],
    },
    {
        "id": "10", "roadmap": True, "title": "Product not found -> honest unavailability",
        "requirement": "'King size water bed venum. Irukka?' -> says it is not available, invents no product or price",
        "seed": {},
        "turns": [{
            "user_text": "Enakku oru king size water bed venum. Irukka?",
            "expect_play": "unavailable", "expect_needs": True,
            "checks": [
                ("says_not_available", lambda o: _has_any(o.low, REFUSAL_WORDS)),
                ("no_invented_price", lambda o: not _PRICE_TOKEN_RE.search(o.assistant_text)),
                ("no_parroting", lambda o: "enakku oru king size" not in o.low and "water bed venum" not in o.low),
                ("asks_follow_up", lambda o: "?" in o.assistant_text),
            ],
        }],
    },
    # ------------------------- bonus regression scenarios -------------------------
    {
        "id": "11", "roadmap": False, "title": "Too costly but NO cheaper option",
        "requirement": "Current product is already the cheapest -> honestly says no cheaper option, never labels a costlier one as cheap",
        "seed": {"category": "sofa", "seating": 3, "current_product": "S3", "shown_products": ["S3"]},
        "turns": [{
            "user_text": "Idhu romba costly-ah irukku. Vera edhavadhu irukka?",
            "expect_play": "no_cheaper", "expect_needs": True,
            "checks": [
                ("honest_no_cheaper", lambda o: _has_any(o.low, REFUSAL_WORDS)),
                ("no_costlier_as_cheap", lambda o: _claims_forbidden_cheaper(o.assistant_text, [COZY, METRO, OCEAN, GRAND, URBAN]) is None),
            ],
        }],
    },
    {
        "id": "12", "roadmap": False, "title": "Budget below every option",
        "requirement": "12k budget for a 3-seater -> says the cheapest (Cozy Nest 15,499) is above budget and asks about increasing it",
        "seed": {"category": "sofa", "seating": 3},
        "turns": [{
            "user_text": "12k kulla three seater sofa venum",
            "expect_play": "over_budget", "expect_needs": True,
            "checks": [
                ("names_cheapest_above_budget", lambda o: o.mentions(COZY) and o.has_price(15499)),
                ("honest_about_budget", lambda o: _has_any(o.low, REFUSAL_WORDS + ("above", "mela", "jaasti", "adhikam", "over", "increase", "kooda"))),
                ("asks_question", lambda o: "?" in o.assistant_text),
            ],
        }],
    },
    {
        "id": "13", "roadmap": False, "title": "Compare two dining tables",
        "requirement": "'Compare pannunga' -> mentions both Compact 4-Seater Dining Table and Sheesham Wood 6-Seater Dining Table",
        "seed": {"category": "dining table"},
        "turns": [{
            "user_text": "Indha rendu dining table-um compare pannunga.",
            "expect_play": "compare", "expect_needs": None,
            "checks": [
                ("mentions_both_products", lambda o: o.mentions(COMPACT) and o.mentions(SHEESHAM)),
                ("asks_preference", lambda o: "?" in o.assistant_text),
            ],
        }],
    },
    {
        "id": "14", "roadmap": False, "title": "Greeting",
        "requirement": "'Vanakkam' -> greets warmly as Anbu and asks what furniture the customer is looking for",
        "seed": {},
        "turns": [{
            "user_text": "Vanakkam",
            "expect_play": "greeting", "expect_needs": True,
            "checks": [
                ("greets_back", lambda o: _has_any(o.low, ("vanakkam", "hello", "hai", "hi ", "welcome"))),
                ("asks_what_they_need", lambda o: "?" in o.assistant_text and _has_any(o.low, ("sofa", "furniture", "venum", "thevai", "paakalaam", "help", "vaangi"))),
            ],
        }],
    },
    {
        "id": "15", "roadmap": False, "title": "Specific variant that exists",
        "requirement": "'6 seater dining table venum' -> recommends Sheesham Wood 6-Seater Dining Table (32,999) when it is in the catalogue",
        "seed": {},
        "turns": [{
            "user_text": "6 seater dining table venum",
            "expect_play": "recommend", "expect_needs": False,
            "checks": [
                ("names_sheesham", lambda o: o.mentions(SHEESHAM) and o.has_price(32999)),
            ],
        }],
    },
]


# ---------------------------------------------------------------------------
# Scenario execution
# ---------------------------------------------------------------------------

def _seed_session(session: ConversationSession, seed: dict[str, Any] | None) -> None:
    for key, value in (seed or {}).items():
        if key == "current_product":
            session.current_product = session.catalogue.get(value) if isinstance(value, str) else dict(value)
        elif key in ("previous_products", "shown_products"):
            items = [session.catalogue.get(v) if isinstance(v, str) else dict(v) for v in value]
            session.shown_products = [p for p in items if p]
        else:
            setattr(session, key, value)


def _global_checks(
    outcome: TurnOutcome,
    play: Any,
    text: str,
    ctx: dict[str, Any],
    products: list[dict[str, Any]],
    catalogue: SampleCatalogue,
    speak: bool,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    answer = outcome.assistant_text

    checks.append({"name": "guard_ok", "ok": bool(outcome.guard_ok),
                   "detail": "" if outcome.guard_ok else ", ".join(outcome.guard_issues)})
    checks.append({"name": "non_empty", "ok": bool(answer.strip()), "detail": "" if answer.strip() else "empty reply"})

    # no invented catalogue products (the guard cannot know names the model made up)
    allowed: set[str] = set()
    for p in list(products) + list(ctx.get("previous_products") or []):
        if isinstance(p, dict) and p.get("name"):
            allowed.add(str(p["name"]))
    cur = ctx.get("current_product")
    if isinstance(cur, dict) and cur.get("name"):
        allowed.add(str(cur["name"]))
    allowed.update(play.must_mention)
    allowed.update(play.allowed_products)
    fabricated = [
        str(p["name"]) for p in catalogue.all()
        if p.get("name") and str(p["name"]) not in allowed and mentions_product(answer, str(p["name"]))
    ]
    checks.append({"name": "no_fabricated_product", "ok": not fabricated,
                   "detail": ("mentioned: " + ", ".join(fabricated)) if fabricated else ""})

    if play.require_price is not None:
        ok = _price_in(int(play.require_price), answer)
        checks.append({"name": "exact_required_price", "ok": ok,
                       "detail": "" if ok else f"expected {format_inr(int(play.require_price))}"})

    if speak:
        audio_path = str(outcome.final.get("audio_path") or "")
        ok = bool(audio_path) and Path(audio_path).is_file() and float(outcome.final.get("audio_duration_s") or 0.0) > 0.2
        detail = "" if ok else (str(outcome.final.get("audio_error") or "no audio produced"))
        checks.append({"name": "audio_ok", "ok": ok, "detail": detail})
    return checks


def run_scenarios(
    llm: Any = None,
    tts: Any = None,
    speak: bool = False,
    scenario_filter: list[str] | None = None,
    audio_dir: str | Path | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the scenarios and return the report dictionary."""
    from .llm import SalesLLM
    from .streaming import StreamingVoicePipeline
    from .tts import get_default_tts

    if llm is None:
        llm = SalesLLM()
    if speak and tts is None:
        tts = get_default_tts()
    pipeline = StreamingVoicePipeline(llm=llm, tts=(tts if speak else None))
    catalogue = SampleCatalogue()
    audio_root = Path(audio_dir) if audio_dir else (PROJECT_ROOT / "outputs" / "audio" / "scenarios")
    if speak:
        audio_root.mkdir(parents=True, exist_ok=True)

    wanted = {str(s).strip() for s in (scenario_filter or []) if str(s).strip()}
    specs = [s for s in SCENARIOS if not wanted or s["id"] in wanted or s["id"].lstrip("0") in wanted]

    scenario_results: list[dict[str, Any]] = []
    for spec in specs:
        session = ConversationSession(catalogue)
        _seed_session(session, spec.get("seed"))
        turn_outcomes: list[TurnOutcome] = []
        if log:
            log(f"\n[{spec['id']}] {spec['title']}")
        for idx, turn in enumerate(spec["turns"], start=1):
            text: str = turn["user_text"]
            ctx, products = session.prepare(text)
            out_wav = audio_root / f"scenario_{spec['id']}_turn_{idx}.wav" if speak else None
            t0 = time.perf_counter()
            final = pipeline.reply_with_voice(text, ctx, products, output_path=out_wav)
            wall = time.perf_counter() - t0
            answer = str(final.get("assistant_text") or "")
            play = analyse_turn(text, ctx, products)
            guard = validate_reply(answer, play, text, ctx, products)

            outcome = TurnOutcome(
                scenario_id=spec["id"], turn_index=idx, user_text=text,
                assistant_text=answer,
                needs_clarification=bool(final.get("needs_clarification")),
                play=play.kind,
                retrieved_ids=[str(p.get("id")) for p in products if p.get("id") is not None],
                context=ctx, final=final, guard_ok=guard.ok, guard_issues=list(guard.issues),
                wall_s=round(wall, 3),
            )
            checks = _global_checks(outcome, play, text, ctx, products, catalogue, speak)
            if turn.get("expect_play") is not None:
                ok = outcome.play == turn["expect_play"]
                checks.append({"name": "play", "ok": ok, "detail": "" if ok else f"expected {turn['expect_play']}, got {outcome.play}"})
            if turn.get("expect_needs") is not None:
                ok = outcome.needs_clarification == bool(turn["expect_needs"])
                checks.append({"name": "needs_clarification", "ok": ok,
                               "detail": "" if ok else f"expected {turn['expect_needs']}, got {outcome.needs_clarification}"})
            for check_name, fn in turn.get("checks", []):
                try:
                    ok = bool(fn(outcome))
                    detail = ""
                except Exception as exc:  # a broken check is a failed check
                    ok = False
                    detail = f"check error: {type(exc).__name__}: {exc}"
                checks.append({"name": check_name, "ok": ok, "detail": detail})
            outcome.checks = checks
            turn_outcomes.append(outcome)
            session.record(text, answer)

            if log:
                status = "PASS" if outcome.passed else "FAIL"
                back = outcome.backend + (" (repaired)" if outcome.final.get("repaired") and not outcome.final.get("guard_fallback") else "")
                if outcome.final.get("guard_fallback") or outcome.final.get("used_fallback"):
                    back = "fallback"
                log(f"  turn {idx} [{status}] play={outcome.play} needs={outcome.needs_clarification} backend={back} {wall:.2f}s")
                log(f"    customer: {text or '(empty / unclear speech)'}")
                log(f"    assistant: {answer}")
                failed = [c for c in checks if not c["ok"]]
                if failed:
                    log("    failed checks: " + "; ".join(f"{c['name']} ({c['detail']})" if c["detail"] else c["name"] for c in failed))
                if speak:
                    log(f"    audio: {final.get('audio_path') or '(none)'} [{final.get('audio_backend') or '-'}, {final.get('audio_duration_s', 0):.2f}s]")

        passed = all(o.passed for o in turn_outcomes)
        scenario_results.append({
            "id": spec["id"], "roadmap": bool(spec["roadmap"]), "title": spec["title"],
            "requirement": spec["requirement"], "passed": passed,
            "turns": [o.to_dict() for o in turn_outcomes],
        })

    # ---- totals ------------------------------------------------------------------
    all_turns = [t for sc in scenario_results for t in sc["turns"]]
    n_scen = len(scenario_results)
    n_scen_pass = sum(1 for sc in scenario_results if sc["passed"])
    n_turn = len(all_turns)
    n_turn_pass = sum(1 for t in all_turns if t["passed"])
    n_checks = sum(len(t["checks"]) for t in all_turns)
    n_checks_pass = sum(1 for t in all_turns for c in t["checks"] if c["ok"])
    latencies = [float(t["final"].get("latency_s") or 0.0) for t in all_turns if t["play"] != "repeat"]
    walls = [float(t["wall_s"]) for t in all_turns]
    llm_turns = [t for t in all_turns if t["play"] != "repeat"]
    # First-pass rate is about LLM turns only; "repeat" turns never call the model.
    first_pass = sum(1 for t in llm_turns if t["first_pass"])

    settings = getattr(llm, "settings", None) or LLMSettings()
    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "backend": getattr(llm, "backend_name", type(llm).__name__),
        "model": Path(settings.model_path).name if settings.model_path else "",
        "prompt_variant": settings.prompt_variant,
        "guard_enabled": bool(settings.guard_enabled),
        "speak": bool(speak),
        "totals": {
            "scenarios": n_scen, "scenarios_passed": n_scen_pass,
            "turns": n_turn, "turns_passed": n_turn_pass,
            "checks": n_checks, "checks_passed": n_checks_pass,
            "llm_turns": len(llm_turns), "llm_first_pass": first_pass,
            "llm_repaired_or_fallback": len(llm_turns) - first_pass,
            "avg_llm_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "max_llm_latency_s": round(max(latencies), 3) if latencies else 0.0,
            "avg_wall_s": round(sum(walls) / len(walls), 3) if walls else 0.0,
            "audio_files": sum(1 for t in all_turns if t["final"].get("audio_path")),
            "audio_backends": sorted({str(t["final"].get("audio_backend") or "") for t in all_turns if t["final"].get("audio_backend")}),
        },
        "scenarios": scenario_results,
    }
    return report


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_markdown(report: dict[str, Any]) -> str:
    t = report["totals"]
    lines: list[str] = []
    lines.append("# Person 2 scenario report - Tanglish sales assistant (LLM + TTS)")
    lines.append("")
    lines.append(f"- Generated: {report['generated_at']}")
    lines.append(f"- LLM backend: `{report['backend']}` | model: `{report['model']}` | prompt variant: `{report['prompt_variant']}` | guard: `{report['guard_enabled']}`")
    lines.append(f"- Voice output: {'enabled' if report['speak'] else 'disabled (text only)'}"
                 + (f" | TTS backend(s) used: {', '.join(t['audio_backends'])}" if report["speak"] and t["audio_backends"] else ""))
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Scenarios passed: **{t['scenarios_passed']}/{t['scenarios']}**")
    lines.append(f"- Turns passed: **{t['turns_passed']}/{t['turns']}** | checks passed: **{t['checks_passed']}/{t['checks']}**")
    lines.append(f"- LLM turns accepted on first attempt: **{t['llm_first_pass']}/{t['llm_turns']}** "
                 f"(repaired by guard retry or replaced by rule-based fallback: {t['llm_repaired_or_fallback']})")
    lines.append(f"- LLM latency: avg **{t['avg_llm_latency_s']:.2f} s**, max **{t['max_llm_latency_s']:.2f} s** | "
                 f"avg end-to-end turn incl. voice: {t['avg_wall_s']:.2f} s")
    if report["speak"]:
        lines.append(f"- WAV replies produced: {t['audio_files']}/{t['turns']}")
    lines.append("")
    lines.append("| # | Scenario | Roadmap requirement | Turns | Checks | Result | Reply backend(s) | Avg latency (s) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sc in report["scenarios"]:
        turns = sc["turns"]
        n_ok = sum(1 for tt in turns if tt["passed"])
        checks_ok = sum(1 for tt in turns for c in tt["checks"] if c["ok"])
        checks_all = sum(len(tt["checks"]) for tt in turns)
        backends = []
        for tt in turns:
            label = str(tt["final"].get("backend") or "-")
            if tt["final"].get("guard_fallback") or tt["final"].get("used_fallback"):
                label = "fallback"
            elif tt["final"].get("repaired"):
                label = f"{label} + retry"
            if label not in backends:
                backends.append(label)
        avg_lat = sum(float(tt["final"].get("latency_s") or 0.0) for tt in turns) / max(1, len(turns))
        tag = "" if sc["roadmap"] else " (bonus)"
        lines.append(
            f"| {sc['id']} | {sc['title']}{tag} | {sc['requirement']} | {n_ok}/{len(turns)} | {checks_ok}/{checks_all} | "
            f"{'PASS' if sc['passed'] else 'FAIL'} | {', '.join(backends)} | {avg_lat:.2f} |"
        )
    lines.append("")
    lines.append("## Scenario details")
    for sc in report["scenarios"]:
        tag = "roadmap" if sc["roadmap"] else "bonus"
        lines.append("")
        lines.append(f"### {sc['id']} - {sc['title']} ({tag}) - {'PASS' if sc['passed'] else 'FAIL'}")
        lines.append("")
        lines.append(f"*Requirement:* {sc['requirement']}")
        for tt in sc["turns"]:
            f = tt["final"]
            back = str(f.get("backend") or "-")
            notes: list[str] = []
            if f.get("repaired"):
                notes.append("guard retry")
            if f.get("guard_fallback") or f.get("used_fallback"):
                notes.append("rule-based fallback")
            if f.get("rejected"):
                notes.append("rejected: " + "; ".join(",".join(r) for r in f["rejected"]))
            if notes:
                back += " (" + ", ".join(notes) + ")"
            latency = f.get("latency_s")
            lat_txt = f"{float(latency):.2f} s" if isinstance(latency, (int, float)) else "-"
            ft = f.get("first_token_s")
            ft_txt = f", first token {float(ft):.2f} s" if isinstance(ft, (int, float)) else ""
            lines.append("")
            lines.append(f"**Turn {tt['turn_index']}** - play `{tt['play']}` | needs_clarification `{tt['needs_clarification']}` | "
                         f"retrieved `{', '.join(tt['retrieved_ids']) or '(none)'}` | backend `{back}` | LLM {lat_txt}{ft_txt} | wall {tt['wall_s']:.2f} s")
            lines.append("")
            lines.append(f"- Customer: \"{tt['user_text'] or '(empty / unclear speech)'}\"")
            lines.append(f"- Assistant: **{tt['assistant_text']}**")
            if report["speak"]:
                if f.get("audio_path"):
                    lines.append(f"- Audio: `{f['audio_path']}` ({f.get('audio_backend')}, {float(f.get('audio_duration_s') or 0):.2f} s, "
                                 f"{len(f.get('sentences') or [])} sentence(s), merged={f.get('merged')})")
                else:
                    lines.append(f"- Audio: none ({f.get('audio_error') or 'TTS disabled'})")
            lines.append("- Checks: " + " | ".join(
                f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}" + (f" [{c['detail']}]" if (c["detail"] and not c["ok"]) else "")
                for c in tt["checks"]
            ))
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict[str, Any], md_path: str | Path | None = None, json_path: str | Path | None = None) -> tuple[Path, Path]:
    md = Path(md_path) if md_path else PROJECT_ROOT / "outputs" / "scenario_report.md"
    js = Path(json_path) if json_path else md.with_suffix(".json")
    md.parent.mkdir(parents=True, exist_ok=True)
    js.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render_markdown(report), encoding="utf-8")
    js.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return md, js


__all__ = [
    "SCENARIOS",
    "TurnOutcome",
    "render_markdown",
    "run_scenarios",
    "write_report",
]

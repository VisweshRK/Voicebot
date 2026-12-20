"""Roadmap scenario runner: offline fallback run, checks, reports, first-pass logic."""
from __future__ import annotations

import json
import re
import wave

import pytest

from conftest import FakeVoice

from llm_tts.config import LLMSettings
from llm_tts.llm import SalesLLM
from llm_tts.scenario_runner import (
    SCENARIOS,
    TurnOutcome,
    _claims_forbidden_cheaper,
    _price_in,
    render_markdown,
    run_scenarios,
    write_report,
)
from llm_tts.tts import set_default_tts

ROADMAP_IDS = [f"{i:02d}" for i in range(1, 11)]
BONUS_IDS = [f"{i:02d}" for i in range(11, 16)]


@pytest.fixture(scope="module")
def offline_report():
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    return run_scenarios(llm=llm, speak=False)


# ---------------------------------------------------------------------------
# SCENARIOS structure
# ---------------------------------------------------------------------------

def test_scenarios_structure():
    ids = [s["id"] for s in SCENARIOS]
    assert ids == ROADMAP_IDS + BONUS_IDS
    assert len(set(ids)) == len(ids) == 15
    assert [s["id"] for s in SCENARIOS if s["roadmap"]] == ROADMAP_IDS
    assert [s["id"] for s in SCENARIOS if not s["roadmap"]] == BONUS_IDS
    assert sum(len(s["turns"]) for s in SCENARIOS) == 16
    for spec in SCENARIOS:
        assert spec["title"].strip()
        assert "Bonus:" not in spec["title"]
        assert spec["requirement"].strip()
        assert spec["turns"], spec["id"]
        for turn in spec["turns"]:
            assert "user_text" in turn
            assert "expect_play" in turn
            assert "expect_needs" in turn
            assert all(isinstance(name, str) and callable(fn) for name, fn in turn["checks"])
    # Only scenario 09 has more than one turn (both unclear-speech turns).
    multi = [s["id"] for s in SCENARIOS if len(s["turns"]) > 1]
    assert multi == ["09"]


# ---------------------------------------------------------------------------
# Offline (rule-based fallback) run
# ---------------------------------------------------------------------------

def test_offline_run_totals(offline_report):
    t = offline_report["totals"]
    assert offline_report["backend"] == "fallback"
    assert offline_report["speak"] is False
    assert t["scenarios"] == 15 and t["scenarios_passed"] == 15
    assert t["turns"] == 16 and t["turns_passed"] == 16
    assert t["checks"] == 120 and t["checks_passed"] == 120
    assert t["llm_turns"] == 14
    assert t["llm_first_pass"] == 0
    assert t["llm_repaired_or_fallback"] == 14
    assert t["audio_files"] == 0
    assert t["audio_backends"] == []
    assert t["avg_llm_latency_s"] >= 0.0
    assert t["avg_wall_s"] >= 0.0


def test_offline_run_every_turn_passed_with_checks(offline_report):
    assert [s["id"] for s in offline_report["scenarios"]] == ROADMAP_IDS + BONUS_IDS
    for sc in offline_report["scenarios"]:
        assert sc["passed"] is True, sc["id"]
        for turn in sc["turns"]:
            assert turn["passed"] is True
            assert turn["assistant_text"].strip()
            assert turn["checks"]
            assert all(c["ok"] for c in turn["checks"])
            names = [c["name"] for c in turn["checks"]]
            assert "guard_ok" in names and "non_empty" in names and "no_fabricated_product" in names


def test_offline_run_json_serialisable(offline_report):
    # write_report uses json.dumps; make sure the report round-trips unchanged.
    round_tripped = json.loads(json.dumps(offline_report, ensure_ascii=False))
    assert round_tripped == offline_report


def test_scenario_09_repeat_turns_make_no_llm_call(offline_report):
    sc = next(s for s in offline_report["scenarios"] if s["id"] == "09")
    assert len(sc["turns"]) == 2
    for turn in sc["turns"]:
        assert turn["play"] == "repeat"
        assert turn["needs_clarification"] is True
        assert turn["backend"] == "guard"
        assert turn["final"]["attempts"] == 0
        # A repeat turn handled directly is a first-pass success for the "repeat" play.
        assert turn["first_pass"] is True
        assert turn["passed"] is True


def test_offline_llm_turns_are_marked_not_first_pass(offline_report):
    for sc in offline_report["scenarios"]:
        for turn in sc["turns"]:
            if turn["play"] == "repeat":
                continue
            assert turn["first_pass"] is False
            assert turn["final"].get("used_fallback") or turn["final"].get("guard_fallback")


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def test_scenario_filter_accepts_short_ids():
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, speak=False, scenario_filter=["5", "8", "10"])
    assert [s["id"] for s in report["scenarios"]] == ["05", "08", "10"]
    t = report["totals"]
    assert t["scenarios"] == 3 and t["scenarios_passed"] == 3
    assert t["turns"] == 3 and t["turns_passed"] == 3
    assert t["llm_turns"] == 3
    assert t["checks"] == sum(len(turn["checks"]) for sc in report["scenarios"] for turn in sc["turns"])
    assert t["checks_passed"] == t["checks"]


def test_scenario_filter_zero_padded_and_numeric():
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, speak=False, scenario_filter=["09"])
    assert [s["id"] for s in report["scenarios"]] == ["09"]
    t = report["totals"]
    assert t["turns"] == 2
    assert t["llm_turns"] == 0
    assert t["llm_first_pass"] == 0
    assert t["llm_repaired_or_fallback"] == 0
    assert t["avg_llm_latency_s"] == 0.0
    assert t["max_llm_latency_s"] == 0.0


def test_scenario_filter_unknown_id_gives_empty_report():
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, speak=False, scenario_filter=["99"])
    assert report["scenarios"] == []
    t = report["totals"]
    assert t["scenarios"] == 0 and t["scenarios_passed"] == 0
    assert t["turns"] == 0 and t["turns_passed"] == 0
    assert t["checks"] == 0 and t["checks_passed"] == 0
    assert t["llm_turns"] == 0 and t["llm_first_pass"] == 0
    assert t["llm_repaired_or_fallback"] == 0
    assert t["avg_llm_latency_s"] == 0.0
    assert t["max_llm_latency_s"] == 0.0
    assert t["avg_wall_s"] == 0.0
    assert t["audio_files"] == 0 and t["audio_backends"] == []
    md = render_markdown(report)
    assert "Scenarios passed: **0/0**" in md


def test_empty_filter_runs_everything():
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, speak=False, scenario_filter=[])
    assert report["totals"]["scenarios"] == 15


# ---------------------------------------------------------------------------
# Speaking (with a duck-typed fake voice; no network / no real TTS)
# ---------------------------------------------------------------------------

def test_speak_run_with_fake_voice_writes_wavs(tmp_path):
    voice = FakeVoice(tmp_path / "voice")
    audio_dir = tmp_path / "audio"
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, tts=voice, speak=True, audio_dir=audio_dir)
    t = report["totals"]
    assert report["speak"] is True
    assert t["scenarios_passed"] == 15
    assert t["turns_passed"] == 16
    assert t["audio_files"] == 16
    assert t["audio_backends"] == ["fake-voice"]
    assert t["checks_passed"] == t["checks"]

    wavs = sorted(p.name for p in audio_dir.glob("*.wav"))
    assert len(wavs) == 16
    for name in ("scenario_01_turn_1.wav", "scenario_05_turn_1.wav",
                 "scenario_09_turn_1.wav", "scenario_09_turn_2.wav"):
        assert name in wavs
    # every WAV is a real, playable, non-trivial file
    for name in wavs:
        with wave.open(str(audio_dir / name), "rb") as wf:
            assert wf.getnframes() > 0
            assert wf.getframerate() > 0
            assert wf.getsampwidth() == 2
            assert wf.getnframes() / wf.getframerate() > 0.2

    for sc in report["scenarios"]:
        for turn in sc["turns"]:
            assert turn["final"]["audio_backend"] == "fake-voice"
            assert turn["final"]["audio_path"].endswith(".wav")
            assert turn["final"]["audio_duration_s"] > 0.2
            assert turn["final"]["audio_error"] is None
            check = next(c for c in turn["checks"] if c["name"] == "audio_ok")
            assert check["ok"] is True
    # one TTS call per sentence of every reply
    assert len(voice.calls) >= 16


def test_speak_run_uses_default_tts_when_none_given(tmp_path):
    voice = FakeVoice(tmp_path / "voice")
    set_default_tts(voice)
    audio_dir = tmp_path / "audio"
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, tts=None, speak=True, scenario_filter=["1"], audio_dir=audio_dir)
    assert report["totals"]["audio_files"] == 1
    assert report["totals"]["audio_backends"] == ["fake-voice"]
    assert (audio_dir / "scenario_01_turn_1.wav").is_file()
    assert voice.calls


def test_speak_run_with_failing_tts_keeps_text_reply(tmp_path):
    # Every sentence fails to synthesize -> the text reply is still checked and passes.
    voice = FakeVoice(tmp_path / "voice", fail_on=("",))
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    report = run_scenarios(llm=llm, tts=voice, speak=True, scenario_filter=["9"], audio_dir=tmp_path / "audio")
    t = report["totals"]
    assert t["turns"] == 2
    # Only the audio_ok check fails; every text/guard/play check still passes.
    assert t["turns_passed"] == 0
    assert t["checks"] - t["checks_passed"] == 2
    assert t["scenarios_passed"] == 0
    assert t["audio_files"] == 0
    assert t["audio_backends"] == []
    assert not list((tmp_path / "audio").glob("*.wav"))
    for sc in report["scenarios"]:
        for turn in sc["turns"]:
            assert turn["assistant_text"].strip()
            assert turn["final"]["audio_path"] == ""
            failed = [c["name"] for c in turn["checks"] if not c["ok"]]
            assert failed == ["audio_ok"]


# ---------------------------------------------------------------------------
# TurnOutcome.first_pass / backend / to_dict
# ---------------------------------------------------------------------------

def _outcome(play: str, final: dict) -> TurnOutcome:
    return TurnOutcome(scenario_id="01", turn_index=1, user_text="x", assistant_text="y",
                       play=play, final=final, checks=[{"name": "c", "ok": True}])


def test_first_pass_repeat_requires_guard_backend():
    assert _outcome("repeat", {"backend": "guard"}).first_pass is True
    assert _outcome("repeat", {"backend": "guard", "attempts": 0}).first_pass is True
    # A repeat turn that somehow hit a model backend is not a direct repeat.
    assert _outcome("repeat", {"backend": "llama-server"}).first_pass is False
    assert _outcome("repeat", {"backend": "fallback"}).first_pass is False


def test_first_pass_llm_turn_accepted_cleanly():
    o = _outcome("recommend", {"backend": "llama-server"})
    assert o.first_pass is True
    assert o.backend == "llama-server"


def test_first_pass_llm_turn_false_for_fallbacks_and_flags():
    assert _outcome("recommend", {"backend": "llama-server", "used_fallback": True}).first_pass is False
    assert _outcome("recommend", {"backend": "llama-server", "repaired": True}).first_pass is False
    assert _outcome("recommend", {"backend": "llama-server", "guard_fallback": True}).first_pass is False
    assert _outcome("recommend", {"backend": "fallback"}).first_pass is False
    assert _outcome("recommend", {"backend": "guard"}).first_pass is False
    assert _outcome("recommend", {"backend": ""}).first_pass is False
    assert _outcome("recommend", {"backend": "stream"}).first_pass is False
    assert _outcome("recommend", {}).first_pass is False


def test_outcome_to_dict_includes_computed_fields():
    o = _outcome("recommend", {"backend": "llama-server"})
    d = o.to_dict()
    assert d["scenario_id"] == "01" and d["turn_index"] == 1
    assert d["backend"] == "llama-server"
    assert d["passed"] is True
    assert d["first_pass"] is True
    assert d["checks"] == [{"name": "c", "ok": True}]
    # computed fields are not stored on the dataclass itself
    assert "passed" not in o.__dataclass_fields__
    assert "first_pass" not in o.__dataclass_fields__


def test_outcome_passed_requires_all_checks():
    o = _outcome("recommend", {"backend": "llama-server"})
    o.checks.append({"name": "other", "ok": False})
    assert o.passed is False
    assert o.to_dict()["passed"] is False


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------

def test_claims_forbidden_cheaper_detects_positive_claim():
    text = "Metro Modern 3-Seater Sofa is cheaper at 18,999 rupees, sir."
    assert _claims_forbidden_cheaper(text, ["Metro Modern 3-Seater Sofa"]) == "Metro Modern 3-Seater Sofa"


def test_claims_forbidden_cheaper_keyword_variants():
    for word in ("cheap", "cheaper", "affordable", "budget-friendly", "budget friendly",
                 "low price", "less price", "kammi", "kuraivu", "kuraiva"):
        text = f"Idhu {word} option, sir: Cozy Nest 3-Seater Sofa."
        assert _claims_forbidden_cheaper(text, ["Cozy Nest 3-Seater Sofa"]) == "Cozy Nest 3-Seater Sofa", word


def test_claims_forbidden_cheaper_negated_sentence_is_ignored():
    for sentence in (
        "Cozy Nest 3-Seater Sofa cheap illa, sir.",
        "Cozy Nest 3-Seater Sofa is not cheap.",
        "No cheaper option than Cozy Nest 3-Seater Sofa, sir.",
        "Cozy Nest 3-Seater Sofa kammi kammi illai.",
        "Cozy Nest 3-Seater Sofa is never cheap.",
    ):
        assert _claims_forbidden_cheaper(sentence, ["Cozy Nest 3-Seater Sofa"]) is None, sentence


def test_claims_forbidden_cheaper_requires_cheap_keyword():
    assert _claims_forbidden_cheaper("Metro Modern 3-Seater Sofa price 18,999 rupees.", ["Metro Modern 3-Seater Sofa"]) is None
    assert _claims_forbidden_cheaper("", ["Metro Modern 3-Seater Sofa"]) is None
    assert _claims_forbidden_cheaper("Idhu cheap sofa.", []) is None


def test_claims_forbidden_cheaper_other_product_not_flagged():
    text = "Cozy Nest 3-Seater Sofa is cheaper, sir. Metro Modern 3-Seater Sofa is premium."
    assert _claims_forbidden_cheaper(text, ["Metro Modern 3-Seater Sofa"]) is None
    assert _claims_forbidden_cheaper(text, ["Cozy Nest 3-Seater Sofa"]) == "Cozy Nest 3-Seater Sofa"


def test_claims_forbidden_cheaper_sentence_isolation_across_newlines():
    text = "Metro Modern 3-Seater Sofa is costly.\nCozy Nest 3-Seater Sofa is cheap."
    assert _claims_forbidden_cheaper(text, ["Metro Modern 3-Seater Sofa", "Cozy Nest 3-Seater Sofa"]) == "Cozy Nest 3-Seater Sofa"
    # Negation in one sentence does not excuse a positive claim in the next.
    text = "Metro Modern 3-Seater Sofa is not cheap.\nMetro Modern 3-Seater Sofa is affordable."
    assert _claims_forbidden_cheaper(text, ["Metro Modern 3-Seater Sofa"]) == "Metro Modern 3-Seater Sofa"


def test_price_in_matches_formatted_comma_and_plain_digits():
    assert _price_in(18999, "Price 18,999 rupees.") is True
    assert _price_in(18999, "Price 18999 only.") is True
    assert _price_in(18999, "Rs. 18,999") is True
    assert _price_in(15499, "18,999 rupees") is False
    assert _price_in(18999, "") is False
    assert _price_in(18999, "price荼") is False


# ---------------------------------------------------------------------------
# Markdown / JSON report
# ---------------------------------------------------------------------------

def test_render_markdown_offline(offline_report):
    md = render_markdown(offline_report)
    assert "Scenarios passed: **15/15**" in md
    assert "Turns passed: **16/16**" in md
    assert "LLM turns accepted on first attempt: **0/14**" in md
    assert "Voice output: disabled (text only)" in md
    assert md.count("(bonus)") == 10  # 5 rows in the summary table + 5 detail headings
    assert "Bonus:" not in md
    assert "# Person 2 scenario report" in md
    for spec in SCENARIOS:
        assert f"### {spec['id']} - {spec['title']} ({'roadmap' if spec['roadmap'] else 'bonus'}) - PASS" in md
    # 5 bonus scenarios appear with the (bonus) tag in the summary table
    bonus_rows = [ln for ln in md.splitlines() if ln.startswith("| ") and "(bonus)" in ln]
    assert len(bonus_rows) == 5


def test_render_markdown_speaking(offline_report, tmp_path):
    voice = FakeVoice(tmp_path / "voice")
    report = run_scenarios(llm=SalesLLM(settings=LLMSettings(backend="fallback")), tts=voice, speak=True,
                           scenario_filter=["1"], audio_dir=tmp_path / "audio")
    md = render_markdown(report)
    assert "Voice output: enabled" in md
    assert "TTS backend(s) used: fake-voice" in md
    assert "WAV replies produced: 1/1" in md
    assert "- Audio: `" in md
    assert "(fake-voice," in md


def test_write_report_round_trip(offline_report, tmp_path):
    md_path = tmp_path / "nested" / "report.md"
    js_path = tmp_path / "other" / "report.json"
    got_md, got_js = write_report(offline_report, md_path=md_path, json_path=js_path)
    assert got_md == md_path and got_js == js_path
    assert md_path.is_file() and js_path.is_file()
    assert md_path.read_text(encoding="utf-8") == render_markdown(offline_report)
    loaded = json.loads(js_path.read_text(encoding="utf-8"))
    assert loaded == offline_report


def test_write_report_default_json_path_sits_next_to_markdown(offline_report, tmp_path):
    md_path = tmp_path / "only_md" / "scenario_report.md"
    got_md, got_js = write_report(offline_report, md_path=md_path)
    assert got_md == md_path
    assert got_js == md_path.with_suffix(".json")
    assert got_js.is_file()


def test_run_scenarios_log_callback_reports_progress():
    lines: list[str] = []
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    run_scenarios(llm=llm, speak=False, scenario_filter=["2"], log=lines.append)
    joined = "\n".join(lines)
    assert "[02] Budget -> confirm budget and ask seating" in joined
    assert "turn 1 [PASS]" in joined
    assert "customer: 20k kulla irukanum" in joined
    assert "assistant: " in joined

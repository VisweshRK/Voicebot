"""Regression tests for Anbu bug fixes and conversation intelligence improvements."""
from __future__ import annotations

import argparse
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_tts.__main__ import _play, cmd_chat
from llm_tts.config import LLMSettings
from llm_tts.demo_session import ConversationSession, SampleCatalogue
from llm_tts.intent import (
    INTENT_ALTERNATIVES,
    INTENT_COMPARISON,
    INTENT_MEMORY_RECALL,
    INTENT_ORDER_TRACKING,
    INTENT_PREFERENCE_UPDATE,
    INTENT_PRODUCT_DETAIL,
    INTENT_PRODUCT_DISCOVERY,
    classify_intent,
)
from llm_tts.llm import SalesLLM
from llm_tts.prompt import format_context
from llm_tts.sales_play import analyse_turn


def _make_dummy_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return path


def test_required_multi_turn_conversation():
    session = ConversationSession()
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))

    # Turn 1: no budget assumption
    ctx, prods = session.prepare("Enakku oru sofa venum")
    assert session.conversation_intent == INTENT_PRODUCT_DISCOVERY
    assert prods == []
    assert ctx["customer_preferences"]["category"] == "sofa"
    assert ctx["customer_preferences"]["budget"] is None
    assert ctx["customer_preferences"]["seating_capacity"] is None
    r1 = llm.generate_reply_detailed("Enakku oru sofa venum", ctx, prods)
    assert "budget" not in r1.reply.assistant_text.lower()
    assert "2-seater" in r1.reply.assistant_text.lower()
    assert "3-seater" in r1.reply.assistant_text.lower()
    session.record("Enakku oru sofa venum", r1.reply.assistant_text)

    # Turn 2: budget stored, does not prematurely recommend L1 (2-seater)
    ctx, prods = session.prepare("Budget 20000 kulla")
    assert session.conversation_intent == INTENT_PREFERENCE_UPDATE
    assert ctx["customer_preferences"]["budget"] == 20000
    assert ctx["customer_preferences"]["seating_capacity"] is None
    assert prods == []
    r2 = llm.generate_reply_detailed("Budget 20000 kulla", ctx, prods)
    assert "20,000" in r2.reply.assistant_text
    assert "snug" not in r2.reply.assistant_text.lower()
    assert r2.reply.needs_clarification is True
    session.record("Budget 20000 kulla", r2.reply.assistant_text)

    # Turn 3: memory recall answers directly from state, no product retrieval
    ctx, prods = session.prepare("En budget evlo sonnen?")
    assert session.conversation_intent == INTENT_MEMORY_RECALL
    assert prods == []
    r3 = llm.generate_reply_detailed("En budget evlo sonnen?", ctx, prods)
    assert r3.reply.assistant_text == "Neenga 20,000 rupees budget sonneenga sir!"
    assert r3.backend == "state"
    session.record("En budget evlo sonnen?", r3.reply.assistant_text)

    # Turn 4: seating updated to 3 -> searches catalogue with confirmed prefs
    ctx, prods = session.prepare("3 seater venum")
    assert session.conversation_intent == INTENT_PREFERENCE_UPDATE
    assert ctx["customer_preferences"]["seating_capacity"] == 3
    assert [p["id"] for p in prods] == ["S3", "S1", "S4"]
    r4 = llm.generate_reply_detailed("3 seater venum", ctx, prods)
    assert "Cozy Nest 3-Seater Sofa" in r4.reply.assistant_text
    assert "15,499" in r4.reply.assistant_text
    assert "2-seater" not in r4.reply.assistant_text.lower()
    session.record("3 seater venum", r4.reply.assistant_text)

    # Preferences must NOT be polluted by the recommended product (brown/fabric)
    prefs = session.context()["customer_preferences"]
    assert prefs["colour"] is None
    assert prefs["material"] is None
    assert prefs["style"] is None
    assert session.current_product["id"] == "S3"

    # Turn 5: product detail answers with actual price of current product
    ctx, prods = session.prepare("Indha sofa price evlo?")
    assert session.conversation_intent == INTENT_PRODUCT_DETAIL
    assert [p["id"] for p in prods] == ["S3"]
    r5 = llm.generate_reply_detailed("Indha sofa price evlo?", ctx, prods)
    assert r5.backend == "state"
    assert "Cozy Nest 3-Seater Sofa" in r5.reply.assistant_text
    assert "15,499" in r5.reply.assistant_text
    session.record("Indha sofa price evlo?", r5.reply.assistant_text)

    # Turn 6: alternatives excludes current product (S3)
    ctx, prods = session.prepare("Vera options irukka?")
    assert session.conversation_intent == INTENT_ALTERNATIVES
    assert "S3" not in [p["id"] for p in prods]
    assert [p["id"] for p in prods] == ["S1", "S4"]
    r6 = llm.generate_reply_detailed("Vera options irukka?", ctx, prods)
    assert "Metro Modern 3-Seater Sofa" in r6.reply.assistant_text
    assert "Cozy Nest 3-Seater Sofa" not in r6.reply.assistant_text
    session.record("Vera options irukka?", r6.reply.assistant_text)


def test_structured_context_and_prompt_formatting():
    session = ConversationSession()
    ctx, _ = session.prepare("Oru sofa venum")
    assert set(ctx.keys()) == {
        "customer_preferences",
        "current_product",
        "previous_products",
        "conversation_intent",
    }
    assert set(ctx["customer_preferences"].keys()) == {
        "category",
        "budget",
        "seating_capacity",
        "colour",
        "material",
        "style",
    }
    rendered = format_context(ctx)
    assert rendered == "- Category: sofa"
    assert "customer_preferences" not in rendered
    assert "conversation_intent" not in rendered


def test_all_seven_intents_classified():
    ctx = {"customer_preferences": {"category": "sofa", "budget": 20000}, "current_product": {"id": "S3"}}
    assert classify_intent("Enakku oru sofa venum", {}) == INTENT_PRODUCT_DISCOVERY
    assert classify_intent("Budget 20000 kulla", ctx) == INTENT_PREFERENCE_UPDATE
    assert classify_intent("En budget evlo sonnen?", ctx) == INTENT_MEMORY_RECALL
    assert classify_intent("Indha sofa price evlo?", ctx) == INTENT_PRODUCT_DETAIL
    assert classify_intent("Compare pannunga dining table", ctx) == INTENT_COMPARISON
    assert classify_intent("Vera options irukka?", ctx) == INTENT_ALTERNATIVES
    assert classify_intent("Order eppo varum?", ctx) == INTENT_ORDER_TRACKING


def test_play_handles_missing_and_valid_wav(tmp_path, capsys):
    assert _play("") is False
    assert "no audio" in capsys.readouterr().out.lower()

    missing = tmp_path / "does_not_exist.wav"
    assert _play(str(missing)) is False
    assert "missing" in capsys.readouterr().out.lower()

    wav = _make_dummy_wav(tmp_path / "ok.wav")
    with patch("winsound.PlaySound") as mock_play:
        assert _play(str(wav)) is True
        mock_play.assert_called_once()


def test_chat_speak_auto_plays_without_play_flag(tmp_path):
    wav = _make_dummy_wav(tmp_path / "reply.wav")

    class FakePipeline:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, text, ctx, products, output_path=None, voice=None):
            yield {"type": "token", "text": "Vanakkam sir!"}
            yield {
                "type": "final",
                "assistant_text": "Vanakkam sir!",
                "needs_clarification": True,
                "backend": "fallback",
                "play": "greeting",
                "latency_s": 0.01,
                "audio_path": str(wav),
                "audio_backend": "edge-tts",
                "audio_duration_s": 1.0,
            }

    args = argparse.Namespace(speak=True, voice=None, play=False, no_play=False)
    inputs = iter(["Vanakkam", "/exit"])
    with (
        patch("llm_tts.__main__._new_llm", return_value=object()),
        patch("llm_tts.__main__._shutdown_llm"),
        patch("llm_tts.streaming.StreamingVoicePipeline", FakePipeline),
        patch("llm_tts.tts.get_default_tts", return_value=object()),
        patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
        patch("llm_tts.__main__._play", return_value=True) as mock_play,
    ):
        rc = cmd_chat(args)
    assert rc == 0
    mock_play.assert_called_once_with(str(wav))


def test_chat_speak_no_play_skips_playback(tmp_path):
    wav = _make_dummy_wav(tmp_path / "reply.wav")

    class FakePipeline:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, text, ctx, products, output_path=None, voice=None):
            yield {"type": "token", "text": "Vanakkam sir!"}
            yield {
                "type": "final",
                "assistant_text": "Vanakkam sir!",
                "needs_clarification": True,
                "backend": "fallback",
                "play": "greeting",
                "latency_s": 0.01,
                "audio_path": str(wav),
                "audio_backend": "edge-tts",
                "audio_duration_s": 1.0,
            }

    args = argparse.Namespace(speak=True, voice=None, play=False, no_play=True)
    inputs = iter(["Vanakkam", "/exit"])
    with (
        patch("llm_tts.__main__._new_llm", return_value=object()),
        patch("llm_tts.__main__._shutdown_llm"),
        patch("llm_tts.streaming.StreamingVoicePipeline", FakePipeline),
        patch("llm_tts.tts.get_default_tts", return_value=object()),
        patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
        patch("llm_tts.__main__._play", return_value=True) as mock_play,
    ):
        rc = cmd_chat(args)
    assert rc == 0
    mock_play.assert_not_called()


def test_sales_play_does_not_recommend_before_seating_confirmed():
    cat = SampleCatalogue()
    products = cat.by_ids("L1", "S3", "S1")
    play = analyse_turn("Budget 20000 kulla", {"category": "sofa"}, products)
    assert play.kind == "clarify"
    assert play.needs_clarification is True
    assert "seating" in play.note.lower()


def test_out_of_scope_questions_redirect_politely_without_retrieval():
    from llm_tts.intent import INTENT_OUT_OF_SCOPE

    session = ConversationSession()
    session.seed(category="sofa", budget=20000, seating_capacity=3, style="modern")
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))

    for q in ("unaku thalapathy theriyuma", "cricket match yaaru jeicha", "weather epdi irukku"):
        ctx, prods = session.prepare(q)
        assert session.conversation_intent == INTENT_OUT_OF_SCOPE
        assert prods == []
        res = llm.generate_reply_detailed(q, ctx, prods)
        assert res.backend == "state"
        assert res.extra["play"] == "out_of_scope"
        assert "sofa" in res.reply.assistant_text.lower()
        assert "18,999" not in res.reply.assistant_text
        # Existing preferences stay intact
        assert ctx["customer_preferences"]["budget"] == 20000
        assert ctx["customer_preferences"]["seating_capacity"] == 3


def test_recommend_asks_room_decor_question_instead_of_generic_suit_aaguma():
    cat = SampleCatalogue()
    products = cat.by_ids("S1", "S4")
    ctx = {"customer_preferences": {"category": "sofa", "budget": 20000, "seating_capacity": 3, "style": "modern"}}
    play = analyse_turn("modern three seater option venum", ctx, products)
    assert play.kind == "recommend"
    assert "wall colour" in play.note.lower() or "tiles" in play.note.lower()

    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    res = llm.generate_reply_detailed("modern three seater option venum", ctx, products)
    assert "suit aaguma" not in res.reply.assistant_text.lower()
    assert "wall colour" in res.reply.assistant_text.lower() or "tiles" in res.reply.assistant_text.lower()


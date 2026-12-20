"""Live tests against the real local LLM (llama-server + Qwen3-1.7B).

Skipped by default.  Run with::

    $env:LLM_TTS_LIVE = "1"; .venv\\Scripts\\python.exe -m pytest -m live -q

The tests start the bundled llama-server through :class:`SalesLLM` if needed and
always stop it again in ``finally``.
"""
from __future__ import annotations

import os

import pytest

from llm_tts.llm import SalesLLM

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("LLM_TTS_LIVE") != "1",
        reason="live LLM tests are opt-in: set LLM_TTS_LIVE=1 (starts llama-server + Qwen3-1.7B)",
    ),
]

S1 = {"id": "S1", "name": "Metro Modern 3-Seater Sofa", "category": "sofa", "price": 18999, "colour": "grey",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}
S4 = {"id": "S4", "name": "Ocean Blue 3-Seater Sofa", "category": "sofa", "price": 19999, "colour": "blue",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}
CTX = {"category": "sofa", "budget": 20000, "seating": 3, "style": "modern"}


def _stop(llm: SalesLLM) -> None:
    backend = getattr(llm, "backend", None)
    stop = getattr(backend, "stop_server", None)
    if callable(stop):
        try:
            stop()
        except Exception:
            pass


@pytest.fixture(scope="module")
def live_llm():
    llm = SalesLLM()
    if llm.backend is None:
        pytest.skip("no live LLM backend available (llama-server / ollama not reachable)")
    try:
        yield llm
    finally:
        _stop(llm)


def _assert_contract(res: dict) -> None:
    assert isinstance(res, dict)
    assert isinstance(res.get("assistant_text"), str) and res["assistant_text"].strip()
    assert isinstance(res.get("needs_clarification"), bool)
    # Exactly the two contract keys are required; nothing else is mandated.
    assert "assistant_text" in res and "needs_clarification" in res


def test_live_generate_reply_contract(live_llm):
    res = live_llm.generate_reply("Oru sofa venum", {}, [])
    _assert_contract(res)
    assert res["needs_clarification"] is True
    assert "?" in res["assistant_text"]


def test_live_generate_reply_recommend(live_llm):
    res = live_llm.generate_reply("Konjam modern-ah irukanum", CTX, [S1, S4])
    _assert_contract(res)
    assert res["needs_clarification"] is False
    text = res["assistant_text"]
    assert ("Metro Modern 3-Seater Sofa" in text and "18,999" in text) or (
        "Ocean Blue 3-Seater Sofa" in text and "19,999" in text
    )


def test_live_generate_reply_unclear_speech(live_llm):
    res = live_llm.generate_reply("uhmm ... ka ... th ...", {}, [])
    _assert_contract(res)
    assert res["needs_clarification"] is True


def test_live_generate_reply_detailed_reports_backend(live_llm):
    detailed = live_llm.generate_reply_detailed("Oru sofa venum", {}, [])
    _assert_contract(detailed.reply.to_contract())
    assert detailed.backend in {"llama-server", "ollama", "guard", "fallback"}
    assert detailed.latency_s >= 0.0


def test_live_stream_reply_emits_tokens_and_final(live_llm):
    events = list(live_llm.stream_reply("Konjam modern-ah irukanum", CTX, [S1, S4]))
    assert events, "stream produced no events"
    assert events[-1]["type"] == "final"
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    final = finals[0]
    _assert_contract(final)
    assert final["needs_clarification"] is False
    assert any(e["type"] == "token" for e in events)
    assert final["backend"] in {"llama-server", "ollama"}
    text = final["assistant_text"]
    assert ("18,999" in text) or ("19,999" in text)

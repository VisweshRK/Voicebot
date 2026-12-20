"""LLM layer: parsing/cleaning, streaming JSON extraction, guard integration, backends."""
from __future__ import annotations

import json

import pytest

from conftest import (
    NO_PRODUCTS_JSON_PARROT,
    NO_PRODUCTS_JSON_OK,
    NO_PRODUCTS_TEXT,
    RECOMMEND_CTX,
    RECOMMEND_JSON_BAD,
    RECOMMEND_JSON_OK,
    RECOMMEND_PRODUCTS,
    RECOMMEND_TEXT,
    RECOMMEND_TEXT_BAD,
    RECOMMEND_TEXT_OK,
    S1,
    S3,
    S4,
    FakeBackend,
    make_llm,
)

import llm_tts
from llm_tts.config import LLMSettings
from llm_tts.fallback import rule_based_reply
from llm_tts.llm import (
    ASK_REPEAT_TEXT,
    LLMUnavailableError,
    LlamaServerBackend,
    OllamaBackend,
    ParsedOutput,
    SalesLLM,
    StreamingJSONFieldExtractor,
    clean_assistant_text,
    create_backend,
    finalize_output,
    generate_reply,
    get_default_llm,
    parse_llm_output,
    set_default_llm,
    shutdown,
    stream_reply,
    text_needs_clarification,
)

METRO = "Metro Modern 3-Seater Sofa"
RULE_RECOMMEND = rule_based_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS).assistant_text


# ---------------------------------------------------------------------------
# clean_assistant_text
# ---------------------------------------------------------------------------

def test_clean_handles_empty_input():
    assert clean_assistant_text("") == ""
    assert clean_assistant_text("   ") == ""
    assert clean_assistant_text(None) == ""  # type: ignore[arg-type]


@pytest.mark.parametrize("raw,expected", [
    ("```json\nVanakkam sir!\n```", "Vanakkam sir!"),
    ('"Vanakkam sir!"', "Vanakkam sir!"),
    ("**Sure sir!** Idhu nalla irukku.", "Sure sir! Idhu nalla irukku."),
    ("Assistant: Vanakkam sir!", "Vanakkam sir!"),
    ("Anbu: Vanakkam sir!", "Vanakkam sir!"),
    ("- Vanakkam sir!", "Vanakkam sir!"),
    ("Vanakkam sir! 😊👍", "Vanakkam sir!"),
    ("Vanakkam   sir  !\nIdhu   nalla irukku.", "Vanakkam sir! Idhu nalla irukku."),
    ("`Idhu` nalla irukku.", "Idhu nalla irukku."),
])
def test_clean_normalises_markup_and_spacing(raw, expected):
    assert clean_assistant_text(raw) == expected


def test_clean_truncates_overlong_text_at_a_sentence_boundary():
    raw = " ".join(f"Sentence number {i} is here for testing." for i in range(40))
    out = clean_assistant_text(raw)
    assert len(out) <= 600
    assert out.endswith(".")
    assert out.startswith("Sentence number 0")


# ---------------------------------------------------------------------------
# parse_llm_output / finalize_output / text_needs_clarification
# ---------------------------------------------------------------------------

def test_parse_plain_json():
    parsed = parse_llm_output(RECOMMEND_JSON_OK)
    assert parsed == ParsedOutput(RECOMMEND_TEXT_OK, False, True)


def test_parse_json_with_fences_and_chatter():
    raw = "Here is the reply:\n```json\n" + RECOMMEND_JSON_OK + "\n```\nThanks"
    parsed = parse_llm_output(raw)
    assert parsed.assistant_text == RECOMMEND_TEXT_OK
    assert parsed.needs_clarification is False and parsed.was_json is True


def test_parse_broken_json_recovers_assistant_text_and_flag():
    raw = '{"assistant_text": "Sure sir! Idhu nalla irukku?", "needs_clarification": true,}'
    parsed = parse_llm_output(raw)
    assert parsed.assistant_text == "Sure sir! Idhu nalla irukku?"
    assert parsed.needs_clarification is True and parsed.was_json is True


def test_parse_json_with_escaped_quotes():
    raw = r'{"assistant_text": "He said \"vanakkam\" sir!", "needs_clarification": false}'
    parsed = parse_llm_output(raw)
    assert parsed.assistant_text == 'He said "vanakkam" sir!'
    assert parsed.was_json is True


@pytest.mark.parametrize("raw,expected", [
    ('{"assistant_text": "Hi sir", "needs_clarification": "yes"}', True),
    ('{"assistant_text": "Hi sir", "needs_clarification": "no"}', False),
    ('{"assistant_text": "Hi sir", "needs_clarification": 1}', True),
    ('{"assistant_text": "Hi sir", "needs_clarification": 0}', False),
    ('{"assistant_text": "Hi sir", "needs_clarification": "maybe"}', None),
    ('{"assistant_text": "Hi sir"}', None),
])
def test_parse_coerces_needs_clarification_values(raw, expected):
    assert parse_llm_output(raw).needs_clarification is expected


def test_parse_accepts_key_aliases():
    parsed = parse_llm_output('{"reply": "Vanakkam sir!", "needs_clarification": true}')
    assert parsed.assistant_text == "Vanakkam sir!" and parsed.needs_clarification is True


def test_parse_plain_text_fallback():
    parsed = parse_llm_output("Vanakkam sir! Enna venum?")
    assert parsed.assistant_text == "Vanakkam sir! Enna venum?"
    assert parsed.needs_clarification is None and parsed.was_json is False
    assert parse_llm_output(None) == ParsedOutput("", None, False)  # type: ignore[arg-type]


@pytest.mark.parametrize("text,expected", [
    ("", True),
    ("Enna venum?", True),
    ("Idhu nalla irukku.", False),
    ("Konjam sollunga", True),
    ("Idhu ungalukku suit aagum.", False),
])
def test_text_needs_clarification(text, expected):
    assert text_needs_clarification(text) is expected


def test_finalize_output_uses_explicit_flag_before_heuristic():
    reply = finalize_output('{"assistant_text": "Idhu nalla irukku?", "needs_clarification": false}')
    assert reply.assistant_text == "Idhu nalla irukku?" and reply.needs_clarification is False
    inferred = finalize_output("Idhu nalla irukku?")
    assert inferred.needs_clarification is True


@pytest.mark.parametrize("raw", ["", "   ", "{}", '{"assistant_text": "", "needs_clarification": false}', "!!!"])
def test_finalize_output_empty_or_meaningless_asks_to_repeat(raw):
    reply = finalize_output(raw)
    assert reply.assistant_text == ASK_REPEAT_TEXT and reply.needs_clarification is True


# ---------------------------------------------------------------------------
# StreamingJSONFieldExtractor
# ---------------------------------------------------------------------------

def _feed_all(extractor: StreamingJSONFieldExtractor, raw: str, chunk_size: int = 1) -> str:
    parts = [extractor.feed(raw[i:i + chunk_size]) for i in range(0, len(raw), chunk_size)]
    parts.append(extractor.finish())
    return "".join(parts)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 1000])
def test_extractor_handles_arbitrary_token_boundaries(chunk_size):
    ex = StreamingJSONFieldExtractor()
    assert _feed_all(ex, RECOMMEND_JSON_OK, chunk_size) == RECOMMEND_TEXT_OK
    assert ex.text == RECOMMEND_TEXT_OK
    assert ex.saw_key is True and ex.loose is False
    assert ex.raw == RECOMMEND_JSON_OK


def test_extractor_handles_fences_and_key_order():
    raw = '```json\n{"needs_clarification": true, "assistant_text": "Vanakkam sir! Enna venum?"}\n```'
    ex = StreamingJSONFieldExtractor()
    assert _feed_all(ex, raw, 4) == "Vanakkam sir! Enna venum?"
    assert ex.saw_key is True


def test_extractor_decodes_json_escapes():
    ex = StreamingJSONFieldExtractor()
    raw = '{"assistant_text": "He said \\"Vanakkam\\"\\nSir!\\tOk", "needs_clarification": false}'
    assert _feed_all(ex, raw, 3) == 'He said "Vanakkam" Sir! Ok'


def test_extractor_decodes_unicode_escapes_across_chunks():
    ex = StreamingJSONFieldExtractor()
    raw = '{"assistant_text": "Vanakkam \\u0B9A\\u0BBF\\u0BB0\\u0BCD!", "needs_clarification": false}'
    assert _feed_all(ex, raw, 2) == "Vanakkam சிர்!"


def test_extractor_loose_mode_passes_plain_text_through():
    ex = StreamingJSONFieldExtractor()
    raw = "Vanakkam sir! Enna venum?"
    assert _feed_all(ex, raw, 4) == raw
    assert ex.loose is True and ex.saw_key is False


def test_extractor_empty_feeds_and_empty_value():
    ex = StreamingJSONFieldExtractor()
    assert ex.feed("") == "" and ex.finish() == ""
    ex2 = StreamingJSONFieldExtractor()
    raw = '{"assistant_text": "", "needs_clarification": true}'
    assert _feed_all(ex2, raw, 3) == ""
    assert ex2.saw_key is True


# ---------------------------------------------------------------------------
# SalesLLM - non-streaming
# ---------------------------------------------------------------------------

class RecordingBackend(FakeBackend):
    """FakeBackend that also records generation params."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.params: list[dict] = []

    def generate(self, messages, params):
        self.params.append(dict(params))
        return super().generate(messages, params)

    def stream(self, messages, params):
        self.params.append(dict(params))
        return super().stream(messages, params)


def test_sales_llm_accepts_good_first_attempt():
    llm, backend = make_llm(RECOMMEND_JSON_OK)
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.reply.assistant_text == RECOMMEND_TEXT_OK
    assert res.reply.needs_clarification is False
    assert res.backend == "fake" and res.used_fallback is False and res.error is None
    assert res.extra == {"play": "recommend", "attempts": 1, "rejected": [], "repaired": False, "guard_issues": []}
    assert len(backend.generate_calls) == 1 and backend.generate_calls[0] is backend.generate_calls[0]
    assert res.prompt_chars == sum(len(m["content"]) for m in backend.generate_calls[0])
    assert res.raw_output == RECOMMEND_JSON_OK


def test_sales_llm_sends_system_few_shot_and_sales_note():
    llm, backend = make_llm(RECOMMEND_JSON_OK)
    llm.generate_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    messages = backend.generate_calls[0]
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 5 + ["user"]
    assert messages[0]["content"].startswith('You are "Anbu"')
    last = messages[-1]["content"]
    assert "SALES NOTE: Recommend Metro Modern 3-Seater Sofa" in last
    assert "CUSTOMER SAID: Konjam modern-ah irukanum" in last
    assert "id: S1 | name: Metro Modern 3-Seater Sofa" in last
    assert last.endswith("Reply in Tanglish with the JSON object only.")


def test_sales_llm_generate_reply_returns_exact_contract():
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    out = llm.generate_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert out == {"assistant_text": RECOMMEND_TEXT_OK, "needs_clarification": False}
    assert type(out["needs_clarification"]) is bool


def test_sales_llm_passes_generation_params():
    backend = RecordingBackend([RECOMMEND_JSON_OK])
    settings = LLMSettings(max_tokens=123, temperature=0.1, top_p=0.8, repeat_penalty=1.05, request_timeout=42.0)
    llm = SalesLLM(backend=backend, settings=settings)
    llm.generate_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert backend.params == [{"max_tokens": 123, "temperature": 0.1, "top_p": 0.8, "repeat_penalty": 1.05, "timeout": 42.0}]


def test_sales_llm_retries_once_with_correction_then_accepts():
    llm, backend = make_llm(RECOMMEND_JSON_BAD, RECOMMEND_JSON_OK)
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.reply.assistant_text == RECOMMEND_TEXT_OK
    assert res.backend == "fake" and res.used_fallback is False
    assert res.extra["attempts"] == 2 and res.extra["repaired"] is True
    assert res.extra["rejected"] == [["invented_number", "missing_price"]]
    assert res.extra["guard_issues"] == []
    assert res.raw_output == RECOMMEND_JSON_OK
    assert len(backend.generate_calls) == 2
    retry = backend.generate_calls[1]
    assert len(retry) == len(backend.generate_calls[0]) + 2
    assert retry[-2] == {"role": "assistant", "content": RECOMMEND_JSON_BAD}
    assert retry[-1]["role"] == "user"
    assert retry[-1]["content"].startswith("CORRECTION:")
    assert "17,499" in retry[-1]["content"] and "18,999" in retry[-1]["content"]
    assert "18,999" in retry[-1]["content"]


def test_sales_llm_double_failure_falls_back_to_rule_reply():
    llm, backend = make_llm(RECOMMEND_JSON_BAD, RECOMMEND_JSON_BAD)
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.backend == "fallback" and res.used_fallback is True
    assert res.reply.assistant_text == RULE_RECOMMEND
    assert res.reply.needs_clarification is False  # play says no clarification
    assert res.extra["attempts"] == 2 and res.extra["repaired"] is True
    assert res.extra["guard_issues"] == ["invented_number", "missing_price"]
    assert res.extra["rejected"] == [["invented_number", "missing_price"], ["invented_number", "missing_price"]]
    assert len(backend.generate_calls) == 2


def test_sales_llm_guard_retries_zero_falls_back_immediately():
    llm, backend = make_llm(RECOMMEND_JSON_BAD, settings=LLMSettings(guard_retries=0))
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.backend == "fallback" and res.used_fallback is True
    assert res.extra["attempts"] == 1 and res.extra["repaired"] is True
    assert "guard_fallback" not in res.extra  # popped into used_fallback / backend
    assert res.extra["rejected"] == [["invented_number", "missing_price"]]
    assert res.extra["guard_issues"] == ["invented_number", "missing_price"]
    assert len(backend.generate_calls) == 1
    assert res.reply.assistant_text == RULE_RECOMMEND


def test_sales_llm_guard_disabled_accepts_ungrounded_reply():
    llm, backend = make_llm(RECOMMEND_JSON_BAD, settings=LLMSettings(guard_enabled=False))
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.reply.assistant_text == RECOMMEND_TEXT_BAD
    assert res.backend == "fake" and res.used_fallback is False
    assert res.extra["attempts"] == 1 and res.extra["repaired"] is False
    assert len(backend.generate_calls) == 1


def test_sales_llm_backend_exception_falls_back():
    llm, backend = make_llm(RuntimeError("boom"))
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.backend == "fallback" and res.used_fallback is True
    assert res.error == "RuntimeError: boom"
    assert res.reply.assistant_text == RULE_RECOMMEND
    assert res.extra["play"] == "recommend" and res.extra["guard_fallback"] is True
    assert len(backend.generate_calls) == 1


def test_sales_llm_backend_exception_propagates_when_fallback_disabled():
    llm, _ = make_llm(RuntimeError("boom"), settings=LLMSettings(allow_fallback=False))
    with pytest.raises(RuntimeError, match="boom"):
        llm.generate_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)


def test_sales_llm_retry_exception_falls_back():
    llm, backend = make_llm(RECOMMEND_JSON_BAD, RuntimeError("retry boom"))
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.backend == "fallback" and res.used_fallback is True
    assert res.error is None
    assert res.extra["rejected"] == [["invented_number", "missing_price"], ["retry_error:RuntimeError"]]
    assert res.extra["guard_issues"] == ["retry_error:RuntimeError"]
    assert res.extra["attempts"] == 2
    assert res.reply.assistant_text == RULE_RECOMMEND


def test_sales_llm_unclear_speech_never_calls_the_model():
    llm, backend = make_llm()  # no queued output: calling the backend would raise
    for text in ("uhmm ... ka ... th ...", "", "   "):
        res = llm.generate_reply_detailed(text, {}, [])
        assert res.reply.assistant_text == ASK_REPEAT_TEXT
        assert res.reply.needs_clarification is True
        assert res.backend == "guard" and res.extra["attempts"] == 0 and res.extra["play"] == "repeat"
    assert backend.generate_calls == []
    out = llm.generate_reply("uhmm ... ka ... th ...")
    assert out == {"assistant_text": ASK_REPEAT_TEXT, "needs_clarification": True}


def test_sales_llm_plain_text_output_is_cleaned_and_guarded():
    plain = RECOMMEND_TEXT_OK  # model ignored JSON and answered in plain Tanglish text
    llm, _ = make_llm(plain)
    res = llm.generate_reply_detailed(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert res.reply.assistant_text == RECOMMEND_TEXT_OK
    assert res.reply.needs_clarification is False
    assert res.backend == "fake"


def test_sales_llm_play_overrides_needs_clarification_flag():
    # play=clarify expects True, model says False -> contract reports True
    raw = '{"assistant_text": "Sure sir! Ungalukku enna budget, evlo seat venum?", "needs_clarification": false}'
    llm, _ = make_llm(raw)
    res = llm.generate_reply_detailed("Oru sofa venum", {}, [])
    assert res.extra["play"] == "clarify" and res.reply.needs_clarification is True
    assert res.backend == "fake"


def test_sales_llm_over_budget_repaired_with_correct_price():
    raw_ok = ('{"assistant_text": "Sir, 12,000 budget-kulla sofa illa. '
              'Cheapest option Cozy Nest 3-Seater Sofa, price 15,499 rupees. Budget konjam kooda pannalama?", '
              '"needs_clarification": true}')
    llm, backend = make_llm(RECOMMEND_JSON_BAD, raw_ok)
    res = llm.generate_reply_detailed("12k kulla three seater sofa venum", {"category": "sofa", "seating": 3}, [S3, S1, S4])
    # Every option is above the 12,000 budget -> over_budget play; first draft invented 17,499 and named Metro,
    # while the cheapest retrieved option is Cozy Nest (15,499). Retry must name and price Cozy Nest correctly.
    assert res.extra["play"] == "over_budget" and res.extra["repaired"] is True
    assert res.reply.needs_clarification is True and res.used_fallback is False
    assert "15,499" in res.reply.assistant_text


def test_sales_llm_rule_only_mode_when_no_backend():
    llm = SalesLLM(settings=LLMSettings(backend="fallback"))
    assert llm.backend is None and llm.backend_name == "fallback"
    res = llm.generate_reply_detailed("Oru sofa venum", {}, [])
    assert res.backend == "fallback" and res.used_fallback is True
    assert res.reply.needs_clarification is True and "?" in res.reply.assistant_text
    assert res.extra["play"] == "clarify"
    events = list(llm.stream_reply("Oru sofa venum", {}, []))
    assert [e["type"] for e in events] == ["token", "final"]
    assert events[0]["text"] == res.reply.assistant_text
    assert events[1]["backend"] == "fallback" and events[1]["used_fallback"] is True


# ---------------------------------------------------------------------------
# SalesLLM - streaming
# ---------------------------------------------------------------------------

def test_stream_accepts_good_reply_with_tokens_and_final():
    llm, backend = make_llm(RECOMMEND_JSON_OK)
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert events[-1]["type"] == "final"
    assert all(e["type"] == "token" for e in events[:-1])
    assert len(events) > 3  # really streamed in pieces
    assert "".join(e["text"] for e in events[:-1]) == RECOMMEND_TEXT_OK
    final = events[-1]
    assert final["assistant_text"] == RECOMMEND_TEXT_OK
    assert final["needs_clarification"] is False
    assert final["backend"] == "fake" and final["used_fallback"] is False
    assert final["attempts"] == 1 and final["repaired"] is False
    assert not final.get("guard_fallback")
    assert final["play"] == "recommend" and final["error"] is None
    assert final["first_token_s"] is not None and final["latency_s"] >= 0
    assert len(backend.stream_calls) == 1 and backend.generate_calls == []


def test_stream_guard_rejection_retries_with_generate_and_resets():
    llm, backend = make_llm(stream_outputs=[RECOMMEND_JSON_BAD], generate_outputs=[RECOMMEND_JSON_OK])
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    resets = [e for e in events if e["type"] == "reset"]
    final = events[-1]
    assert tokens == RECOMMEND_TEXT_BAD
    assert [r["text"] for r in resets] == [RECOMMEND_TEXT_OK]
    assert final["type"] == "final" and final["assistant_text"] == RECOMMEND_TEXT_OK
    assert final["backend"] == "fake" and final["used_fallback"] is False and final["guard_fallback"] is False
    assert final["attempts"] == 2 and final["repaired"] is True
    assert final["rejected"] == [["invented_number", "missing_price"]]
    assert len(backend.stream_calls) == 1 and len(backend.generate_calls) == 1
    assert "CORRECTION:" in backend.generate_calls[0][-1]["content"]


def test_stream_guard_rejection_and_retry_failure_falls_back_with_reset():
    llm, backend = make_llm(stream_outputs=[RECOMMEND_JSON_BAD], generate_outputs=[RECOMMEND_JSON_BAD])
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    resets = [e for e in events if e["type"] == "reset"]
    final = events[-1]
    assert [r["text"] for r in resets] == [RULE_RECOMMEND]
    assert final["assistant_text"] == RULE_RECOMMEND
    assert final["needs_clarification"] is False
    assert final["backend"] == "fallback" and final["used_fallback"] is True and final["guard_fallback"] is True
    assert final["attempts"] == 2 and final["repaired"] is True
    assert final["guard_issues"] == ["invented_number", "missing_price"]
    assert len(backend.generate_calls) == 1


def test_stream_error_before_any_token_falls_back_with_token_event():
    llm, _ = make_llm(stream_outputs=[RuntimeError("stream boom")])
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert [e["type"] for e in events] == ["token", "final"]
    assert events[0]["text"] == RULE_RECOMMEND
    final = events[1]
    assert final["assistant_text"] == RULE_RECOMMEND
    assert final["backend"] == "fallback" and final["used_fallback"] is True and final["guard_fallback"] is True
    assert final["error"] == "RuntimeError: stream boom"
    assert not any(e["type"] == "reset" for e in events)


def test_stream_error_mid_stream_resets_partial_text():
    partial = ['{"assistant_text": "Puriy', 'udhu sir! Metro Modern 3-Seater Sofa price 17,499 rupees.']
    llm, _ = make_llm(stream_outputs=[[partial[0], partial[1], RuntimeError("mid boom")]])
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    resets = [e for e in events if e["type"] == "reset"]
    final = events[-1]
    assert tokens == "Puriyudhu sir! Metro Modern 3-Seater Sofa price 17,499 rupees."
    assert [r["text"] for r in resets] == [RULE_RECOMMEND]
    assert final["assistant_text"] == RULE_RECOMMEND
    assert final["error"] == "RuntimeError: mid boom" and final["backend"] == "fallback"


def test_stream_error_propagates_when_fallback_disabled():
    llm, _ = make_llm(stream_outputs=[RuntimeError("stream boom")], settings=LLMSettings(allow_fallback=False))
    with pytest.raises(RuntimeError, match="stream boom"):
        list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))


def test_stream_unclear_speech_never_calls_backend():
    llm, backend = make_llm()
    events = list(llm.stream_reply("uhmm ... ka ... th ...", {}, []))
    assert events[0] == {"type": "token", "text": ASK_REPEAT_TEXT}
    final = events[-1]
    assert final["type"] == "final" and final["assistant_text"] == ASK_REPEAT_TEXT
    assert final["needs_clarification"] is True
    assert final["backend"] == "guard" and final["attempts"] == 0 and final["repaired"] is False
    assert backend.stream_calls == [] and len(events) == 2


def test_stream_plain_text_output_loose_mode():
    llm, _ = make_llm(stream_outputs=[RECOMMEND_TEXT_OK])
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert "".join(e["text"] for e in events if e["type"] == "token") == RECOMMEND_TEXT_OK
    assert not any(e["type"] == "reset" for e in events)
    final = events[-1]
    assert final["assistant_text"] == RECOMMEND_TEXT_OK and final["backend"] == "fake"
    assert final["needs_clarification"] is False and final["repaired"] is False


def test_stream_fenced_json_is_extracted_without_reset():
    raw = "```json\n" + RECOMMEND_JSON_OK + "\n```"
    llm, _ = make_llm(stream_outputs=[raw])
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert "".join(e["text"] for e in events if e["type"] == "token") == RECOMMEND_TEXT_OK
    assert not any(e["type"] == "reset" for e in events)
    assert events[-1]["assistant_text"] == RECOMMEND_TEXT_OK


def test_stream_guard_disabled_accepts_bad_draft_without_reset():
    llm, _ = make_llm(stream_outputs=[RECOMMEND_JSON_BAD], settings=LLMSettings(guard_enabled=False))
    events = list(llm.stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert not any(e["type"] == "reset" for e in events)
    final = events[-1]
    assert final["assistant_text"] == RECOMMEND_TEXT_BAD
    assert final["backend"] == "fake" and final["repaired"] is False and final["attempts"] == 1


def test_stream_play_overrides_needs_clarification_flag():
    raw = '{"assistant_text": "Sure sir! Ungalukku enna budget, evlo seat venum?", "needs_clarification": false}'
    llm, _ = make_llm(stream_outputs=[raw])
    final = list(llm.stream_reply("Oru sofa venum", {}, []))[-1]
    assert final["play"] == "clarify" and final["needs_clarification"] is True


def test_stream_no_products_parrot_is_repaired_or_replaced():
    # The model parrots the customer: guard must reject and replace the streamed draft.
    good = NO_PRODUCTS_JSON_OK.replace("Sorry sir,", "Sorry sir,")  # valid honest refusal with a question
    llm, _ = make_llm(stream_outputs=[NO_PRODUCTS_JSON_PARROT], generate_outputs=[good])
    events = list(llm.stream_reply(NO_PRODUCTS_TEXT, {}, []))
    final = events[-1]
    assert final["assistant_text"] != "Puriyudhu sir! Enakku oru king size water bed venum, irukka? Irukka paakalama? Illa paakalama?"
    assert final["play"] == "unavailable" and final["needs_clarification"] is True
    assert final["repaired"] is True and final["attempts"] == 2
    assert any(e["type"] == "reset" for e in events)


# ---------------------------------------------------------------------------
# Module-level contract functions
# ---------------------------------------------------------------------------

def test_module_level_generate_reply_and_stream_reply_use_the_injected_llm():
    llm, backend = make_llm(generate_outputs=[RECOMMEND_JSON_OK], stream_outputs=[RECOMMEND_JSON_OK])
    set_default_llm(llm)
    assert get_default_llm() is llm
    out = generate_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert out == {"assistant_text": RECOMMEND_TEXT_OK, "needs_clarification": False}
    events = list(stream_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert events[-1]["type"] == "final" and events[-1]["assistant_text"] == RECOMMEND_TEXT_OK
    assert len(backend.generate_calls) == 1 and len(backend.stream_calls) == 1
    shutdown()  # a fake-backend LLM is simply detached
    set_default_llm(llm)
    assert get_default_llm() is llm


# ---------------------------------------------------------------------------
# Backends: selection and payloads (no network needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["fallback", "rule", "rules", "mock", "none", "rulebased", "rule-based", " FALLBACK "])
def test_create_backend_rule_based_aliases(name):
    assert create_backend(LLMSettings(backend=name)) is None


def test_create_backend_selects_explicit_runtimes():
    server = create_backend(LLMSettings(backend="server"))
    assert isinstance(server, LlamaServerBackend) and server.name == "llama-server"
    assert isinstance(create_backend(LLMSettings(backend="local")), LlamaServerBackend)
    ollama = create_backend(LLMSettings(backend="ollama"))
    assert isinstance(ollama, OllamaBackend) and ollama.name == "ollama"


def test_llama_server_payload_disables_qwen3_thinking_by_default():
    b = LlamaServerBackend(LLMSettings(model_path="models/Qwen3-1.7B-Q4_K_M.gguf"))
    params = {"max_tokens": 150, "temperature": 0.2, "top_p": 0.9, "repeat_penalty": 1.05}
    payload = b._payload([{"role": "user", "content": "hi"}], params, stream=True)
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["stream"] is True and payload["max_tokens"] == 150 and payload["temperature"] == 0.2
    assert payload["repeat_penalty"] == 1.05 and payload["top_p"] == 0.9

    thinking_on = LlamaServerBackend(LLMSettings(model_path="models/Qwen3-1.7B-Q4_K_M.gguf", enable_thinking=True))
    assert "chat_template_kwargs" not in thinking_on._payload([], params, stream=False)

    other_model = LlamaServerBackend(LLMSettings(model_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    assert "chat_template_kwargs" not in other_model._payload([], params, stream=False)


def test_ollama_payload_sets_think_false_for_qwen3():
    b = OllamaBackend(LLMSettings(ollama_model="qwen3:1.7b", n_ctx=2048))
    params = {"max_tokens": 120, "temperature": 0.3, "top_p": 0.9, "repeat_penalty": 1.08}
    payload = b._payload([{"role": "user", "content": "hi"}], params, stream=False)
    assert payload["think"] is False and payload["stream"] is False
    assert payload["options"] == {"temperature": 0.3, "top_p": 0.9, "repeat_penalty": 1.08, "num_predict": 120, "num_ctx": 2048}

    other = OllamaBackend(LLMSettings(ollama_model="qwen2.5:1.5b"))
    assert "think" not in other._payload([], params, stream=False)

    thinking_on = OllamaBackend(LLMSettings(ollama_model="qwen3:1.7b", enable_thinking=True))
    assert "think" not in thinking_on._payload([], params, stream=False)


def test_llama_server_cannot_autostart_or_reach_server_without_files(monkeypatch):
    settings = LLMSettings(
        backend="server", server_url="http://127.0.0.1:9", server_exe="Z:/definitely/missing/llama-server.exe",
        model_path="Z:/definitely/missing/model.gguf", server_autostart=True, server_start_timeout=10,
    )
    b = LlamaServerBackend(settings)
    assert b.can_autostart() is False
    assert b.is_running(timeout=0.2) is False
    with pytest.raises(LLMUnavailableError, match="auto-start is not possible"):
        b.ensure_server()
    b.stop_server()  # never started -> safe no-op
    assert b._proc is None


def test_package_reexports_match_llm_module():
    assert llm_tts.ASK_REPEAT_TEXT == ASK_REPEAT_TEXT
    assert llm_tts.SalesLLM is SalesLLM
    assert llm_tts.generate_reply is generate_reply

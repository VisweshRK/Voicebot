"""Frozen contract, shared types, formatting helpers and package exports."""
from __future__ import annotations

import llm_tts
from llm_tts import schema as schema_mod
from llm_tts.config import LLMSettings, ModuleSettings, TTSSettings
from llm_tts.formatting import format_inr
from llm_tts.schema import LLMReply, LLMResult, normalize_llm_inputs


# ---------------------------------------------------------------------------
# Contract shapes
# ---------------------------------------------------------------------------

def test_llm_reply_to_contract_has_exactly_two_fields():
    out = LLMReply("Vanakkam sir!", True).to_contract()
    assert out == {"assistant_text": "Vanakkam sir!", "needs_clarification": True}
    assert set(out) == {"assistant_text", "needs_clarification"}
    assert isinstance(out["assistant_text"], str)
    assert isinstance(out["needs_clarification"], bool)


def test_llm_reply_coerces_needs_clarification_to_real_bool():
    out = LLMReply("Idhu nalla irukku.", 0).to_contract()  # type: ignore[arg-type]
    assert out["needs_clarification"] is False
    assert isinstance(out["needs_clarification"], bool)


def test_llm_result_wraps_reply_with_diagnostics():
    reply = LLMReply("Sure sir!", False)
    res = LLMResult(reply=reply, backend="fallback", used_fallback=True, latency_s=0.01)
    assert res.reply is reply
    assert res.raw_output == "" and res.error is None
    assert res.extra == {}


def test_package_exports_the_documented_public_api():
    for name in (
        "SalesLLM", "TTSService", "StreamingVoicePipeline", "SentenceSplitter", "merge_wavs",
        "generate_reply", "stream_reply", "generate_speech", "ASK_REPEAT_TEXT",
    ):
        assert hasattr(llm_tts, name), f"missing export: {name}"
    assert isinstance(llm_tts.__version__, str) and llm_tts.__version__


# ---------------------------------------------------------------------------
# normalize_llm_inputs
# ---------------------------------------------------------------------------

def test_normalize_handles_none_and_whitespace():
    text, ctx, products = normalize_llm_inputs(None)
    assert text == "" and ctx == {} and products == []
    text, ctx, products = normalize_llm_inputs("  Oru sofa venum\r\n  ")
    assert text == "Oru sofa venum"
    assert ctx == {} and products == []


def test_normalize_truncates_huge_user_text():
    text, _, _ = normalize_llm_inputs("a" * 5000)
    assert len(text) == 2000


def test_normalize_accepts_non_string_user_text():
    text, _, _ = normalize_llm_inputs(12345)
    assert text == "12345"


def test_normalize_copies_context_and_wraps_non_dict_context():
    original = {"budget": 20000}
    _, ctx, _ = normalize_llm_inputs("hi", original)
    assert ctx == original and ctx is not original
    _, ctx, _ = normalize_llm_inputs("hi", "customer prefers blue")
    assert ctx == {"context_notes": "customer prefers blue"}


def test_normalize_products_shapes():
    s1 = {"id": "S1", "name": "Metro"}
    _, _, products = normalize_llm_inputs("hi", {}, None)
    assert products == []
    _, _, products = normalize_llm_inputs("hi", {}, s1)
    assert products == [s1]
    _, _, products = normalize_llm_inputs("hi", {}, [s1])
    assert products == [s1]
    _, _, products = normalize_llm_inputs("hi", {}, (s1,))
    assert products == [s1]
    _, _, products = normalize_llm_inputs("hi", {}, {"products": [s1]})
    assert products == [s1]
    _, _, products = normalize_llm_inputs("hi", {}, {"items": [s1]})
    assert products == [s1]


# ---------------------------------------------------------------------------
# format_inr (Indian digit grouping)
# ---------------------------------------------------------------------------

def test_format_inr_indian_grouping():
    assert format_inr(999) == "999"
    assert format_inr(1000) == "1,000"
    assert format_inr(18999) == "18,999"
    assert format_inr(100000) == "1,00,000"
    assert format_inr(1234567) == "12,34,567"
    assert format_inr(-18999) == "-18,999"
    assert format_inr(18999.0) == "18,999"
    assert format_inr(12.5) == "12.5"


def test_format_inr_non_numeric_passthrough():
    assert format_inr(None) == "None"
    assert format_inr("18999") == "18999"
    assert format_inr(True) == "True"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_llm_settings_defaults_are_offline_safe():
    s = LLMSettings()
    assert s.backend == "auto"
    assert s.enable_thinking is False
    assert s.allow_fallback is True
    assert s.guard_enabled is True
    assert s.guard_retries == 1
    assert s.prompt_variant == "final"
    assert s.server_url.startswith("http://127.0.0.1:")


def test_tts_settings_defaults_and_output_dir(tmp_path):
    s = TTSSettings()
    assert s.backend == "auto"
    assert s.transliterate == "auto"
    assert s.edge_voice == "ta-IN-PallaviNeural"
    assert s.resolved_output_dir().name == "audio"
    custom = TTSSettings(output_dir=str(tmp_path / "my_audio"))
    assert custom.resolved_output_dir() == tmp_path / "my_audio"


def test_llm_settings_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "Fallback")
    monkeypatch.setenv("LLM_MAX_TOKENS", "321")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_ENABLE_THINKING", "yes")
    monkeypatch.setenv("LLM_GUARD", "off")
    monkeypatch.setenv("LLM_GUARD_RETRIES", "-3")
    monkeypatch.setenv("LLM_ALLOW_FALLBACK", "0")
    monkeypatch.setenv("LLM_PROMPT_VARIANT", "with_unavailable")
    s = LLMSettings.from_env()
    assert s.backend == "fallback"
    assert s.max_tokens == 321
    assert s.temperature == 0.7
    assert s.enable_thinking is True
    assert s.guard_enabled is False
    assert s.guard_retries == 0  # clamped to >= 0
    assert s.allow_fallback is False
    assert s.prompt_variant == "with_unavailable"


def test_tts_settings_from_env(monkeypatch):
    monkeypatch.setenv("TTS_BACKEND", "SAPI")
    monkeypatch.setenv("TTS_TRANSLITERATE", "bogus-mode")
    monkeypatch.setenv("TTS_CACHE", "no")
    monkeypatch.setenv("TTS_NUMBER_WORDS", "false")
    monkeypatch.setenv("EDGE_TTS_VOICE", "ta-IN-ValluvarNeural")
    monkeypatch.setenv("TTS_SAMPLE_RATE", "16000")
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    s = TTSSettings.from_env()
    assert s.backend == "sapi"
    assert s.transliterate == "auto"  # invalid value falls back to auto
    assert s.cache is False
    assert s.number_words is False
    assert s.edge_voice == "ta-IN-ValluvarNeural"
    assert s.sample_rate == 16000
    assert s.hf_token == "hf_from_env"


def test_module_settings_bundles_both():
    m = ModuleSettings(llm=LLMSettings(backend="fallback"), tts=TTSSettings(backend="none"))
    assert m.llm.backend == "fallback" and m.tts.backend == "none"


def test_schema_module_has_no_hidden_contract_fields():
    # The contract is frozen: only these two keys are ever returned.
    assert set(LLMReply("x", False).to_contract().keys()) == set(schema_mod.LLMReply.__dataclass_fields__.keys())

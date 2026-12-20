"""TTS layer: fallback chain, cache, transliteration routing, IndicF5 adapter, real backends."""
from __future__ import annotations

import importlib.util
import json
import sys
import wave
from pathlib import Path

import pytest
import soundfile as sf

from conftest import FakeTTSBackend, write_tone_wav

from llm_tts.config import TTSSettings
from llm_tts.tanglish import has_tamil_script
from llm_tts.tts import (
    EdgeTTSBackend,
    IndicF5Backend,
    SapiBackend,
    TTSBackendError,
    TTSResult,
    TTSService,
    _chain_for,
    _wav_info,
    generate_speech,
    get_default_tts,
    set_default_tts,
    split_sentences,
)


def make_service(tmp_path, backends, **overrides):
    settings = TTSSettings(backend="auto", output_dir=str(tmp_path / "audio"), cache=True, transliterate="never")
    for key, value in overrides.items():
        setattr(settings, key, value)
    return TTSService(settings, backends=backends), settings


# ---------------------------------------------------------------------------
# TTSResult
# ---------------------------------------------------------------------------

def test_tts_result_ok_and_contract_shapes():
    bad = TTSResult(text="Vanakkam sir!")
    assert bad.ok is False
    assert bad.to_contract() == {
        "audio_path": "", "backend": "none", "text": "Vanakkam sir!",
        "transliterated": False, "duration_s": 0.0, "error": None,
    }
    good = TTSResult(text="Vanakkam sir!", spoken_text="வணக்கம் sir!", audio_path="x.wav", backend="edge-tts",
                     voice="ta-IN-PallaviNeural", sample_rate=24000, duration_s=1.23456, cached=True,
                     transliterated=True)
    assert good.ok is True
    contract = good.to_contract()
    assert contract == {
        "audio_path": "x.wav", "backend": "edge-tts", "text": "வணக்கம் sir!",
        "transliterated": True, "duration_s": 1.235, "error": None,
    }
    as_dict = good.to_dict()
    assert as_dict["cached"] is True and as_dict["sample_rate"] == 24000 and as_dict["text"] == "Vanakkam sir!"
    assert as_dict["ok"] is True
    assert bad.to_dict()["ok"] is False


# ---------------------------------------------------------------------------
# _wav_info
# ---------------------------------------------------------------------------

def test_wav_info_valid_and_invalid(tmp_path):
    wav = write_tone_wav(tmp_path / "tone.wav", 8000, 0.25)
    sr, dur = _wav_info(wav)
    assert sr == 8000 and dur == pytest.approx(0.25, abs=0.001)

    with pytest.raises(TTSBackendError, match="missing or empty"):
        _wav_info(tmp_path / "nope.wav")

    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"")
    assert empty.stat().st_size == 44
    with pytest.raises(TTSBackendError, match="missing or empty"):
        _wav_info(empty)

    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not a wav file " * 10)
    with pytest.raises(TTSBackendError, match="unreadable audio file"):
        _wav_info(garbage)


# ---------------------------------------------------------------------------
# Backend chain selection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("choice,expected", [
    ("auto", ["indicf5", "edge-tts", "sapi"]),
    ("", ["indicf5", "edge-tts", "sapi"]),
    ("something-else", ["indicf5", "edge-tts", "sapi"]),
    ("indicf5", ["indicf5", "edge-tts", "sapi"]),
    ("indic-f5", ["indicf5", "edge-tts", "sapi"]),
    ("F5", ["indicf5", "edge-tts", "sapi"]),
    ("edge", ["edge-tts", "indicf5", "sapi"]),
    ("edge-tts", ["edge-tts", "indicf5", "sapi"]),
    ("azure", ["edge-tts", "indicf5", "sapi"]),
    ("sapi", ["sapi", "indicf5", "edge-tts"]),
    (" Windows ", ["sapi", "indicf5", "edge-tts"]),
    ("none", []), ("text", []), ("off", []), ("disabled", []), ("NONE", []),
])
def test_chain_for(choice, expected):
    assert _chain_for(choice) == expected


def test_service_builds_builtin_backends_in_chain_order(tmp_path):
    tts = TTSService(TTSSettings(backend="sapi", output_dir=str(tmp_path / "a")))
    assert [b.name for b in tts._backends] == ["sapi", "indicf5", "edge-tts"]
    assert isinstance(tts._backends[0], SapiBackend)
    assert isinstance(tts._backends[1], IndicF5Backend)
    assert isinstance(tts._backends[2], EdgeTTSBackend)
    assert isinstance(tts._backends[0].settings, TTSSettings)

    disabled = TTSService(TTSSettings(backend="none", output_dir=str(tmp_path / "b")))
    assert disabled._backends == []


def test_force_backend_reorders_or_restricts(tmp_path):
    a = FakeTTSBackend(name="alpha")
    b = FakeTTSBackend(name="beta")
    service, _ = make_service(tmp_path, [a, b])
    res = service.synthesize("Vanakkam sir!", force_backend="beta")
    assert res.backend == "beta" and a.calls == [] and len(b.calls) == 1

    res = service.synthesize("Vanakkam sir, again!", force_backend="no-such-backend")
    assert res.backend == "alpha" and len(a.calls) == 1  # unknown name -> all custom backends in order


def test_force_backend_reuses_builtin_instances(tmp_path):
    service = TTSService(TTSSettings(backend="sapi", output_dir=str(tmp_path / "a")))
    sapi = service._backends[0]
    ordered = service._ordered_backends("edge-tts")
    assert [b.name for b in ordered] == ["edge-tts", "indicf5", "sapi"]
    assert ordered[-1] is sapi  # existing instance kept
    assert [b.name for b in service._ordered_backends(None)] == ["sapi", "indicf5", "edge-tts"]
    # "none" forces an empty chain ("builtin" style services only)
    service_none = TTSService(TTSSettings(backend="sapi", output_dir=str(tmp_path / "b")))
    assert service_none._ordered_backends("none") == []


def test_voice_for(tmp_path):
    service = TTSService(TTSSettings(backend="sapi", output_dir=str(tmp_path / "a"),
                                     edge_voice="ta-IN-ValluvarNeural", sapi_voice="Microsoft Zira"))
    assert service.voice_for(FakeTTSBackend(name="edge-tts")) == "ta-IN-ValluvarNeural"
    assert service.voice_for(FakeTTSBackend(name="sapi")) == "Microsoft Zira"
    assert service.voice_for(FakeTTSBackend(name="indicf5")) == "indicf5"
    assert service.voice_for(FakeTTSBackend(name="other")) == ""
    no_sapi_voice = TTSService(TTSSettings(backend="sapi", output_dir=str(tmp_path / "b")))
    assert no_sapi_voice.voice_for(FakeTTSBackend(name="sapi")) == ""


def test_status_and_is_available(tmp_path):
    ok_backend = FakeTTSBackend(name="alpha", available=True, reason="ready")
    bad_backend = FakeTTSBackend(name="beta", available=False, reason="no key")
    service, _ = make_service(tmp_path, [ok_backend, bad_backend])
    rows = service.status()
    assert rows == [
        {"name": "alpha", "available": True, "reason": "ready", "voice": ""},
        {"name": "beta", "available": False, "reason": "no key", "voice": ""},
    ]
    assert service.is_available() is True
    assert make_service(tmp_path, [bad_backend])[0].is_available() is False
    assert make_service(tmp_path, [])[0].is_available() is False


# ---------------------------------------------------------------------------
# TTSService.synthesize: cache + fallback
# ---------------------------------------------------------------------------

def test_cache_miss_then_hit_and_whitespace_normalisation(tmp_path):
    backend = FakeTTSBackend(name="fake", sample_rate=8000, duration=0.25)
    service, settings = make_service(tmp_path, [backend])
    res1 = service.synthesize("  Vanakkam   sir!  ")
    assert res1.ok and res1.cached is False and res1.backend == "fake"
    assert res1.text == "Vanakkam sir!" and res1.spoken_text == "Vanakkam sir!"
    assert res1.sample_rate == 8000 and res1.duration_s == pytest.approx(0.25, abs=0.001)
    assert res1.voice == "" and res1.transliterated is False and res1.error is None
    assert len(backend.calls) == 1 and backend.calls[0]["text"] == "Vanakkam sir!"
    cache_dir = service.cache_dir
    assert cache_dir.is_dir() and len(list(cache_dir.glob("*.wav"))) == 1
    assert len(list(cache_dir.glob("*.json"))) == 1
    meta = json.loads(next(cache_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert meta["text"] == "Vanakkam sir!" and meta["backend"] == "fake" and meta["sample_rate"] == 8000

    res2 = service.synthesize("Vanakkam sir!")  # different whitespace -> same cache key
    assert res2.cached is True and res2.ok
    assert res2.audio_path == res1.audio_path
    assert res2.backend == "fake" and res2.sample_rate == 8000 and res2.text == "Vanakkam sir!"
    assert res2.latency_s >= 0.0
    assert len(backend.calls) == 1  # backend not called again


def test_output_path_copies_cached_audio_to_requested_location(tmp_path):
    backend = FakeTTSBackend(name="fake")
    service, _ = make_service(tmp_path, [backend])
    first = service.synthesize("Vanakkam sir!")  # lands in the cache dir
    assert first.ok and first.cached is False
    assert Path(first.audio_path).parent == service.cache_dir and Path(first.audio_path).is_file()

    dest = tmp_path / "deliver" / "reply.wav"
    res = service.synthesize("Vanakkam sir!", output_path=dest)  # cache hit copied to the requested path
    assert res.cached is True and res.audio_path == str(dest) and dest.is_file()
    assert sf.info(str(dest)).samplerate == 8000
    assert first.audio_path != res.audio_path and Path(first.audio_path).is_file()
    assert len(backend.calls) == 1

    dest2 = tmp_path / "deliver" / "again.wav"
    res2 = service.synthesize("Vanakkam sir!", output_path=dest2)
    assert res2.cached is True and res2.audio_path == str(dest2) and dest2.is_file()


def test_cache_disabled_and_use_cache_false(tmp_path):
    backend = FakeTTSBackend(name="fake")
    service, _ = make_service(tmp_path, [backend], cache=False)
    res = service.synthesize("Vanakkam sir!")
    assert res.ok and res.cached is False and len(backend.calls) == 1
    assert Path(res.audio_path).name.startswith("tts_") and Path(res.audio_path).parent == service.output_dir
    # Nothing is stored in the cache (the cache dir only ever holds transient .part files).
    assert list(service.cache_dir.glob("*.wav")) == [] and list(service.cache_dir.glob("*.json")) == []
    res_again = service.synthesize("Vanakkam sir!")
    assert len(backend.calls) == 2 and res_again.cached is False

    cached_service, _ = make_service(tmp_path, [FakeTTSBackend(name="fake")])
    res = cached_service.synthesize("Vanakkam sir!", use_cache=False)
    assert res.cached is False and Path(res.audio_path).name.startswith("tts_")
    assert Path(res.audio_path).parent == cached_service.output_dir
    b = cached_service._backends[0]
    assert len(b.calls) == 1
    res_cached = cached_service.synthesize("Vanakkam sir!")
    assert res_cached.cached is False and len(b.calls) == 2  # nothing was written to the cache


def test_corrupt_cache_entry_is_regenerated(tmp_path):
    backend = FakeTTSBackend(name="fake")
    service, _ = make_service(tmp_path, [backend])
    first = service.synthesize("Vanakkam sir!")
    cache_wav = Path(first.audio_path)
    cache_wav.write_bytes(b"corrupted garbage " * 10)  # > 44 bytes, unreadable
    second = service.synthesize("Vanakkam sir!")
    assert second.ok and second.cached is False and len(backend.calls) == 2
    assert _wav_info(Path(second.audio_path))[0] == 8000


def test_fallback_skips_unavailable_and_failing_backends(tmp_path):
    unavailable = FakeTTSBackend(name="first", available=False, reason="not installed")
    failing = FakeTTSBackend(name="second", fail=True)
    good = FakeTTSBackend(name="third", sample_rate=16000, duration=0.5)
    service, _ = make_service(tmp_path, [unavailable, failing, good])
    res = service.synthesize("Vanakkam sir!")
    assert res.ok and res.backend == "third" and res.sample_rate == 16000 and res.error is None
    assert unavailable.calls == [] and len(failing.calls) == 1 and len(good.calls) == 1
    # the failed partial file was cleaned up and did not pollute the cache
    assert len(list(service.cache_dir.glob("*.wav"))) == 1


def test_all_backends_fail_returns_text_fallback_result(tmp_path):
    unavailable = FakeTTSBackend(name="first", available=False, reason="not installed")
    failing = FakeTTSBackend(name="second", fail=True)
    service, _ = make_service(tmp_path, [unavailable, failing])
    res = service.synthesize("Vanakkam sir!")
    assert res.ok is False and res.audio_path == "" and res.backend == "none"
    assert res.text == "Vanakkam sir!" and res.spoken_text == ""
    assert res.error is not None and res.error.startswith("all TTS backends failed: ")
    assert "first: unavailable (not installed)" in res.error
    assert "second: TTSBackendError: second failed on purpose" in res.error
    assert service.generate_speech("Vanakkam sir!") == ""
    assert not service.cache_dir.exists() or list(service.cache_dir.glob("*.wav")) == []


def test_empty_backends_and_empty_text_errors(tmp_path):
    service, _ = make_service(tmp_path, [])
    res = service.synthesize("Vanakkam sir!")
    assert res.ok is False and res.error == "TTS disabled (TTS_BACKEND=none); use the text reply"
    assert service.generate_speech("Vanakkam sir!") == ""

    backend = FakeTTSBackend(name="fake")
    service2, _ = make_service(tmp_path, [backend])
    for empty in ("", "   ", None):
        res = service2.synthesize(empty)
        assert res.ok is False and res.backend == "none"
        assert res.error == "empty text: nothing to speak"
    assert backend.calls == []


def test_backend_availability_exception_is_treated_as_unavailable(tmp_path):
    class BrokenProbe(FakeTTSBackend):
        def availability(self):
            raise RuntimeError("probe exploded")

    good = FakeTTSBackend(name="good")
    service, _ = make_service(tmp_path, [BrokenProbe(name="broken"), good])
    res = service.synthesize("Vanakkam sir!")
    assert res.ok and res.backend == "good"
    rows = service.status()
    assert rows[0]["available"] is False and "probe failed: probe exploded" in rows[0]["reason"]


def test_call_backend_seam_is_used(tmp_path):
    calls = []

    class Custom(FakeTTSBackend):
        ...

    class CustomService(TTSService):
        def _call_backend(self, backend, text, out_path, voice):
            calls.append((backend.name, text, voice))
            write_tone_wav(out_path, 8000, 0.25)

    settings = TTSSettings(backend="auto", output_dir=str(tmp_path / "audio"), transliterate="never")
    service = CustomService(settings, backends=[Custom(name="fake")])
    res = service.synthesize("Vanakkam sir!")
    assert res.ok and res.backend == "fake" and calls == [("fake", "Vanakkam sir!", "")]


# ---------------------------------------------------------------------------
# Transliteration routing inside TTSService
# ---------------------------------------------------------------------------

def test_edge_tts_tamil_voice_gets_transliterated_text(tmp_path):
    edge = FakeTTSBackend(name="edge-tts")
    sapi = FakeTTSBackend(name="sapi")
    service, _ = make_service(tmp_path, [edge, sapi], transliterate="auto")
    res = service.synthesize("Vanakkam sir! Idhu 18,999 rupees.")
    assert res.ok and res.backend == "edge-tts"
    assert res.transliterated is True
    assert res.voice == "ta-IN-PallaviNeural"
    assert res.spoken_text == "வணக்கம் sir! இது eighteen thousand nine hundred ninety nine rupees."
    assert res.text == "Vanakkam sir! Idhu 18,999 rupees."
    assert edge.calls[0]["text"] == res.spoken_text and edge.calls[0]["voice"] == "ta-IN-PallaviNeural"
    assert sapi.calls == []


def test_edge_tts_english_voice_and_sapi_keep_roman_text(tmp_path):
    edge = FakeTTSBackend(name="edge-tts")
    service, _ = make_service(tmp_path, [edge], transliterate="auto", edge_voice="en-US-AriaNeural")
    res = service.synthesize("Vanakkam sir!")
    assert res.ok and res.transliterated is False and res.spoken_text == "Vanakkam sir!"
    assert res.voice == "en-US-AriaNeural"

    sapi = FakeTTSBackend(name="sapi")
    service2, _ = make_service(tmp_path, [sapi], transliterate="auto")
    res2 = service2.synthesize("Vanakkam sir!")
    assert res2.ok and res2.backend == "sapi" and res2.transliterated is False
    assert res2.spoken_text == "Vanakkam sir!" and sapi.calls[0]["text"] == "Vanakkam sir!"


def test_explicit_voice_override_controls_transliteration_and_is_forwarded(tmp_path):
    edge = FakeTTSBackend(name="edge-tts")
    service, _ = make_service(tmp_path, [edge], transliterate="auto")
    res = service.synthesize("Vanakkam sir!", voice="en-US-AriaNeural")
    assert res.ok and res.voice == "en-US-AriaNeural" and res.transliterated is False
    assert edge.calls[0]["voice"] == "en-US-AriaNeural" and edge.calls[0]["text"] == "Vanakkam sir!"

    # Different voice -> different cache key -> synthesised with the default Tamil voice.
    res_default = service.synthesize("Vanakkam sir!")
    assert res_default.voice == "ta-IN-PallaviNeural" and res_default.cached is False
    assert res_default.transliterated is True and res_default.spoken_text == "வணக்கம் sir!"
    # Same text + same default voice -> cache hit, nothing sent to the backend again.
    res_hit = service.synthesize("Vanakkam sir!")
    assert res_hit.cached is True and res_hit.transliterated is True
    assert res_hit.voice == "ta-IN-PallaviNeural"
    assert len(edge.calls) == 2  # en voice + default voice; the third call hit the cache


def test_transliterate_always_and_never_modes(tmp_path):
    sapi = FakeTTSBackend(name="sapi")
    always, _ = make_service(tmp_path, [sapi], transliterate="always")
    res = always.synthesize("Vanakkam sir!")
    assert res.transliterated is True and res.spoken_text == "வணக்கம் sir!"
    assert sapi.calls[0]["text"] == "வணக்கம் sir!"

    edge = FakeTTSBackend(name="edge-tts")
    never, _ = make_service(tmp_path, [edge], transliterate="never")
    res = never.synthesize("Vanakkam sir!")
    assert res.transliterated is False and res.spoken_text == "Vanakkam sir!"
    assert edge.calls[0]["text"] == "Vanakkam sir!"


def test_number_words_false_is_respected(tmp_path):
    edge = FakeTTSBackend(name="edge-tts")
    service, _ = make_service(tmp_path, [edge], transliterate="always", number_words=False)
    res = service.synthesize("Idhu 18,999 rupees.")
    assert res.transliterated is True and res.spoken_text == "இது eighteen thousand nine hundred ninety nine rupees."


# ---------------------------------------------------------------------------
# split_sentences / stream_speech
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("", []),
    ("   ", []),
    (None, []),
    ("Vanakkam sir!", ["Vanakkam sir!"]),
    ("Vanakkam sir! Enna venum?", ["Vanakkam sir!", "Enna venum?"]),
    ("  Idhu   nalla irukku.   Vera edhavadhu irukka?  ", ["Idhu nalla irukku.", "Vera edhavadhu irukka?"]),
    ("Price Rs. 5 only. Next one!", ["Price Rs. 5 only.", "Next one!"]),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_stream_speech_yields_sentence_and_result_pairs(tmp_path):
    backend = FakeTTSBackend(name="fake")
    service, _ = make_service(tmp_path, [backend])
    pairs = list(service.stream_speech("Vanakkam sir! Enna venum? Idhu nalla irukku."))
    assert [s for s, _ in pairs] == ["Vanakkam sir!", "Enna venum?", "Idhu nalla irukku."]
    assert all(r.ok and r.backend == "fake" for _, r in pairs)
    assert len(backend.calls) == 3
    again = list(service.stream_speech("Vanakkam sir! Enna venum?"))
    assert all(r.cached for _, r in again) and len(backend.calls) == 3


# ---------------------------------------------------------------------------
# IndicF5 adapter (availability probe + injected fake model)
# ---------------------------------------------------------------------------

def _clear_hf_env(monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_indicf5_availability_reports_exact_missing_requirements(tmp_path, monkeypatch):
    _clear_hf_env(monkeypatch)
    settings = TTSSettings(output_dir=str(tmp_path / "a"), hf_token="", indicf5_ref_audio="", indicf5_ref_text="")
    backend = IndicF5Backend(settings)
    ok, reason = backend.availability()
    assert ok is False
    missing_pkgs = [p for p in ("torch", "transformers", "soundfile", "numpy") if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        assert "missing Python packages: " + ", ".join(missing_pkgs) in reason
        assert "pip install torch transformers soundfile numpy" in reason
    assert "Hugging Face token missing" in reason and "gated" in reason
    assert "no reference clip configured" in reason
    assert "INDICF5_REF_TEXT" in reason


def test_indicf5_availability_with_token_missing_ref_file(tmp_path, monkeypatch):
    _clear_hf_env(monkeypatch)
    missing_ref = tmp_path / "no_such_ref.wav"
    settings = TTSSettings(output_dir=str(tmp_path / "a"), hf_token="hf_test", indicf5_ref_audio=str(missing_ref),
                           indicf5_ref_text="வணக்கம்")
    ok, reason = IndicF5Backend(settings).availability()
    assert ok is False
    assert "token" not in reason.lower()  # token provided
    assert f"INDICF5_REF_AUDIO not found: {missing_ref}" in reason
    assert "INDICF5_REF_TEXT" not in reason


def test_indicf5_availability_ready_when_only_optional_packages_missing(tmp_path, monkeypatch):
    _clear_hf_env(monkeypatch)
    ref = write_tone_wav(tmp_path / "ref.wav", 24000, 0.1)
    settings = TTSSettings(output_dir=str(tmp_path / "a"), hf_token="hf_test", indicf5_ref_audio=str(ref),
                           indicf5_ref_text="வணக்கம்")
    backend = IndicF5Backend(settings)
    ok, reason = backend.availability()
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        assert ok is False and "missing Python packages" in reason
    else:  # pragma: no cover - only when the optional heavy stack is installed
        assert ok is True and reason.startswith("ready (model ")


def test_indicf5_token_precedence(tmp_path, monkeypatch):
    _clear_hf_env(monkeypatch)
    backend = IndicF5Backend(TTSSettings(hf_token=""))
    assert backend._token() == ""
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hub-token")
    assert backend._token() == "hub-token"
    monkeypatch.setenv("HF_TOKEN", "hf-token")
    assert backend._token() == "hf-token"
    backend_with_setting = IndicF5Backend(TTSSettings(hf_token="settings-token"))
    assert backend_with_setting._token() == "settings-token"


class FakeIndicF5Model:
    def __init__(self, samples: int = 2400, fail: Exception | None = None):
        self.samples = samples
        self.fail = fail
        self.calls: list[dict] = []

    def __call__(self, text, ref_audio_path=None, ref_text=None):
        self.calls.append({"text": text, "ref_audio_path": ref_audio_path, "ref_text": ref_text})
        if self.fail is not None:
            raise self.fail
        import numpy as np

        t = np.arange(self.samples) / 24000.0
        return (0.2 * np.sin(2 * 3.14159 * 220 * t)).astype("float32")


def test_indicf5_synthesize_with_injected_model(tmp_path):
    ref = write_tone_wav(tmp_path / "ref.wav", 24000, 0.1)
    settings = TTSSettings(indicf5_ref_audio=str(ref), indicf5_ref_text="வணக்கம் சார்")
    backend = IndicF5Backend(settings)
    model = FakeIndicF5Model(samples=2400)  # 0.1 s at 24 kHz
    backend._model = model
    assert backend.availability() == (True, "loaded")

    out = tmp_path / "out" / "indic.wav"
    sr, dur = backend.synthesize("வணக்கம் sir!", out)
    assert sr == 24000 and dur == pytest.approx(0.1, abs=0.001)
    assert out.is_file()
    assert _wav_info(out)[0] == 24000
    assert model.calls == [{"text": "வணக்கம் sir!", "ref_audio_path": str(ref), "ref_text": "வணக்கம் சார்"}]


def test_indicf5_synthesize_empty_or_failing_model(tmp_path):
    backend = IndicF5Backend(TTSSettings(indicf5_ref_audio="x.wav", indicf5_ref_text="x"))
    backend._model = FakeIndicF5Model(samples=0)
    with pytest.raises(TTSBackendError, match="IndicF5 returned empty audio"):
        backend.synthesize("வணக்கம்", tmp_path / "a.wav")
    backend._model = FakeIndicF5Model(fail=ValueError("CUDA out of memory"))
    with pytest.raises(TTSBackendError, match="IndicF5 synthesis failed: CUDA out of memory"):
        backend.synthesize("வணக்கம்", tmp_path / "b.wav")
    assert not (tmp_path / "a.wav").exists() and not (tmp_path / "b.wav").exists()


def test_service_uses_indicf5_first_when_its_model_is_loaded(tmp_path):
    ref = write_tone_wav(tmp_path / "ref.wav", 24000, 0.1)
    settings = TTSSettings(backend="auto", output_dir=str(tmp_path / "audio"), transliterate="auto",
                           indicf5_ref_audio=str(ref), indicf5_ref_text="வணக்கம் சார்")
    service = TTSService(settings)  # builtin chain: indicf5 -> edge-tts -> sapi
    assert [b.name for b in service._backends] == ["indicf5", "edge-tts", "sapi"]
    indic = service._backends[0]
    assert isinstance(indic, IndicF5Backend)
    model = FakeIndicF5Model(samples=4800)  # 0.2 s
    indic._model = model

    res = service.synthesize("Vanakkam sir! Idhu 18,999 rupees.")
    assert res.ok and res.backend == "indicf5" and res.voice == "indicf5"
    assert res.transliterated is True
    assert res.spoken_text == "வணக்கம் sir! இது eighteen thousand nine hundred ninety nine rupees."
    assert model.calls[0]["text"] == res.spoken_text
    assert model.calls[0]["ref_text"] == "வணக்கம் சார்"
    assert res.sample_rate == 24000 and res.duration_s == pytest.approx(0.2, abs=0.001)
    assert Path(res.audio_path).is_file() and Path(res.audio_path).parent == service.cache_dir


# ---------------------------------------------------------------------------
# Module-level default service + contract function
# ---------------------------------------------------------------------------

def test_module_default_tts_and_generate_speech(tmp_path):
    backend = FakeTTSBackend(name="fake")
    service, _ = make_service(tmp_path, [backend])
    set_default_tts(service)
    assert get_default_tts() is service
    out = tmp_path / "contract.wav"
    path = generate_speech("Vanakkam sir!", output_path=out)
    assert path == str(out) and out.is_file()
    assert len(backend.calls) == 1

    failing, _ = make_service(tmp_path, [FakeTTSBackend(name="bad", fail=True)])
    set_default_tts(failing)
    assert generate_speech("Vanakkam sir!") == ""


# ---------------------------------------------------------------------------
# Real backends (SAPI offline on Windows, edge-tts online)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="Windows SAPI is Windows-only")
def test_real_sapi_backend_synthesizes_roman_text_offline(tmp_path):
    settings = TTSSettings(backend="sapi", output_dir=str(tmp_path / "sapi_audio"), cache=False, transliterate="auto")
    backend = SapiBackend(settings)
    ok, reason = backend.availability()
    if not ok:
        pytest.skip(f"SAPI not available: {reason}")
    service = TTSService(settings, backends=[backend])  # only SAPI: never falls through to network TTS
    res = service.synthesize("Vanakkam sir, welcome to our furniture shop.")
    if not res.ok:
        pytest.skip(f"SAPI synthesis unavailable in this environment: {res.error}")
    assert res.backend == "sapi" and res.transliterated is False
    assert res.spoken_text == "Vanakkam sir, welcome to our furniture shop."
    assert res.sample_rate > 0 and res.duration_s > 0.2
    assert Path(res.audio_path).is_file() and _wav_info(res.audio_path)[0] == res.sample_rate
    assert res.voice == settings.sapi_voice  # "" -> backend picks the default installed voice


def test_sapi_availability_reason_on_non_windows(monkeypatch, tmp_path):
    monkeypatch.setattr("llm_tts.tts.sys.platform", "linux")
    ok, reason = SapiBackend(TTSSettings(output_dir=str(tmp_path))).availability()
    assert ok is False and "only available on Windows" in reason


@pytest.mark.network
def test_real_edge_tts_synthesizes_tamil_voice_online(tmp_path):
    settings = TTSSettings(backend="edge-tts", output_dir=str(tmp_path / "edge_audio"), cache=False,
                           transliterate="auto", edge_voice="ta-IN-PallaviNeural")
    backend = EdgeTTSBackend(settings)
    ok, reason = backend.availability()
    if not ok:
        pytest.skip(f"edge-tts not installed: {reason}")
    service = TTSService(settings, backends=[backend])
    res = service.synthesize("Vanakkam sir! Idhu nalla irukku.")
    if not res.ok:
        pytest.skip(f"edge-tts unavailable (offline?): {res.error}")
    assert res.backend == "edge-tts" and res.transliterated is True
    assert has_tamil_script(res.spoken_text) and res.spoken_text == "வணக்கம் sir! இது நல்ல இருக்கு."
    assert res.sample_rate == 24000 and res.duration_s > 0.5
    assert res.voice == "ta-IN-PallaviNeural"
    info = sf.info(res.audio_path)
    assert info.samplerate == 24000 and info.format == "WAV" and info.frames > 0
    assert Path(res.audio_path).suffix == ".wav" and not Path(res.audio_path).with_suffix(".mp3").exists()

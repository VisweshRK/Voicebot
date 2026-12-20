"""Streaming voice pipeline: sentence splitting, WAV merging, token+TTS events."""
from __future__ import annotations

import math
import wave

import numpy as np
import pytest
import soundfile as sf

from conftest import (
    RECOMMEND_CTX,
    RECOMMEND_JSON_BAD,
    RECOMMEND_JSON_OK,
    RECOMMEND_PRODUCTS,
    RECOMMEND_TEXT,
    RECOMMEND_TEXT_OK,
    FakeVoice,
    make_llm,
    write_tone_wav,
)

from llm_tts.config import PROJECT_ROOT
from llm_tts.fallback import rule_based_reply
from llm_tts.streaming import SentenceSplitter, StreamingVoicePipeline, merge_wavs
from llm_tts.tts import TTSResult, set_default_tts

SENTENCES = [
    "Puriyudhu sir!",
    "Modern-ah irukkura Metro Modern 3-Seater Sofa - grey fabric, price 18,999 rupees.",
    "Idhu ungalukku suit aaguma?",
]


# ---------------------------------------------------------------------------
# SentenceSplitter
# ---------------------------------------------------------------------------

def _split_all(chunks: list[str]) -> list[str]:
    sp = SentenceSplitter()
    out: list[str] = []
    for chunk in chunks:
        out.extend(sp.feed(chunk))
    out.extend(sp.flush())
    return out


def test_splitter_emits_strong_enders_immediately():
    sp = SentenceSplitter()
    assert sp.feed("Vanakkam sir! Enna venum?") == ["Vanakkam sir!", "Enna venum?"]
    assert sp.pending == ""
    assert sp.feed("") == []


def test_splitter_period_needs_following_whitespace_or_flush():
    sp = SentenceSplitter()
    assert sp.feed("Idhu nalla irukku. Vera edhavadhu irukka?") == ["Idhu nalla irukku.", "Vera edhavadhu irukka?"]

    sp = SentenceSplitter()
    assert sp.feed("Idhu nalla irukku.") == []          # held: could still be an abbreviation/decimal
    assert sp.pending == "Idhu nalla irukku."
    assert sp.feed(" Next") == ["Idhu nalla irukku."]
    assert sp.pending == "Next"


def test_splitter_abbreviations_and_decimals_are_not_sentence_ends():
    sp = SentenceSplitter()
    assert sp.feed("Price Rs. 18,999 rupees. Idhu") == ["Price Rs. 18,999 rupees."]
    assert sp.pending == "Idhu"

    sp = SentenceSplitter()
    assert sp.feed("Idhu 18.5 percent discount. ") == ["Idhu 18.5 percent discount."]
    assert sp.feed("Mr. Ravi-kku 1.5k kulla sofa venum. ") == ["Mr. Ravi-kku 1.5k kulla sofa venum."]
    assert sp.feed("Approx. 20,000 kulla. ") == ["Approx. 20,000 kulla."]


def test_splitter_keeps_closing_punctuation_and_quotes():
    sp = SentenceSplitter()
    assert sp.feed('He said "Vanakkam!" Idhu') == ['He said "Vanakkam!"']
    assert sp.pending == "Idhu"
    sp = SentenceSplitter()
    assert sp.feed("(Idhu nalla irukku.) Vera") == ["(Idhu nalla irukku.)"]
    assert sp.pending == "Vera"
    # A sentence ending in a closing quote followed by whitespace.
    sp = SentenceSplitter()
    assert sp.feed('"Super sir." Next') == ['"Super sir."']
    assert sp.pending == "Next"


def test_splitter_flush_returns_remainder_once():
    sp = SentenceSplitter()
    assert sp.feed("Vanakkam sir") == []
    assert sp.pending == "Vanakkam sir"
    assert sp.flush() == ["Vanakkam sir"]
    assert sp.flush() == [] and sp.pending == ""


def test_splitter_ignores_punctuation_only_segments():
    assert _split_all(["... ", "!!! ", "?"]) == []
    sp = SentenceSplitter()
    assert sp.feed("...") == [] and sp.flush() == []
    assert _split_all(["(?)", " Vanakkam!"]) == ["Vanakkam!"]


def test_splitter_handles_arbitrary_chunk_boundaries():
    text = RECOMMEND_TEXT_OK + " Vera colour-la irukka?"
    expected = SENTENCES + ["Vera colour-la irukka?"]
    for size in (1, 2, 3, 5, 11):
        chunks = [text[i:i + size] for i in range(0, len(text), size)]
        assert _split_all(chunks) == expected, f"chunk size {size}"


def test_splitter_devanagari_danda_ends_sentence_immediately():
    sp = SentenceSplitter()
    assert sp.feed("Vanakkam sir। Enna venum?") == ["Vanakkam sir।", "Enna venum?"]


# ---------------------------------------------------------------------------
# merge_wavs
# ---------------------------------------------------------------------------

def test_merge_wavs_same_rate_adds_gap(tmp_path):
    a = write_tone_wav(tmp_path / "a.wav", 8000, 0.25, 220)
    b = write_tone_wav(tmp_path / "b.wav", 8000, 0.25, 330)
    info = merge_wavs([a, b], tmp_path / "merged.wav")
    assert info["parts"] == 2 and info["sample_rate"] == 8000
    assert info["duration_s"] == pytest.approx(0.25 + 0.25 + 0.12, abs=0.002)
    assert info["path"] == str(tmp_path / "merged.wav")
    data, sr = sf.read(info["path"], dtype="float32")
    assert sr == 8000 and data.ndim == 1
    assert len(data) == pytest.approx(round(0.25 * 8000) * 2 + round(0.12 * 8000), abs=2)
    # gap is silent
    gap = data[round(0.25 * 8000): round(0.25 * 8000) + 100]
    assert np.max(np.abs(gap)) < 1e-3
    # PCM_16 subtype
    w = sf.info(info["path"])
    assert w.subtype == "PCM_16" and w.channels == 1
    with wave.open(info["path"], "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2


def test_merge_wavs_resamples_to_highest_rate_and_gap_zero(tmp_path):
    a = write_tone_wav(tmp_path / "a.wav", 8000, 0.25)
    b = write_tone_wav(tmp_path / "b.wav", 16000, 0.25)
    c = write_tone_wav(tmp_path / "c.wav", 24000, 0.25)
    info = merge_wavs([a, b, c], tmp_path / "merged.wav", gap_s=0.0)
    assert info["sample_rate"] == 24000 and info["parts"] == 3
    assert info["duration_s"] == pytest.approx(0.75, abs=0.002)
    data, sr = sf.read(info["path"], dtype="float32")
    assert sr == 24000 and len(data) == pytest.approx(0.75 * 24000, abs=2)


def test_merge_wavs_mixes_stereo_down_to_mono(tmp_path):
    sr = 8000
    t = np.arange(sr // 4) / sr
    left = 0.3 * np.sin(2 * math.pi * 220 * t)
    right = 0.1 * np.sin(2 * math.pi * 330 * t)
    stereo = tmp_path / "stereo.wav"
    sf.write(str(stereo), np.stack([left, right], axis=1).astype("float32"), sr, subtype="PCM_16")
    mono = write_tone_wav(tmp_path / "mono.wav", 16000, 0.25)
    info = merge_wavs([stereo, mono], tmp_path / "merged.wav", gap_s=0.0)
    out, out_sr = sf.read(info["path"], dtype="float32")
    assert out.ndim == 1 and out_sr == 16000
    assert info["duration_s"] == pytest.approx(0.5, abs=0.002)


def test_merge_wavs_skips_empty_segments_and_creates_parent_dir(tmp_path):
    a = write_tone_wav(tmp_path / "a.wav", 8000, 0.1)
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"")
    out = tmp_path / "nested" / "dir" / "merged.wav"
    info = merge_wavs([empty, a], out, gap_s=0.0)
    assert out.is_file() and info["parts"] == 1
    assert info["duration_s"] == pytest.approx(0.1, abs=0.002)


def test_merge_wavs_errors(tmp_path):
    a = write_tone_wav(tmp_path / "a.wav", 8000, 0.1)
    with pytest.raises(ValueError, match="at least one"):
        merge_wavs([], tmp_path / "x.wav")
    with pytest.raises(Exception):
        merge_wavs([tmp_path / "missing.wav"], tmp_path / "x.wav")
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"")
    with pytest.raises(ValueError, match="empty"):
        merge_wavs([empty], tmp_path / "x.wav")
    assert a.is_file()


# ---------------------------------------------------------------------------
# StreamingVoicePipeline - text only
# ---------------------------------------------------------------------------

def test_pipeline_text_only_emits_tokens_and_silent_sentence_events(tmp_path):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    pipe = StreamingVoicePipeline(llm=llm, tts=None, output_path=tmp_path / "out.wav")
    events = list(pipe.run(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))

    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == RECOMMEND_TEXT_OK
    sentence_events = [e for e in events if e["type"] == "sentence"]
    assert [e["text"] for e in sentence_events] == SENTENCES
    assert [e["index"] for e in sentence_events] == [0, 1, 2]
    assert all(e["epoch"] == 1 and e["audio_path"] == "" and e["backend"] == "none" for e in sentence_events)
    assert all(e["error"] is None and e["duration_s"] == 0.0 for e in sentence_events)
    assert not any(e["type"] == "reset" for e in events)

    final = events[-1]
    assert final["type"] == "final"
    assert final["assistant_text"] == RECOMMEND_TEXT_OK
    assert final["needs_clarification"] is False
    assert final["backend"] == "fake" and final["play"] == "recommend"
    assert final["audio_path"] == "" and final["audio_error"] is None
    assert final["audio_backend"] == "" and final["audio_duration_s"] == 0.0
    assert final["merged"] is False and final["audio_sample_rate"] == 0
    assert [s["text"] for s in final["sentences"]] == SENTENCES
    assert all(s["audio_path"] == "" and s["error"] is None for s in final["sentences"])
    assert not (tmp_path / "out.wav").exists()
    assert pipe.last_result == final


def test_pipeline_false_tts_also_means_text_only():
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    pipe = StreamingVoicePipeline(llm=llm, tts=False)
    final = pipe.reply_with_voice(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final["audio_path"] == "" and final["audio_error"] is None
    assert len(final["sentences"]) == 3


# ---------------------------------------------------------------------------
# StreamingVoicePipeline - with voice
# ---------------------------------------------------------------------------

def test_pipeline_with_fake_voice_merges_three_sentences(tmp_path, fake_voice):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    out = tmp_path / "reply.wav"
    pipe = StreamingVoicePipeline(llm=llm, tts=fake_voice, output_path=out)
    events = list(pipe.run(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))

    sentence_events = [e for e in events if e["type"] == "sentence"]
    assert [e["text"] for e in sentence_events] == SENTENCES
    assert all(e["backend"] == "fake-voice" and e["audio_path"] for e in sentence_events)
    assert all(e["epoch"] == 1 and e["error"] is None for e in sentence_events)

    final = events[-1]
    assert final["type"] == "final"
    assert final["audio_path"] == str(out) and out.is_file()
    assert final["audio_backend"] == "fake-voice"
    assert final["audio_duration_s"] == pytest.approx(0.99, abs=0.01)  # 3 * 0.25 + 2 * 0.12
    assert final["audio_sample_rate"] == 8000
    assert final["merged"] is True and final["audio_error"] is None
    assert [s["text"] for s in final["sentences"]] == SENTENCES
    assert [c["text"] for c in fake_voice.calls] == SENTENCES
    assert all(c["use_cache"] is True and c["voice"] is None for c in fake_voice.calls)

    info = sf.info(str(out))
    assert info.samplerate == 8000 and info.channels == 1 and info.subtype == "PCM_16"
    assert info.frames / info.samplerate == pytest.approx(0.99, abs=0.01)


def test_pipeline_single_sentence_is_not_merged(tmp_path, fake_voice):
    raw = '{"assistant_text": "Vanakkam sir! Ungalukku enna furniture venum?", "needs_clarification": true}'
    llm, _ = make_llm(raw)
    out = tmp_path / "one.wav"
    pipe = StreamingVoicePipeline(llm=llm, tts=fake_voice, output_path=out)
    final = pipe.reply_with_voice("Vanakkam", {}, [])
    assert [s["text"] for s in final["sentences"]] == ["Vanakkam sir!", "Ungalukku enna furniture venum?"]
    assert final["merged"] is True  # two sentences -> merged

    one = ('{"assistant_text": "Sure sir, Metro Modern 3-Seater Sofa price 18,999 rupees nalla irukku.", '
           '"needs_clarification": false}')
    llm1, _ = make_llm(one)
    out1 = tmp_path / "one_sentence.wav"
    final1 = StreamingVoicePipeline(llm=llm1, tts=fake_voice, output_path=out1).reply_with_voice(
        RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final1["backend"] == "fake" and final1["repaired"] is False
    assert len(final1["sentences"]) == 1
    assert final1["merged"] is False
    assert final1["audio_duration_s"] == pytest.approx(0.25, abs=0.01)
    assert final1["audio_path"] == str(out1)


def test_pipeline_voice_override_precedence(tmp_path, fake_voice):
    llm, _ = make_llm(RECOMMEND_JSON_OK, RECOMMEND_JSON_OK)
    pipe = StreamingVoicePipeline(llm=llm, tts=fake_voice, voice="pipe-voice", output_path=tmp_path / "v.wav")
    final = pipe.reply_with_voice(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final["voice"] == "pipe-voice"
    assert {c["voice"] for c in fake_voice.calls} == {"pipe-voice"}

    fake_voice.calls.clear()
    final = pipe.reply_with_voice(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS, voice="call-voice")
    assert final["voice"] == "call-voice"
    assert {c["voice"] for c in fake_voice.calls} == {"call-voice"}


def test_pipeline_uses_default_tts_when_not_passed(tmp_path, fake_voice):
    set_default_tts(fake_voice)
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    out = tmp_path / "default.wav"
    pipe = StreamingVoicePipeline(llm=llm, output_path=out)
    final = pipe.reply_with_voice(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final["audio_path"] == str(out) and final["audio_backend"] == "fake-voice"
    assert len(fake_voice.calls) == 3


def test_pipeline_default_output_path_is_contract_location():
    pipe = StreamingVoicePipeline(llm=object(), tts=None)
    assert pipe._default_output_path() == PROJECT_ROOT / "outputs" / "audio" / "output_audio.wav"


def test_pipeline_reset_discards_stale_audio(tmp_path):
    # Bad streamed draft (epoch 1) gets corrected by a guard retry (reset -> epoch 2).
    good = RECOMMEND_TEXT_OK
    llm, _ = make_llm(stream_outputs=[RECOMMEND_JSON_BAD], generate_outputs=[RECOMMEND_JSON_OK])
    voice = FakeVoice(tmp_path / "voice", delay=0.15)
    out = tmp_path / "final.wav"
    pipe = StreamingVoicePipeline(llm=llm, tts=voice, output_path=out)
    events = list(pipe.run(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))

    resets = [e for e in events if e["type"] == "reset"]
    assert [r["text"] for r in resets] == [good]
    sentence_events = [e for e in events if e["type"] == "sentence"]
    assert sentence_events, "expected sentence events for the final reply"
    assert {e["epoch"] for e in sentence_events} == {2}
    assert [e["text"] for e in sentence_events] == SENTENCES

    final = events[-1]
    assert final["assistant_text"] == good and "epoch" not in final
    assert [s["text"] for s in final["sentences"]] == SENTENCES
    assert final["audio_duration_s"] == pytest.approx(3 * 0.25 + 2 * 0.12, abs=0.01)
    assert final["audio_error"] is None and final["merged"] is True
    assert final["backend"] == "fake" and final["repaired"] is True
    # The bogus sentence from the rejected draft ("Puriyudhu sir!" is shared; the
    # invented-price sentence must never be synthesized).
    assert not any("17,499" in c["text"] for c in voice.calls)


def test_pipeline_reset_when_final_text_differs_without_explicit_reset(tmp_path):
    class FinalMismatchLLM:
        def stream_reply(self, user_text, conversation_context=None, retrieved_products=None):
            yield {"type": "token", "text": "Sure sir! "}
            yield {"type": "token", "text": "Idhu nalla irukku."}
            yield {"type": "final", "assistant_text": "Sure sir! Vera edhavadhu venuma? Illa idhuve ok-va?",
                   "needs_clarification": True, "backend": "fake", "used_fallback": False}

    llm = FinalMismatchLLM()
    voice = FakeVoice(tmp_path / "voice")
    out = tmp_path / "mismatch.wav"
    pipe = StreamingVoicePipeline(llm=llm, tts=voice, output_path=out)
    events = list(pipe.run("Three seater venum", {}, []))

    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "Sure sir! Idhu nalla irukku."
    resets = [e for e in events if e["type"] == "reset"]
    assert [r["text"] for r in resets] == ["Sure sir! Vera edhavadhu venuma? Illa idhuve ok-va?"]
    sentence_events = [e for e in events if e["type"] == "sentence"]
    assert {e["epoch"] for e in sentence_events} == {2}
    final_texts = ["Sure sir!", "Vera edhavadhu venuma?", "Illa idhuve ok-va?"]
    assert [e["text"] for e in sentence_events] == final_texts
    final = events[-1]
    assert final["assistant_text"] == "Sure sir! Vera edhavadhu venuma? Illa idhuve ok-va?"
    assert final["needs_clarification"] is True
    assert [s["text"] for s in final["sentences"]] == final_texts
    assert all("Idhu nalla irukku" not in c["text"] for c in voice.calls)
    assert final["audio_duration_s"] == pytest.approx(3 * 0.25 + 2 * 0.12, abs=0.01)


def test_pipeline_partial_tts_failure_keeps_good_sentences(tmp_path):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    voice = FakeVoice(tmp_path / "voice", fail_on=("18,999",))
    out = tmp_path / "partial.wav"
    final = StreamingVoicePipeline(llm=llm, tts=voice, output_path=out).reply_with_voice(
        RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final["audio_path"] == str(out) and out.is_file()
    assert final["audio_error"] == "some sentences failed to synthesize"
    assert final["merged"] is True
    assert final["audio_duration_s"] == pytest.approx(2 * 0.25 + 0.12, abs=0.01)
    assert [s["audio_path"] != "" for s in final["sentences"]] == [True, False, True]
    assert final["sentences"][1]["error"] == "fake synthesis failure"
    assert final["audio_backend"] == "fake-voice"


def test_pipeline_tts_exception_is_reported_per_sentence(tmp_path):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    voice = FakeVoice(tmp_path / "voice", raise_on=("Modern-ah",))
    out = tmp_path / "raised.wav"
    events = list(StreamingVoicePipeline(llm=llm, tts=voice, output_path=out).run(
        RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    sentence_events = [e for e in events if e["type"] == "sentence"]
    assert len(sentence_events) == 3
    bad = [e for e in sentence_events if e["error"]]
    assert len(bad) == 1 and bad[0]["text"].startswith("Modern-ah")
    assert "RuntimeError: fake TTS exploded" in bad[0]["error"]
    assert bad[0]["audio_path"] == "" and bad[0]["backend"] == "none" and bad[0]["duration_s"] == 0.0
    final = events[-1]
    assert final["audio_error"] == "some sentences failed to synthesize"
    assert final["audio_duration_s"] == pytest.approx(2 * 0.25 + 0.12, abs=0.01)


def test_pipeline_all_sentences_failing_returns_text_only(tmp_path):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    voice = FakeVoice(tmp_path / "voice", raise_on=(" ",))  # every multi-word sentence explodes
    out = tmp_path / "none.wav"
    final = StreamingVoicePipeline(llm=llm, tts=voice, output_path=out).reply_with_voice(
        RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final["assistant_text"] == RECOMMEND_TEXT_OK
    assert final["audio_path"] == "" and not out.exists()
    assert final["audio_error"].startswith("speech synthesis failed for every sentence")
    assert "RuntimeError: fake TTS exploded" in final["audio_error"]
    assert final["audio_backend"] == "" and final["audio_duration_s"] == 0.0 and final["merged"] is False
    assert len(final["sentences"]) == 3
    assert all(s["audio_path"] == "" and "RuntimeError" in (s["error"] or "") for s in final["sentences"])


def test_pipeline_mixed_sample_rates_across_sentences_are_resampled(tmp_path):
    class VaryingVoice(FakeVoice):
        def synthesize(self, text, voice=None, use_cache=True):
            self._n += 1
            path = self.root / f"vary_{self._n}.wav"
            sr = 8000 if self._n == 1 else 16000
            write_tone_wav(path, sr, 0.25)
            return TTSResult(text=text, spoken_text=text, audio_path=str(path), backend="fake-voice",
                             voice="x", sample_rate=sr, duration_s=0.25, latency_s=0.0)

    llm, _ = make_llm(RECOMMEND_JSON_OK)
    voice = VaryingVoice(tmp_path / "vary")
    out = tmp_path / "mixed.wav"
    final = StreamingVoicePipeline(llm=llm, tts=voice, output_path=out).reply_with_voice(
        RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    assert final["audio_sample_rate"] == 16000 and final["audio_path"] == str(out)
    assert final["audio_duration_s"] == pytest.approx(3 * 0.25 + 2 * 0.12, abs=0.01)


# ---------------------------------------------------------------------------
# StreamingVoicePipeline - degenerate LLM streams, callbacks
# ---------------------------------------------------------------------------

def test_pipeline_broken_llm_stream_falls_back_to_stream_error_event(tmp_path):
    class BrokenStreamLLM:
        def stream_reply(self, user_text, conversation_context=None, retrieved_products=None):
            raise RuntimeError("boom")
            yield  # pragma: no cover - makes this a generator function

    pipe = StreamingVoicePipeline(llm=BrokenStreamLLM(), tts=None, output_path=tmp_path / "x.wav")
    events = list(pipe.run("Three seater venum", {}, []))
    assert [e["type"] for e in events] == ["final"]
    final = events[0]
    assert final["backend"] == "stream"
    assert final["error"] == "RuntimeError: boom"
    assert final["assistant_text"] == "" and final["needs_clarification"] is True
    assert final["audio_path"] == "" and final["audio_error"] is None
    assert final["sentences"] == [] and final["merged"] is False


def test_pipeline_broken_llm_stream_after_tokens_keeps_partial_text(tmp_path, fake_voice):
    class MidBrokenLLM:
        def stream_reply(self, user_text, conversation_context=None, retrieved_products=None):
            yield {"type": "token", "text": "Vanakkam sir! "}
            raise RuntimeError("mid boom")

    pipe = StreamingVoicePipeline(llm=MidBrokenLLM(), tts=fake_voice, output_path=tmp_path / "x.wav")
    events = list(pipe.run("Vanakkam", {}, []))
    types = [e["type"] for e in events]
    assert types[0] == "token" and types[-1] == "final" and "reset" not in types
    final = events[-1]
    assert final["backend"] == "stream" and final["error"] == "RuntimeError: mid boom"
    assert final["assistant_text"] == "Vanakkam sir! "
    assert [s["text"] for s in final["sentences"]] == ["Vanakkam sir!"]
    assert final["audio_path"] == str(tmp_path / "x.wav")


def test_pipeline_stream_ending_without_final_event(tmp_path):
    class NoFinalLLM:
        def stream_reply(self, user_text, conversation_context=None, retrieved_products=None):
            yield {"type": "token", "text": "Vanakkam sir! "}
            yield {"type": "token", "text": "Enna venum?"}

    pipe = StreamingVoicePipeline(llm=NoFinalLLM(), tts=None, output_path=tmp_path / "x.wav")
    final = pipe.reply_with_voice("Vanakkam", {}, [])
    assert final["backend"] == "stream"
    assert final["error"] == "stream ended without a final event"
    assert final["assistant_text"] == "Vanakkam sir! Enna venum?"
    assert final["needs_clarification"] is False


def test_pipeline_on_event_callback_receives_events_and_errors_are_swallowed(tmp_path):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    seen: list[dict] = []

    def callback(ev):
        seen.append(ev)
        raise ValueError("UI callback bug must be ignored")

    pipe = StreamingVoicePipeline(llm=llm, tts=None, on_event=callback, output_path=tmp_path / "x.wav")
    events = list(pipe.run(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    assert seen == events
    assert events[-1]["type"] == "final"


def test_pipeline_unclear_speech_repeat_play_is_spoken(tmp_path, fake_voice):
    llm, backend = make_llm()
    out = tmp_path / "repeat.wav"
    pipe = StreamingVoicePipeline(llm=llm, tts=fake_voice, output_path=out)
    final = pipe.reply_with_voice("uhmm ... ka ... th ...", {}, [])
    assert final["backend"] == "guard" and final["needs_clarification"] is True
    assert final["play"] == "repeat" and backend.stream_calls == []
    assert "?" in final["assistant_text"]
    assert final["audio_path"] == str(out) and out.is_file()
    assert [s["text"] for s in final["sentences"]] == [
        "Sorry sir, enakku konjam puriyala.",
        "Konjam clear-ah, once more sollunga?",
    ]


def test_pipeline_over_budget_fallback_reply_is_grounded(tmp_path, fake_voice):
    # Guard rejects the bad streamed draft and falls back to the deterministic rule reply.
    from conftest import S1

    llm, _ = make_llm(stream_outputs=[RECOMMEND_JSON_BAD], generate_outputs=[RECOMMEND_JSON_BAD])
    events = list(StreamingVoicePipeline(llm=llm, tts=fake_voice, output_path=tmp_path / "fb.wav").run(
        RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS))
    final = events[-1]
    rule = rule_based_reply(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS).assistant_text
    assert final["assistant_text"] == rule and final["backend"] == "fallback"
    resets = [e for e in events if e["type"] == "reset"]
    assert [r["text"] for r in resets] == [rule]
    assert {e["epoch"] for e in events if e["type"] == "sentence"} == {2}
    assert final["audio_path"] == str(tmp_path / "fb.wav")
    assert not any("17,499" in c["text"] for c in fake_voice.calls)


def test_pipeline_closes_worker_when_consumer_stops_early(tmp_path, fake_voice):
    llm, _ = make_llm(RECOMMEND_JSON_OK)
    pipe = StreamingVoicePipeline(llm=llm, tts=fake_voice, output_path=tmp_path / "early.wav")
    gen = pipe.run(RECOMMEND_TEXT, RECOMMEND_CTX, RECOMMEND_PRODUCTS)
    first = next(gen)
    assert first["type"] in {"token", "sentence"}
    gen.close()  # must not hang or raise

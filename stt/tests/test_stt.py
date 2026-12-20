import math
import subprocess
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import transcriber
from normalize import normalize_text
from service import app

@pytest.mark.parametrize(("raw", "expected"), [
    ("எனக்கு ஒரு சோபா வேணும் இருபதாயிரம் குள்ள", "enakku oru sofa venum 20000 kulla"),
    ("twenty k budget la kattil venum", "20000 budget la bed venum"),
    ("20k kulla irukanum", "20000 kulla irukanum"),
    ("20 k", "20000"),
    ("20 thousand", "20000"),
    ("twenty five thousand", "25000"),
    ("ஒன்றரை லட்சம்", "150000"),
    ("irubathayiram budget", "20000 budget"),
    ("1.5 lakh", "150000"),
    ("₹20,000", "20000"),
    ("three seater venum", "3 seater venum"),
    ("couch venum", "sofa venum"),
    ("settee", "sofa"),
    ("சோப்பா", "sofa"),
    ("3 சிட்டார்", "3 seater"),
    ("சிட்டார்", "chiththar"),
    ("ennaku oru round sofa venum", "enakku oru round sofa venum"),
    ("எனக்கு ஒரு ரவுண்ட் சோபா வேணும்", "enakku oru round sofa venum"),
    ("என்னக்கு ஒரு ரௌண்டு சோப்பா வேணும்", "enakku oru round sofa venum"),
    ("bero", "wardrobe"),
    ("cupboard", "wardrobe"),
    ("mejai", "table"),
    ("mesai", "table"),
    ("cot", "bed"),
    ("venum kulla oru", "venum kulla oru"),
    ("modern-ah", "modern-ah"),
    ("unknown product", "unknown product"),
    ("", ""),
])
def test_normalize(raw, expected):
    assert normalize_text(raw) == expected

def make_wav(path, seconds=1):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(int(3000 * math.sin(2 * math.pi * 440 * i / 16000)).to_bytes(2, "little", signed=True)
                                 for i in range(int(16000 * seconds))))

class Fake:
    def transcribe(self, path):
        return "Oru sofa venum"

@pytest.fixture
def fake_backend(monkeypatch):
    monkeypatch.setattr(transcriber, "_backend", ("fake", Fake()))

def test_short_invalid_and_empty(tmp_path, fake_backend, monkeypatch):
    path = tmp_path / "short.wav"
    make_wav(path, 0.2)
    assert transcriber.transcribe_audio(str(path))["status"] == "too_short"
    assert transcriber.transcribe_audio(str(tmp_path / "missing"))["status"] == "error"
    make_wav(path)
    monkeypatch.setattr(Fake, "transcribe", lambda self, path: "")
    assert transcriber.transcribe_audio(str(path))["status"] == "empty"

def test_long(tmp_path, fake_backend):
    path = tmp_path / "long.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * int(16000 * 60.1))
    assert transcriber.transcribe_audio(str(path))["status"] == "error"

def test_clip_beyond_old_limit(tmp_path, fake_backend):
    path = tmp_path / "longer.wav"
    make_wav(path, 16)
    data = transcriber.transcribe_audio(str(path))
    assert data["status"] == "ok"
    assert data["duration_ms"] == 16000

def test_raw_only_skips_normalization(tmp_path, fake_backend, monkeypatch):
    path = tmp_path / "raw.wav"
    make_wav(path)
    def fail_if_called(text):
        raise AssertionError("Normalization should be skipped")
    monkeypatch.setattr(transcriber, "normalize_text", fail_if_called)
    data = transcriber.transcribe_audio(str(path), raw_only=True)
    assert data["status"] == "ok"
    assert data["raw_text"] == "Oru sofa venum"
    assert data["normalized_text"] == ""

def test_digital_silence(tmp_path, fake_backend):
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 16000)
    assert transcriber.transcribe_audio(str(path))["status"] == "empty"

def test_primary_falls_back_once(monkeypatch):
    calls = []
    def unavailable():
        raise RuntimeError("primary unavailable")
    def fallback():
        calls.append("loaded")
        return Fake()
    monkeypatch.setenv("STT_BACKEND", "sravaani")
    monkeypatch.setattr(transcriber, "_backend", None)
    monkeypatch.setattr(transcriber, "SraVaani", unavailable)
    monkeypatch.setattr(transcriber, "Whisper", fallback)
    first = transcriber.get_backend()
    assert first[0] == "whisper"
    assert transcriber.get_backend() is first
    assert calls == ["loaded"]

def test_service_wav_ogg(tmp_path, fake_backend):
    wav = tmp_path / "test.wav"
    ogg = tmp_path / "test.ogg"
    make_wav(wav)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libopus", str(ogg)], check=True)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"ok": True}
        for path in (wav, ogg):
            with path.open("rb") as f:
                response = client.post("/transcribe", files={"audio": (path.name, f)}, data={"session_id": "demo"})
            data = response.json()
            assert response.status_code == 200
            assert data["session_id"] == "demo"
            assert data["status"] == "ok"
            assert data["normalized_text"] == "oru sofa venum"
            assert data["language"] == "ta"
            assert data["duration_ms"] >= 500
            assert isinstance(data["latency_ms"], int)
        assert client.post("/transcribe").json()["status"] == "error"

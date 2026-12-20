"""Shared fixtures and fakes for the Person 2 test-suite."""
from __future__ import annotations

import json
import math
import struct
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_tts.config import LLMSettings, TTSSettings  # noqa: E402
from llm_tts.llm import ChatBackend, SalesLLM  # noqa: E402
from llm_tts.tts import TTSBackend, TTSBackendError, TTSResult, TTSService  # noqa: E402

# ---------------------------------------------------------------------------
# WAV helper
# ---------------------------------------------------------------------------

def write_tone_wav(path: str | Path, sample_rate: int = 8000, duration: float = 0.25, freq: float = 220.0) -> Path:
    """Write a small mono 16-bit PCM WAV tone (real, playable audio)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(sample_rate * duration))
    frames = bytearray()
    for i in range(n):
        frames += struct.pack("<h", int(3000 * math.sin(2 * math.pi * freq * i / sample_rate)))
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return p


# ---------------------------------------------------------------------------
# Sample products / turns
# ---------------------------------------------------------------------------

S1 = {"id": "S1", "name": "Metro Modern 3-Seater Sofa", "category": "sofa", "price": 18999, "colour": "grey",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}
S2 = {"id": "S2", "name": "Urban Charcoal 3-Seater Sofa", "category": "sofa", "price": 24500, "colour": "charcoal",
      "material": "velvet", "seating_capacity": 3, "availability": "in stock"}
S3 = {"id": "S3", "name": "Cozy Nest 3-Seater Sofa", "category": "sofa", "price": 15499, "colour": "brown",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}
S4 = {"id": "S4", "name": "Ocean Blue 3-Seater Sofa", "category": "sofa", "price": 19999, "colour": "blue",
      "material": "fabric", "seating_capacity": 3, "availability": "in stock"}
L1 = {"id": "L1", "name": "Snug 2-Seater Loveseat", "category": "sofa", "price": 14999, "colour": "teal",
      "material": "fabric", "seating_capacity": 2, "availability": "in stock"}

# "Konjam modern-ah irukanum" with [S1, S4] -> play "recommend": Metro Modern, 18,999.
RECOMMEND_TEXT = "Konjam modern-ah irukanum"
RECOMMEND_CTX = {"category": "sofa", "budget": 20000, "seating": 3, "style": "modern"}
RECOMMEND_PRODUCTS = [S1, S4]
RECOMMEND_TEXT_OK = (
    "Puriyudhu sir! Modern-ah irukkura Metro Modern 3-Seater Sofa - grey fabric, price 18,999 rupees. "
    "Idhu ungalukku suit aaguma?"
)
RECOMMEND_JSON_OK = json.dumps({"assistant_text": RECOMMEND_TEXT_OK, "needs_clarification": False})
# invents 17,499 and omits the exact price -> guard rejects (invented_number + missing_price)
RECOMMEND_TEXT_BAD = (
    "Puriyudhu sir! Metro Modern 3-Seater Sofa price 17,499 rupees. Idhu ungalukku suit aaguma?"
)
RECOMMEND_JSON_BAD = json.dumps({"assistant_text": RECOMMEND_TEXT_BAD, "needs_clarification": False})

NO_PRODUCTS_TEXT = "Enakku oru king size water bed venum. Irukka?"
NO_PRODUCTS_OK = "Sorry sir, ippo bed options edhuvum stock-la illa. Vera category illa budget la paakalama?"
NO_PRODUCTS_JSON_OK = json.dumps({"assistant_text": NO_PRODUCTS_OK, "needs_clarification": True})
NO_PRODUCTS_PARROT = "Puriyudhu sir! Enakku oru king size water bed venum, irukka? Irukka paakalama? Illa paakalama?"
NO_PRODUCTS_JSON_PARROT = json.dumps({"assistant_text": NO_PRODUCTS_PARROT, "needs_clarification": True})


# ---------------------------------------------------------------------------
# Fake LLM backend
# ---------------------------------------------------------------------------

class FakeBackend(ChatBackend):
    """Deterministic chat backend: returns queued outputs (strings or exceptions).

    ``stream`` splits each output into small chunks so the streamed JSON field
    extractor is exercised across arbitrary token boundaries.
    """

    name = "fake"

    def __init__(
        self,
        generate_outputs: list | None = None,
        stream_outputs: list | None = None,
        chunk_size: int = 7,
    ) -> None:
        self.generate_outputs = list(generate_outputs or [])
        self.stream_outputs = list(stream_outputs if stream_outputs is not None else (generate_outputs or []))
        self.chunk_size = chunk_size
        self.generate_calls: list[list[dict[str, str]]] = []
        self.stream_calls: list[list[dict[str, str]]] = []

    def generate(self, messages, params):
        self.generate_calls.append(messages)
        if not self.generate_outputs:
            raise RuntimeError("FakeBackend: no generate output left")
        out = self.generate_outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def stream(self, messages, params):
        self.stream_calls.append(messages)
        if not self.stream_outputs:
            raise RuntimeError("FakeBackend: no stream output left")
        out = self.stream_outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, (list, tuple)):
            for piece in out:
                if isinstance(piece, Exception):
                    raise piece
                yield piece
            return
        text = str(out)
        for i in range(0, len(text), self.chunk_size):
            yield text[i: i + self.chunk_size]


def make_llm(*outputs, settings: LLMSettings | None = None, **kwargs) -> tuple[SalesLLM, FakeBackend]:
    """Build an LLM over a FakeBackend.

    Positional ``outputs`` feed both generate and stream; keyword
    ``generate_outputs`` / ``stream_outputs`` configure them independently.
    """
    if "generate_outputs" in kwargs or "stream_outputs" in kwargs:
        gen = kwargs.pop("generate_outputs", None)
        stream = kwargs.pop("stream_outputs", None)
        backend = FakeBackend(generate_outputs=gen or [], stream_outputs=stream, **kwargs)
    else:
        backend = FakeBackend(list(outputs), **kwargs)
    return SalesLLM(backend=backend, settings=settings or LLMSettings()), backend


# ---------------------------------------------------------------------------
# Fake TTS backends / services
# ---------------------------------------------------------------------------

class FakeTTSBackend(TTSBackend):
    """Backend for TTSService tests (real WAV, controllable failure)."""

    def __init__(self, name: str = "fake", available: bool = True, reason: str = "ok", fail: bool = False,
                 sample_rate: int = 8000, duration: float = 0.25) -> None:
        self.name = name
        self._available = available
        self._reason = reason
        self.fail = fail
        self.sample_rate = sample_rate
        self.duration = duration
        self.calls: list[dict] = []

    def availability(self):
        return self._available, self._reason

    def synthesize(self, text, out_path, voice=None):
        self.calls.append({"text": text, "voice": voice, "out_path": str(out_path)})
        if self.fail:
            raise TTSBackendError(f"{self.name} failed on purpose")
        write_tone_wav(out_path, self.sample_rate, self.duration)
        return self.sample_rate, self.duration


class FakeVoice:
    """Duck-typed TTSService for StreamingVoicePipeline tests."""

    def __init__(self, root: str | Path, duration: float = 0.25, sample_rate: int = 8000,
                 fail_on: tuple[str, ...] = (), raise_on: tuple[str, ...] = (), delay: float = 0.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.duration = duration
        self.sample_rate = sample_rate
        self.fail_on = fail_on
        self.raise_on = raise_on
        self.delay = delay
        self.calls: list[dict] = []
        self._n = 0
        self._lock = threading.Lock()

    def synthesize(self, text, voice=None, use_cache=True):
        with self._lock:
            self._n += 1
            idx = self._n
            self.calls.append({"text": text, "voice": voice, "use_cache": use_cache})
        if self.delay:
            time.sleep(self.delay)
        if any(s in text for s in self.raise_on):
            raise RuntimeError("fake TTS exploded")
        if any(s in text for s in self.fail_on):
            return TTSResult(text=text, backend="none", error="fake synthesis failure")
        path = self.root / f"voice_{idx}.wav"
        write_tone_wav(path, self.sample_rate, self.duration)
        return TTSResult(
            text=text, spoken_text=text, audio_path=str(path), backend="fake-voice", voice=voice or "fake",
            sample_rate=self.sample_rate, duration_s=self.duration, latency_s=0.01, cached=False,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tts_settings(tmp_path):
    return TTSSettings(backend="auto", output_dir=str(tmp_path / "audio"), cache=True, transliterate="never")


@pytest.fixture
def fake_voice(tmp_path):
    return FakeVoice(tmp_path / "fake_voice")


@pytest.fixture(autouse=True)
def _restore_module_singletons():
    """Never leak default LLM/TTS instances between tests."""
    yield
    from llm_tts import llm as llm_mod
    from llm_tts import tts as tts_mod

    llm_mod.set_default_llm(None)
    tts_mod.set_default_tts(None)

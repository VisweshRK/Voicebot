"""Local, one-clip-at-a-time speech recognition."""
import logging
import os
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

# Runtime inference is always local. Model downloads are a separate command.
os.environ["HF_HUB_OFFLINE"] = "1"

if __package__:
    from .normalize import normalize_text
else:
    from normalize import normalize_text

log = logging.getLogger(__name__)
_backend = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()
SRAVAANI_REPO = "ARTPARK-IISc/SraVaani-1.0"
FURNITURE_HINTS = (
    "சோபா, கட்டில், மேசை, அலமாரி, நாற்காலி, பட்ஜெட், விலை, கலர், சீட்டர், "
    "sofa, bed, wardrobe, dining table, chair, recliner, sofa venum, "
    "2 seater, 3 seater, 4 seater, 6 seater, L-shape, modern, wooden, fabric, velvet, leather, "
    "brown, grey, blue, beige, white, black, budget, price, colour, color, material, "
    "kulla, irukka, evlo, vera options, compare pannunga, cheap, costly"
)

class SraVaani:
    def __init__(self):
        import torch
        from transformers import AutoModel
        from huggingface_hub import get_token
        token = os.environ.get("HF_TOKEN") or get_token()
        # Cached models can be used offline without a token.
        self.model = AutoModel.from_pretrained(
            SRAVAANI_REPO, trust_remote_code=True, token=token,
            local_files_only=True
        ).to("cpu").float().eval()
        self.torch = torch

    def transcribe(self, path):
        with self.torch.inference_mode():
            hypotheses = self.model.transcribe(str(path), return_hypotheses=True)
        return hypotheses[0].text if hypotheses else ""

class Whisper:
    def __init__(self):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(os.getenv("WHISPER_SIZE", "small"), device="cpu",
                                  compute_type="int8", local_files_only=True,
                                  cpu_threads=min(4, os.cpu_count() or 1))
        self.language = os.getenv("STT_LANG", "ta") or None

    def transcribe(self, path, use_hints=False):
        return self._transcribe(path, max_tokens=None, use_hints=use_hints)

    def warm_up(self, path):
        self._transcribe(path, max_tokens=1)

    def _transcribe(self, path, max_tokens, use_hints=False):
        import numpy as np
        # The common converter already produces 16 kHz mono PCM.
        with wave.open(str(path), "rb") as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        audio = samples.astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(audio, language=self.language, task="transcribe",
                                            vad_filter=True, beam_size=3, temperature=0.0,
                                            repetition_penalty=1.1,
                                            no_speech_threshold=0.6,
                                            condition_on_previous_text=False,
                                            max_new_tokens=max_tokens,
                                            hotwords=FURNITURE_HINTS if use_hints else None)
        segments = list(segments)
        if segments:
            log.info("whisper_segments=%d last_segment_end_ms=%d audio_ms=%d",
                     len(segments), round(segments[-1].end * 1000),
                     round(len(audio) / 16))
        return " ".join(segment.text.strip() for segment in segments).strip()

_fallback_used = False


def get_backend():
    global _backend, _fallback_used
    with _load_lock:
        if _backend is not None:
            return _backend
        name = os.getenv("STT_BACKEND", "sravaani").lower()
        if name == "sravaani":
            try:
                _backend = ("sravaani", SraVaani())
                _fallback_used = False
            except Exception:
                log.exception("SraVaani failed to load; falling back to cached Whisper")
                _backend = ("whisper", Whisper())
                _fallback_used = True
        elif name == "whisper":
            _backend = ("whisper", Whisper())
            _fallback_used = False
        else:
            raise ValueError("STT_BACKEND must be sravaani or whisper")
        log.info("Loaded STT backend %s (fallback_used=%s)", _backend[0], _fallback_used)
        return _backend

def _detect_language(raw: str) -> str:
    if not raw or not raw.strip():
        return "ta"
    has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in raw)
    if has_tamil:
        return "ta"
    return "en"


def result(status, duration=0, latency=0, raw="", normalized="", error=None, language=None, engine="none", fallback_used=False):
    detected = language or _detect_language(raw)
    data = {"raw_text": raw, "normalized_text": normalized, "language": detected,
            "duration_ms": duration, "latency_ms": latency, "status": status,
            "engine": engine, "fallback_used": bool(fallback_used)}
    if status == "error":
        data["error"] = error or "Transcription failed"
    return data

def convert_audio(source, dest):
    # Decode just beyond the limit to detect oversized clips.
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe", "-i", str(source),
         "-t", "60.001", "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(dest)],
        capture_output=True, timeout=45, check=False)
    if proc.returncode:
        raise ValueError("Audio could not be decoded")
    with wave.open(str(dest), "rb") as audio:
        return round(audio.getnframes() * 1000 / audio.getframerate())

def transcribe_audio(audio_path: str, *, use_hints: bool = False, raw_only: bool = False) -> dict:
    start = time.perf_counter()
    duration = 0
    def elapsed():
        return round((time.perf_counter() - start) * 1000)
    try:
        with tempfile.TemporaryDirectory(prefix="stt-") as tmp:
            wav = Path(tmp) / "audio.wav"
            stage = time.perf_counter()
            duration = convert_audio(audio_path, wav)
            log.info("convert_ms=%d", round((time.perf_counter() - stage) * 1000))
            if duration < 500:
                return result("too_short", duration, elapsed())
            if duration > 60000:
                return result("error", duration, elapsed(), error="Audio exceeds 60 seconds")
            # Exact digital silence contains no speech. This is not speech detection.
            with wave.open(str(wav), "rb") as audio:
                if not any(audio.readframes(audio.getnframes())):
                    return result("empty", duration, elapsed())
            stage = time.perf_counter()
            name, backend = get_backend()
            used_fallback = _fallback_used
            with _infer_lock:
                if isinstance(backend, Whisper):
                    raw = backend.transcribe(wav, use_hints=use_hints)
                else:
                    try:
                        raw = backend.transcribe(wav)
                    except Exception:
                        log.exception("SraVaani inference failed; falling back to Whisper for this request")
                        name = "whisper"
                        used_fallback = True
                        raw = Whisper().transcribe(wav, use_hints=use_hints)
            log.info("backend=%s fallback_used=%s model_ms=%d", name, used_fallback, round((time.perf_counter() - stage) * 1000))
            stage = time.perf_counter()
            normalized = "" if raw_only else normalize_text(raw)
            log.info("normalize_ms=%d", round((time.perf_counter() - stage) * 1000))
            return result("ok" if raw.strip() else "empty", duration, elapsed(), raw, normalized,
                          engine=name, fallback_used=used_fallback)
    except Exception as exc:
        log.exception("Transcription failed")
        return result("error", duration, elapsed(), error=str(exc)[:200] or type(exc).__name__)

def warm_up():
    """Load once and exercise inference using a silent, local WAV."""
    name, backend = get_backend()
    with tempfile.TemporaryDirectory(prefix="stt-warmup-") as tmp:
        path = Path(tmp) / "warmup.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 16000)
        with _infer_lock:
            if hasattr(backend, "warm_up"):
                backend.warm_up(path)
            else:
                backend.transcribe(path)
    log.info("Warm-up completed for %s", name)

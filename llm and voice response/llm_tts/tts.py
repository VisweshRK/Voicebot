"""Text-to-speech for the Tanglish sales assistant (Person 2).

Backends (tried in order, selected with ``TTS_BACKEND``)
--------------------------------------------------------
1. **IndicF5** (``ai4bharat/IndicF5``) - the AI4Bharat Tamil/Indic TTS model the
   roadmap asks to evaluate.  It is a *gated* Hugging Face model (HTTP 401
   without a token) and needs ``torch`` + ``transformers`` + a reference audio
   clip.  :class:`IndicF5Backend` is a complete adapter; it reports exactly what
   is missing in :meth:`IndicF5Backend.availability` and is used automatically
   as soon as those requirements are met.
2. **Edge TTS** (default working backend) - Microsoft neural voices, Tamil
   ``ta-IN-PallaviNeural`` (female, default) / ``ta-IN-ValluvarNeural`` (male).
   Needs internet.  Produces MP3 which is decoded to a real PCM WAV with
   ``soundfile`` (libsndfile), so the output contract (WAV) is always met.
3. **Windows SAPI** (offline last resort) - ``System.Speech`` through
   PowerShell.  Only the installed English voices are used; Roman Tanglish is
   sent as-is (no Tamil script, because no Tamil SAPI voice is installed).
4. **none** - no audio; the caller keeps the text reply
   (``TTSResult.audio_path == ""``, ``error`` explains why).

The public contract is :func:`generate_speech` (plus :class:`TTSService` for
more control)::

    generate_speech(text) -> path of a playable WAV file ("" when TTS failed)

Every synthesis is cached in ``outputs/audio/tts_cache`` keyed by the text and
voice settings, so replaying a demo turn is instant.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .config import TTSSettings
from .tanglish import prepare_text_for_tts

DEFAULT_AUDIO_NAME = "output_audio.wav"
_TTS_CACHE_VERSION = "2"


class TTSBackendError(RuntimeError):
    """A TTS backend failed for this utterance."""


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------

@dataclass
class TTSResult:
    text: str
    spoken_text: str = ""
    audio_path: str = ""
    backend: str = "none"
    voice: str = ""
    sample_rate: int = 0
    duration_s: float = 0.0
    latency_s: float = 0.0
    cached: bool = False
    transliterated: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.audio_path)

    def to_contract(self) -> dict[str, Any]:
        """What the central backend needs: a playable WAV path (or "" + error)."""
        return {
            "audio_path": self.audio_path,
            "backend": self.backend,
            "text": self.spoken_text or self.text,
            "transliterated": self.transliterated,
            "duration_s": round(self.duration_s, 3),
            "error": self.error,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"ok": self.ok}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wav_info(path: str | os.PathLike[str]) -> tuple[int, float]:
    """Return ``(sample_rate, duration_s)`` of a WAV file; raises on bad files."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size <= 44:
        raise TTSBackendError(f"audio file missing or empty: {p}")
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(p))
        if info.frames <= 0 or info.samplerate <= 0:
            raise TTSBackendError(f"audio file has no samples: {p}")
        return int(info.samplerate), float(info.frames) / float(info.samplerate)
    except ImportError:  # pragma: no cover - soundfile is a declared dependency
        with wave.open(str(p), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            if frames <= 0 or sr <= 0:
                raise TTSBackendError(f"WAV has no samples: {p}")
            return int(sr), frames / float(sr)
    except TTSBackendError:
        raise
    except Exception as exc:
        raise TTSBackendError(f"unreadable audio file {p}: {exc}") from exc


def _run_coroutine(coro: Any) -> Any:
    """Run a coroutine even if the calling thread already has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in caller thread
            box["error"] = exc

    thread = threading.Thread(target=_runner, name="tts-asyncio")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Backend interface
# ---------------------------------------------------------------------------

class TTSBackend:
    name = "base"

    def availability(self) -> tuple[bool, str]:  # pragma: no cover - interface
        raise NotImplementedError

    def synthesize(self, text: str, out_path: Path, voice: str | None = None) -> tuple[int, float]:
        """Synthesize ``text`` into a WAV file at ``out_path``.

        Returns ``(sample_rate, duration_s)``; raises :class:`TTSBackendError`.
        """
        raise NotImplementedError  # pragma: no cover


# ---------------------------------------------------------------------------
# 1) IndicF5 (primary target, gated Hugging Face model)
# ---------------------------------------------------------------------------

class IndicF5Backend(TTSBackend):
    """Adapter for ``ai4bharat/IndicF5`` (gated, needs torch + a reference clip).

    Requirements (all checked by :meth:`availability`):

    * accept the licence at https://huggingface.co/ai4bharat/IndicF5 and export
      ``HF_TOKEN``;
    * ``pip install torch transformers soundfile numpy`` (CPU is enough, slow);
    * ``INDICF5_REF_AUDIO`` = short (3-8 s) clean Tamil WAV clip of the target
      speaker, ``INDICF5_REF_TEXT`` = its exact Tamil transcript.

    The model repo ships only Punjabi/Marathi reference prompts, so a Tamil
    reference clip is strongly recommended for Tamil output.
    """

    name = "indicf5"
    SAMPLE_RATE = 24000

    def __init__(self, settings: TTSSettings) -> None:
        self.settings = settings
        self._model: Any = None
        self._lock = threading.Lock()

    def _token(self) -> str:
        return self.settings.hf_token or os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")

    def availability(self) -> tuple[bool, str]:
        if self._model is not None:
            return True, "loaded"
        problems: list[str] = []
        missing = [pkg for pkg in ("torch", "transformers", "soundfile", "numpy") if importlib.util.find_spec(pkg) is None]
        if missing:
            problems.append("missing Python packages: " + ", ".join(missing) + " (pip install torch transformers soundfile numpy)")
        if not self._token():
            problems.append(
                "Hugging Face token missing: ai4bharat/IndicF5 is gated - accept the licence at "
                "https://huggingface.co/ai4bharat/IndicF5 and set HF_TOKEN"
            )
        ref_audio = (self.settings.indicf5_ref_audio or "").strip()
        if not ref_audio:
            problems.append("no reference clip configured: set INDICF5_REF_AUDIO to a short Tamil WAV and INDICF5_REF_TEXT to its transcript")
        elif not Path(ref_audio).is_file():
            problems.append(f"INDICF5_REF_AUDIO not found: {ref_audio}")
        if not (self.settings.indicf5_ref_text or "").strip():
            problems.append("INDICF5_REF_TEXT (transcript of the reference clip) is empty")
        if problems:
            return False, "; ".join(problems)
        return True, f"ready (model {self.settings.indicf5_model_id})"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from transformers import AutoModel  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on optional install
            raise TTSBackendError(f"transformers is not installed: {exc}") from exc
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        token = self._token()
        if token:
            kwargs["token"] = token
        try:  # pragma: no cover - heavy optional model load
            self._model = AutoModel.from_pretrained(self.settings.indicf5_model_id, **kwargs)
        except Exception as exc:  # pragma: no cover
            raise TTSBackendError(f"could not load {self.settings.indicf5_model_id}: {exc}") from exc
        return self._model

    def synthesize(self, text: str, out_path: Path, voice: str | None = None) -> tuple[int, float]:
        with self._lock:
            model = self._ensure_model()
            try:  # pragma: no cover - requires the optional IndicF5 stack
                import numpy as np  # type: ignore
                import soundfile as sf  # type: ignore

                audio = model(
                    text,
                    ref_audio_path=self.settings.indicf5_ref_audio,
                    ref_text=self.settings.indicf5_ref_text,
                )
                wav = np.asarray(audio, dtype="float32").squeeze()
                if wav.size == 0:
                    raise TTSBackendError("IndicF5 returned empty audio")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out_path), wav, self.SAMPLE_RATE, subtype="PCM_16", format="WAV")
                return self.SAMPLE_RATE, float(wav.size) / float(self.SAMPLE_RATE)
            except TTSBackendError:
                raise
            except Exception as exc:  # pragma: no cover
                raise TTSBackendError(f"IndicF5 synthesis failed: {exc}") from exc


# ---------------------------------------------------------------------------
# 2) Edge TTS (neural Tamil voices, needs internet)
# ---------------------------------------------------------------------------

class EdgeTTSBackend(TTSBackend):
    name = "edge-tts"

    def __init__(self, settings: TTSSettings) -> None:
        self.settings = settings

    def availability(self) -> tuple[bool, str]:
        try:
            import edge_tts  # type: ignore  # noqa: F401
        except Exception as exc:
            return False, f"edge-tts is not installed ({exc})"
        return True, "online neural voices (ta-IN-PallaviNeural female / ta-IN-ValluvarNeural male)"

    def synthesize(self, text: str, out_path: Path, voice: str | None = None) -> tuple[int, float]:
        try:
            import edge_tts  # type: ignore
            import soundfile as sf  # type: ignore
        except Exception as exc:
            raise TTSBackendError(f"edge-tts / soundfile not importable: {exc}") from exc
        voice = voice or self.settings.edge_voice
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mp3_path = out_path.with_suffix(".mp3")
        rate = self.settings.edge_rate
        pitch = self.settings.edge_pitch
        volume = self.settings.edge_volume

        async def _download() -> None:
            communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
            await communicate.save(str(mp3_path))

        try:
            _run_coroutine(_download())
            if not mp3_path.is_file() or mp3_path.stat().st_size == 0:
                raise TTSBackendError("edge-tts returned no audio (network blocked or voice unavailable)")
            data, sr = sf.read(str(mp3_path), dtype="float32", always_2d=False)
            if data.size == 0:
                raise TTSBackendError("edge-tts returned empty audio")
            sf.write(str(out_path), data, int(sr), subtype="PCM_16", format="WAV")
            return int(sr), float(len(data)) / float(sr)
        except TTSBackendError:
            raise
        except Exception as exc:
            raise TTSBackendError(f"edge-tts failed: {type(exc).__name__}: {exc}") from exc
        finally:
            _safe_unlink(mp3_path)


# ---------------------------------------------------------------------------
# 3) Windows SAPI (offline, English voices only)
# ---------------------------------------------------------------------------

_SAPI_SCRIPT = r"""
param([string]$TextFile, [string]$OutFile, [string]$VoiceName)
Add-Type -AssemblyName System.Speech
$text = [System.IO.File]::ReadAllText($TextFile, [System.Text.Encoding]::UTF8)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($VoiceName -ne '') { try { $synth.SelectVoice($VoiceName) } catch {} }
$synth.SetOutputToWaveFile($OutFile)
$synth.Speak($text)
$synth.Dispose()
"""


class SapiBackend(TTSBackend):
    name = "sapi"

    def __init__(self, settings: TTSSettings) -> None:
        self.settings = settings

    def _powershell(self) -> str | None:
        return shutil.which("powershell") or shutil.which("pwsh")

    def availability(self) -> tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Windows SAPI is only available on Windows"
        if not self._powershell():
            return False, "PowerShell not found"
        return True, "offline; installed voices are usually English only (Tanglish is not transliterated)"

    def synthesize(self, text: str, out_path: Path, voice: str | None = None) -> tuple[int, float]:
        exe = self._powershell()
        if not exe:
            raise TTSBackendError("PowerShell not found")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        voice_name = voice if voice is not None else (self.settings.sapi_voice or "")
        with tempfile.TemporaryDirectory(prefix="llm_tts_sapi_") as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "speak.ps1"
            text_file = tmp_dir / "text.txt"
            script.write_text(_SAPI_SCRIPT, encoding="utf-8")
            text_file.write_text(text, encoding="utf-8")
            cmd = [
                exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(script), "-TextFile", str(text_file), "-OutFile", str(out_path),
            ]
            if voice_name:
                cmd += ["-VoiceName", voice_name]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=90, creationflags=creationflags)
            except Exception as exc:
                raise TTSBackendError(f"PowerShell SAPI failed: {exc}") from exc
            if proc.returncode != 0 or not out_path.is_file():
                detail = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace")[:300]
                raise TTSBackendError(f"SAPI synthesis failed (exit {proc.returncode}): {detail}")
        return _wav_info(out_path)


# ---------------------------------------------------------------------------
# TTS service (fallback chain + cache)
# ---------------------------------------------------------------------------

_AUTO_CHAIN = ("indicf5", "edge-tts", "sapi")


def _chain_for(choice: str) -> list[str]:
    choice = (choice or "auto").strip().lower()
    if choice == "sapi-only":
        return ["sapi"]
    if choice in {"none", "text", "off", "disabled"}:
        return []
    aliases = {
        "indicf5": "indicf5", "indic-f5": "indicf5", "f5": "indicf5",
        "edge": "edge-tts", "edge-tts": "edge-tts", "edgetts": "edge-tts", "azure": "edge-tts",
        "sapi": "sapi", "windows": "sapi", "system": "sapi",
    }
    first = aliases.get(choice)
    if first is None:  # auto / unknown -> full auto chain
        return list(_AUTO_CHAIN)
    return [first] + [name for name in _AUTO_CHAIN if name != first]


class TTSService:
    """Text -> WAV with automatic backend fallback and caching."""

    def __init__(self, settings: TTSSettings | None = None, backends: list[TTSBackend] | None = None) -> None:
        self.settings = settings or TTSSettings.from_env()
        self._custom_backends = backends is not None
        self._backends: list[TTSBackend] = list(backends) if backends is not None else self._build_backends(self.settings.backend)
        self.output_dir = Path(self.settings.resolved_output_dir())
        self.cache_dir = self.output_dir / "tts_cache"
        self._lock = threading.Lock()

    # -- construction ----------------------------------------------------------
    def _build_backends(self, choice: str) -> list[TTSBackend]:
        registry: dict[str, TTSBackend] = {
            "indicf5": IndicF5Backend(self.settings),
            "edge-tts": EdgeTTSBackend(self.settings),
            "sapi": SapiBackend(self.settings),
        }
        return [registry[name] for name in _chain_for(choice)]

    def _ordered_backends(self, force_backend: str | None) -> list[TTSBackend]:
        if not force_backend:
            return list(self._backends)
        wanted = force_backend.strip().lower()
        if self._custom_backends:
            chosen = [b for b in self._backends if b.name == wanted]
            return chosen or self._backends
        fresh = self._build_backends(wanted)
        # keep existing backend instances (e.g. an already loaded IndicF5 model)
        by_name = {b.name: b for b in self._backends}
        return [by_name.get(b.name, b) for b in fresh]

    # -- introspection -----------------------------------------------------------
    def status(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for backend in self._backends:
            try:
                ok, reason = backend.availability()
            except Exception as exc:  # pragma: no cover - defensive
                ok, reason = False, f"probe failed: {exc}"
            rows.append({"name": backend.name, "available": ok, "reason": reason, "voice": self.voice_for(backend)})
        return rows

    def voice_for(self, backend: TTSBackend) -> str:
        if backend.name == "edge-tts":
            return self.settings.edge_voice
        if backend.name == "sapi":
            return self.settings.sapi_voice or ""
        if backend.name == "indicf5":
            return "indicf5"
        return ""

    def is_available(self) -> bool:
        return any(row["available"] for row in self.status())

    # -- synthesis ---------------------------------------------------------------
    def _cache_key(self, text: str, voice: str | None, backends: list[TTSBackend]) -> str:
        s = self.settings
        payload = {
            "v": _TTS_CACHE_VERSION,
            "text": text,
            "backends": [b.name for b in backends],
            "voice": voice or "",
            "edge_voice": s.edge_voice, "edge_rate": s.edge_rate, "edge_pitch": s.edge_pitch,
            "edge_volume": s.edge_volume, "sapi_voice": s.sapi_voice,
            "transliterate": s.transliterate, "number_words": s.number_words,
            "indicf5_model": s.indicf5_model_id, "indicf5_ref_audio": s.indicf5_ref_audio,
            "indicf5_ref_text": s.indicf5_ref_text,
        }
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha1(blob).hexdigest()[:20]

    def _deliver(self, result: TTSResult, output_path: str | os.PathLike[str] | None) -> TTSResult:
        if output_path and result.audio_path:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = Path(result.audio_path)
            if src.resolve() != dest.resolve():
                shutil.copyfile(src, dest)
            result.audio_path = str(dest)
        return result

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        output_path: str | os.PathLike[str] | None = None,
        force_backend: str | None = None,
        use_cache: bool | None = None,
    ) -> TTSResult:
        """Convert ``text`` into a WAV file, trying backends in fallback order.

        Never raises for TTS failures: on total failure it returns a
        :class:`TTSResult` with ``audio_path == ""`` and ``error`` set, so the
        caller can keep the text reply.
        """
        t0 = time.perf_counter()
        raw_text = " ".join((text or "").split())
        if not raw_text:
            return TTSResult(text="", backend="none", error="empty text: nothing to speak")
        backends = self._ordered_backends(force_backend)
        if not backends:
            return TTSResult(text=raw_text, backend="none", error="TTS disabled (TTS_BACKEND=none); use the text reply")

        cache_enabled = self.settings.cache if use_cache is None else bool(use_cache)
        key = self._cache_key(raw_text, voice, backends)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cache_wav = self.cache_dir / f"{key}.wav"
        cache_meta = self.cache_dir / f"{key}.json"

        # 1) cache hit
        if cache_enabled and cache_wav.is_file():
            try:
                sr, dur = _wav_info(cache_wav)
                meta: dict[str, Any] = {}
                try:
                    meta = json.loads(cache_meta.read_text(encoding="utf-8"))
                except Exception:
                    pass
                cached = TTSResult(
                    text=raw_text, spoken_text=meta.get("spoken_text", raw_text),
                    audio_path=str(cache_wav), backend=meta.get("backend", "cache"),
                    voice=meta.get("voice", voice or ""), sample_rate=sr, duration_s=dur,
                    latency_s=time.perf_counter() - t0, cached=True,
                    transliterated=bool(meta.get("transliterated", False)),
                )
                return self._deliver(cached, output_path)
            except Exception:
                _safe_unlink(cache_wav)  # corrupt cache entry -> regenerate

        # 2) try backends in order
        errors: list[str] = []
        for backend in backends:
            try:
                ok, reason = backend.availability()
            except Exception as exc:  # pragma: no cover
                ok, reason = False, f"probe failed: {exc}"
            if not ok:
                errors.append(f"{backend.name}: unavailable ({reason})")
                continue

            chosen_voice = voice
            if chosen_voice is None:
                chosen_voice = self.voice_for(backend)
            if backend.name == "sapi" and not chosen_voice:
                chosen_voice = self.settings.sapi_voice or None
            spoken_text, transliterated = prepare_text_for_tts(
                raw_text, mode=self.settings.transliterate, backend=backend.name,
                voice=chosen_voice, number_words=self.settings.number_words,
            )
            tmp_path = self.cache_dir / f"{key}.{backend.name}.{uuid.uuid4().hex[:8]}.part.wav"
            try:
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                self._call_backend(backend, spoken_text, tmp_path, chosen_voice)
                sr, dur = _wav_info(tmp_path)
            except Exception as exc:
                errors.append(f"{backend.name}: {type(exc).__name__}: {exc}")
                _safe_unlink(tmp_path)
                continue

            result = TTSResult(
                text=raw_text, spoken_text=spoken_text, audio_path=str(tmp_path),
                backend=backend.name, voice=chosen_voice or "", sample_rate=sr, duration_s=dur,
                latency_s=time.perf_counter() - t0, cached=False, transliterated=transliterated,
            )
            final_path = cache_wav if cache_enabled else self.output_dir / f"tts_{key}.wav"
            try:
                final_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_path, final_path)
                result.audio_path = str(final_path)
                if cache_enabled:
                    sidecar = {
                        "spoken_text": spoken_text, "backend": backend.name, "voice": chosen_voice or "",
                        "transliterated": transliterated, "sample_rate": sr, "duration_s": dur,
                        "text": raw_text,
                    }
                    try:
                        cache_meta.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
                    except OSError:
                        pass
            except OSError:
                pass  # keep the temp file as the result path
            return self._deliver(result, output_path)

        # 3) everything failed -> text fallback
        return TTSResult(
            text=raw_text, backend="none", latency_s=time.perf_counter() - t0,
            error="all TTS backends failed: " + " | ".join(errors),
        )

    def _call_backend(self, backend: TTSBackend, text: str, out_path: Path, voice: str | None) -> None:
        """Call ``backend.synthesize`` (kept as a seam for tests/subclasses)."""
        backend.synthesize(text, out_path, voice=voice)

    def generate_speech(
        self,
        text: str,
        voice: str | None = None,
        output_path: str | os.PathLike[str] | None = None,
    ) -> str:
        """Contract function: returns a playable WAV path, or "" when TTS failed."""
        result = self.synthesize(text, voice=voice, output_path=output_path)
        return result.audio_path if result.ok else ""

    def stream_speech(self, text: str, voice: str | None = None) -> Iterator[tuple[str, TTSResult]]:
        """Simple sentence-by-sentence synthesis (for callers that want early audio)."""
        for sentence in split_sentences(text):
            yield sentence, self.synthesize(sentence, voice=voice)


# ---------------------------------------------------------------------------
# Simple sentence splitter (used by stream_speech and the voice pipeline)
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """Split a reply into speakable sentences.

    Uses the same abbreviation/decimal-aware rules as the streaming pipeline
    (so "Rs. 18,999" or "18.5 percent" never split mid-sentence).
    """
    clean = " ".join((text or "").split())
    if not clean:
        return []
    from .streaming import SentenceSplitter

    splitter = SentenceSplitter()
    return [s for s in splitter.feed(clean) + splitter.flush() if s]


# ---------------------------------------------------------------------------
# Module-level default service + contract function
# ---------------------------------------------------------------------------

_default_tts: TTSService | None = None
_default_lock = threading.Lock()


def get_default_tts() -> TTSService:
    global _default_tts
    with _default_lock:
        if _default_tts is None:
            _default_tts = TTSService()
        return _default_tts


def set_default_tts(service: TTSService | None) -> None:
    global _default_tts
    with _default_lock:
        _default_tts = service


def generate_speech(
    text: str,
    voice: str | None = None,
    output_path: str | os.PathLike[str] | None = None,
) -> str:
    """Frozen contract: Tanglish reply text -> path of a playable WAV ("" if TTS failed)."""
    return get_default_tts().generate_speech(text, voice=voice, output_path=output_path)


__all__ = [
    "DEFAULT_AUDIO_NAME",
    "EdgeTTSBackend",
    "IndicF5Backend",
    "SapiBackend",
    "TTSBackend",
    "TTSBackendError",
    "TTSResult",
    "TTSService",
    "generate_speech",
    "get_default_tts",
    "set_default_tts",
    "split_sentences",
]

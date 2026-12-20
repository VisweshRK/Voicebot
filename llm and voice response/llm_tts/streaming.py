"""Token streaming + sentence-level voice output (Person 2).

:class:`StreamingVoicePipeline` coordinates :class:`llm_tts.llm.SalesLLM`
streaming events with :class:`llm_tts.tts.TTSService` synthesis:

* LLM tokens are passed through immediately as ``token`` events.
* Completed sentences are sent to a single background TTS worker *while* the
  LLM is still generating the rest of the reply (voice latency overlaps text
  generation).
* If the LLM stream has to be replaced (the grounding guard rejected the
  streamed reply, so it was repaired or replaced by the deterministic
  fallback), a ``reset`` event is emitted.  Audio produced from the discarded
  text is dropped and the corrected text is synthesized instead.
* The stream always ends with ``final``: the authoritative reply text plus the
  path of one merged WAV for the whole reply.  ``audio_path`` is ``""`` when
  TTS is disabled or failed - the text reply is still valid (text fallback).

Event shapes::

    {"type": "token", "text": "..."}                          incremental text
    {"type": "reset", "text": "..."}                          replace all text/audio so far
    {"type": "sentence", "index": 0, "text": "...", "audio_path": "...wav",
     "backend": "edge-tts", "duration_s": 2.9, "latency_s": 1.4,
     "cached": false, "error": null, "epoch": 1}
    {"type": "final", "assistant_text": "...", "needs_clarification": false,
     "backend": "llama-server", "audio_path": "...wav", "audio_backend": "edge-tts",
     "audio_duration_s": 6.1, "audio_error": null, "sentences": [...], ...}

Usage::

    from llm_tts import StreamingVoicePipeline

    pipeline = StreamingVoicePipeline()               # default LLM + default TTS
    for event in pipeline.run(user_text, context, products):
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "reset":
            print("\n[corrected reply]")
        elif event["type"] == "final":
            audio = event["audio_path"]               # play this WAV
"""
from __future__ import annotations

import os
import queue
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

from .config import PROJECT_ROOT
from .llm import clean_assistant_text

__all__ = [
    "SentenceSplitter",
    "StreamingVoicePipeline",
    "merge_wavs",
]

# ---------------------------------------------------------------------------
# Incremental sentence splitting
# ---------------------------------------------------------------------------

# Words after which a full stop does NOT end a sentence.
_ABBREVIATIONS = frozenset({
    "rs", "mr", "mrs", "ms", "dr", "no", "nos", "approx", "vs", "etc", "sr", "jr", "st",
    "e.g", "i.e", "eg", "ie",
})
_STRONG_ENDERS = "!?।"          # always end a sentence (emitted immediately)
_CLOSERS = "\"'”’)]}"           # kept with the sentence they close


def _meaningful(segment: str) -> bool:
    """True when the segment has at least one letter or digit (not just '...')."""
    return any(ch.isalnum() for ch in segment)


class SentenceSplitter:
    """Incremental sentence splitter for streamed LLM tokens.

    Feed tokens with :meth:`feed`; it returns the sentences that are complete
    so far.  Call :meth:`flush` at the end of the stream to get the remainder.

    Rules
    -----
    * ``! ? ।`` end a sentence immediately (even without a following space),
      which keeps voice latency low because most sales replies are questions.
    * ``.`` ends a sentence only when it is followed by whitespace or the end
      of the text, and it is not a decimal point (``18.5``), part of a number
      group, or a common abbreviation (``Rs.``, ``Mr.``, ``approx.``).
    * A trailing ``.`` is held back until the next token (or :meth:`flush`)
      because it could still turn into ``.5`` or ``.`` of an abbreviation.
    """

    def __init__(self) -> None:
        self._buf = ""

    @property
    def pending(self) -> str:
        """Text buffered so far that is not yet a complete sentence."""
        return self._buf.strip()

    def feed(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self._buf += chunk
        return self._extract(final=False)

    def flush(self) -> list[str]:
        return self._extract(final=True)

    def _extract(self, final: bool) -> list[str]:
        buf = self._buf
        n = len(buf)
        out: list[str] = []
        start = 0
        i = 0
        while i < n:
            ch = buf[i]
            if ch in _STRONG_ENDERS:
                end = i + 1
                while end < n and buf[end] in _CLOSERS:
                    end += 1
                seg = buf[start:end].strip()
                if _meaningful(seg):
                    out.append(seg)
                start = end
                i = end
                continue
            if ch == ".":
                prev = buf[i - 1] if i > 0 else ""
                nxt = buf[i + 1] if i + 1 < n else ""
                # decimal number like 18.5 or 1.5k / 2.5%
                if nxt.isdigit():
                    i += 1
                    continue
                if prev.isdigit() and nxt and not nxt.isspace() and nxt not in _CLOSERS:
                    i += 1
                    continue
                # abbreviation like "Rs." / "Mr." / "e.g."
                j = i - 1
                while j >= start and (buf[j].isalpha() or buf[j] == "."):
                    j -= 1
                word = buf[j + 1:i].strip(".").lower()
                if word in _ABBREVIATIONS:
                    i += 1
                    continue
                if nxt and not nxt.isspace() and nxt not in _CLOSERS:
                    i += 1
                    continue
                if i + 1 == n and not final:
                    break  # wait for the next token: might become a decimal or abbreviation
                end = i + 1
                while end < n and buf[end] in _CLOSERS:
                    end += 1
                seg = buf[start:end].strip()
                if _meaningful(seg):
                    out.append(seg)
                start = end
                i = end
                continue
            i += 1

        if final:
            tail = buf[start:].strip()
            if _meaningful(tail):
                out.append(tail)
            self._buf = ""
        else:
            self._buf = buf[start:].lstrip()
        return out


# ---------------------------------------------------------------------------
# WAV helpers
# ---------------------------------------------------------------------------

def _audio_info(path: str | os.PathLike[str]) -> tuple[int, float]:
    """Return ``(sample_rate, duration_s)`` of an audio file."""
    p = Path(path)
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(p))
        if info.frames <= 0 or info.samplerate <= 0:
            return int(info.samplerate or 0), 0.0
        return int(info.samplerate), float(info.frames) / float(info.samplerate)
    except ImportError:  # pragma: no cover - soundfile is a declared dependency
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            return int(sr), float(wf.getnframes()) / float(sr)
    except Exception:
        return 0, 0.0


def merge_wavs(
    wav_paths: list[str | os.PathLike[str]],
    output_path: str | os.PathLike[str],
    gap_s: float = 0.12,
) -> dict[str, Any]:
    """Concatenate WAV files into one mono 16-bit PCM WAV file.

    Segments with different sample rates are linearly resampled to the highest
    rate present (the TTS fallback chain can switch backends mid-reply); stereo
    is mixed down to mono; a short silence (``gap_s``) separates segments.
    """
    if not wav_paths:
        raise ValueError("merge_wavs needs at least one WAV path")
    try:
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore
    except Exception as exc:  # pragma: no cover - declared dependencies
        raise RuntimeError(f"numpy and soundfile are required to merge audio: {exc}") from exc

    parts: list[Any] = []
    rates: list[int] = []
    for raw in wav_paths:
        data, sr = sf.read(str(raw), dtype="float32", always_2d=False)
        data = np.asarray(data, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.size == 0 or int(sr) <= 0:
            continue
        parts.append(data)
        rates.append(int(sr))
    if not parts:
        raise ValueError("all WAV files are empty")

    target_sr = max(rates)
    resampled: list[Any] = []
    for data, sr in zip(parts, rates):
        if sr != target_sr:
            new_len = max(1, int(round(len(data) * target_sr / float(sr))))
            x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            data = np.interp(x_new, x_old, data).astype("float32")
        resampled.append(data)

    gap = np.zeros(int(round(target_sr * max(0.0, float(gap_s)))), dtype="float32")
    chunks: list[Any] = []
    for idx, data in enumerate(resampled):
        if idx > 0 and gap.size:
            chunks.append(gap)
        chunks.append(data)
    merged = np.concatenate(chunks)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{uuid.uuid4().hex[:8]}.tmp.wav")
    try:
        sf.write(str(tmp), merged, target_sr, subtype="PCM_16", format="WAV")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return {
        "path": str(out),
        "sample_rate": int(target_sr),
        "duration_s": float(len(merged)) / float(target_sr),
        "parts": len(resampled),
    }


# ---------------------------------------------------------------------------
# Streaming voice pipeline
# ---------------------------------------------------------------------------

_DEFAULT_TTS = object()  # sentinel: "use the module's default TTS service"


class StreamingVoicePipeline:
    """LLM token stream -> ordered events -> per-sentence TTS -> merged WAV.

    Parameters
    ----------
    llm:
        Object with ``stream_reply(user_text, conversation_context,
        retrieved_products)`` (normally :class:`llm_tts.llm.SalesLLM`).  ``None``
        uses the module's default ``SalesLLM``.
    tts:
        Object with ``synthesize(text, voice=..., use_cache=...)`` returning a
        ``TTSResult``.  Omit it to use the default ``TTSService``; pass ``None``
        or ``False`` to disable audio (text-only streaming events).
    voice:
        Optional voice override forwarded to the TTS service.
    output_path:
        Where the merged reply WAV is written.  Defaults to
        ``outputs/audio/output_audio.wav``.
    on_event:
        Optional callback invoked for every event (before it is yielded).
    use_cache:
        Forwarded to ``TTSService.synthesize`` (sentence cache).
    tts_timeout:
        Maximum seconds to wait for all sentence syntheses of one turn.
    gap_s:
        Silence inserted between sentences in the merged WAV.
    """

    def __init__(
        self,
        llm: Any = None,
        tts: Any = _DEFAULT_TTS,
        voice: str | None = None,
        *,
        output_path: str | os.PathLike[str] | None = None,
        on_event: Any = None,
        use_cache: bool = True,
        tts_timeout: float = 180.0,
        gap_s: float = 0.12,
    ) -> None:
        self._llm = llm
        self._tts = tts
        self.voice = voice
        self.output_path = Path(output_path) if output_path else None
        self.on_event = on_event
        self.use_cache = use_cache
        self.tts_timeout = float(tts_timeout)
        self.gap_s = float(gap_s)
        self.last_result: dict[str, Any] | None = None

    # -- lazy defaults ---------------------------------------------------------
    @property
    def llm(self) -> Any:
        if self._llm is None:
            from .llm import get_default_llm

            self._llm = get_default_llm()
        return self._llm

    def _resolve_tts(self) -> Any:
        if self._tts is _DEFAULT_TTS:
            from .tts import get_default_tts

            self._tts = get_default_tts()
        return self._tts or None

    def _default_output_path(self) -> Path:
        return PROJECT_ROOT / "outputs" / "audio" / "output_audio.wav"

    # -- public API --------------------------------------------------------------
    def run(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None = None,
        retrieved_products: list[Any] | None = None,
        output_path: str | os.PathLike[str] | None = None,
        voice: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream events for one customer turn (blocking generator)."""
        for event in self._run_impl(user_text, conversation_context, retrieved_products, output_path, voice):
            if self.on_event is not None:
                try:
                    self.on_event(event)
                except Exception:  # a broken UI callback must not break the reply
                    pass
            yield event

    def reply_with_voice(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None = None,
        retrieved_products: list[Any] | None = None,
        output_path: str | os.PathLike[str] | None = None,
        voice: str | None = None,
    ) -> dict[str, Any]:
        """Consume the whole stream and return only the ``final`` event."""
        final: dict[str, Any] | None = None
        for event in self.run(user_text, conversation_context, retrieved_products, output_path, voice):
            if event.get("type") == "final":
                final = event
        return final or {}

    # -- implementation ------------------------------------------------------------
    def _run_impl(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None,
        retrieved_products: list[Any] | None,
        output_path: str | os.PathLike[str] | None,
        voice: str | None,
    ) -> Iterator[dict[str, Any]]:
        """Drive :meth:`_run_events` and always release the TTS worker on close."""
        resources: dict[str, Any] = {}
        try:
            yield from self._run_events(
                user_text, conversation_context, retrieved_products, output_path, voice, resources,
            )
        finally:
            executor = resources.get("executor")
            if executor is not None and not resources.get("shutdown"):
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except TypeError:  # pragma: no cover - very old Python
                    executor.shutdown(wait=False)

    def _run_events(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None,
        retrieved_products: list[Any] | None,
        output_path: str | os.PathLike[str] | None,
        voice: str | None,
        resources: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        llm = self.llm
        tts = self._resolve_tts()
        speak = tts is not None
        out_path = Path(output_path) if output_path else (self.output_path or self._default_output_path())
        chosen_voice = self.voice if voice is None else voice

        q: "queue.Queue[tuple[Any, ...]]" = queue.Queue()
        # All mutable per-run state lives in one dict; the TTS worker only reads
        # state["epoch"] (a plain int) to skip jobs that became stale.
        state: dict[str, Any] = {
            "epoch": 1,            # first attempt; every reset/mismatch starts the next epoch
            "pending": set(),      # (epoch, index) jobs submitted but not finished
            "results": {},         # (epoch, index) -> (TTSResult | None, error | None)
            "sentences": {},       # (epoch, index) -> sentence text
            "epoch_text": "",      # all text of the current epoch
            "next_index": 0,
        }
        executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-stream") if speak else None
        )
        resources["executor"] = executor

        # -- TTS worker ------------------------------------------------------------
        def _job(epoch: int, index: int, sentence: str) -> None:
            if epoch != state["epoch"]:
                q.put((epoch, index, None, "stale epoch (skipped)", sentence))
                return
            res = None
            err: str | None = None
            try:
                res = tts.synthesize(sentence, voice=chosen_voice, use_cache=self.use_cache)
                if not getattr(res, "ok", False):
                    err = getattr(res, "error", None) or "speech synthesis failed"
            except Exception as exc:  # TTS must never break the text stream
                err = f"{type(exc).__name__}: {exc}"
            q.put((epoch, index, res, err, sentence))

        def _drain(block: bool = False, timeout: float | None = None) -> list[dict[str, Any]]:
            """Collect finished TTS jobs of the current epoch as sentence events."""
            events: list[dict[str, Any]] = []
            while True:
                try:
                    if block:
                        item = q.get(timeout=timeout)
                    else:
                        item = q.get_nowait()
                except queue.Empty:
                    break
                epoch, index, res, err, sentence = item
                if epoch != state["epoch"]:
                    continue  # audio from a discarded (reset) attempt
                state["pending"].discard((epoch, index))
                ok = res is not None and bool(getattr(res, "ok", False)) and bool(getattr(res, "audio_path", ""))
                state["results"][(epoch, index)] = (res if ok else None, err)
                events.append({
                    "type": "sentence",
                    "index": index,
                    "epoch": epoch,
                    "text": sentence,
                    "audio_path": str(res.audio_path) if ok else "",
                    "backend": str(res.backend) if ok else "none",
                    "duration_s": round(float(res.duration_s), 3) if ok else 0.0,
                    "latency_s": round(float(res.latency_s), 3) if res is not None else 0.0,
                    "cached": bool(res.cached) if ok else False,
                    "error": None if ok else (err or "speech synthesis failed"),
                })
                if block:
                    break  # return promptly so the caller can yield this sentence
            return events

        def _begin_epoch(text: str) -> int:
            state["epoch"] += 1
            state["pending"] = set()
            state["results"] = {}
            state["sentences"] = {}
            state["next_index"] = 0
            state["epoch_text"] = text
            return state["epoch"]

        def _emit_sentence(epoch: int, sentence: str) -> list[dict[str, Any]]:
            """Register one sentence; queue TTS or emit a silent sentence event."""
            sentence = " ".join((sentence or "").split())
            if not sentence or epoch != state["epoch"]:
                return []
            index = state["next_index"]
            state["next_index"] += 1
            state["sentences"][(epoch, index)] = sentence
            if not speak:
                return [{
                    "type": "sentence",
                    "index": index,
                    "epoch": epoch,
                    "text": sentence,
                    "audio_path": "",
                    "backend": "none",
                    "duration_s": 0.0,
                    "latency_s": 0.0,
                    "cached": False,
                    "error": None,
                }]
            state["pending"].add((epoch, index))
            executor.submit(_job, epoch, index, sentence)  # type: ignore[union-attr]
            return []

        # -- consume the LLM stream --------------------------------------------------
        splitter = SentenceSplitter()
        final_event: dict[str, Any] | None = None
        llm_error: str | None = None
        stream = llm.stream_reply(user_text, conversation_context, retrieved_products)
        while True:
            try:
                ev = next(stream)
            except StopIteration:
                break
            except Exception as exc:  # stream_reply normally falls back itself
                llm_error = f"{type(exc).__name__}: {exc}"
                break
            for se in _drain():
                yield se
            etype = ev.get("type")
            if etype == "token":
                piece = str(ev.get("text") or "")
                if not piece:
                    continue
                yield {"type": "token", "text": piece}
                state["epoch_text"] += piece
                for sentence in splitter.feed(piece):
                    for se in _emit_sentence(state["epoch"], sentence):
                        yield se
            elif etype == "reset":
                text = str(ev.get("text") or "")
                yield {"type": "reset", "text": text}
                epoch = _begin_epoch(text)
                splitter = SentenceSplitter()
                for sentence in splitter.feed(text):
                    for se in _emit_sentence(epoch, sentence):
                        yield se
            elif etype == "final":
                final_event = dict(ev)
                break

        if final_event is None:
            streamed = state["epoch_text"]
            final_event = {
                "type": "final",
                "assistant_text": streamed,
                "needs_clarification": not bool(streamed.strip()),
                "backend": "stream",
                "latency_s": None,
                "first_token_s": None,
                "used_fallback": False,
                "error": llm_error or "stream ended without a final event",
            }

        # -- reconcile streamed text with the authoritative final text ----------------
        final_text = str(final_event.get("assistant_text") or "")
        if clean_assistant_text(final_text) != clean_assistant_text(state["epoch_text"]):
            if state["epoch_text"].strip():
                # Tokens were already shown: tell consumers to discard them + their audio.
                yield {"type": "reset", "text": final_text}
            _begin_epoch(final_text)
            splitter = SentenceSplitter()
            for sentence in splitter.feed(final_text):
                for se in _emit_sentence(state["epoch"], sentence):
                    yield se
        for sentence in splitter.flush():
            for se in _emit_sentence(state["epoch"], sentence):
                yield se

        # -- wait for the sentence syntheses of the final epoch -------------------------
        timed_out = False
        deadline = time.perf_counter() + max(1.0, self.tts_timeout)
        while state["pending"]:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                timed_out = True
                break
            try:
                for se in _drain(block=True, timeout=min(0.25, remaining)):
                    yield se
            except queue.Empty:  # pragma: no cover - defensive
                pass
        for se in _drain():
            yield se
        if executor is not None:
            try:
                executor.shutdown(wait=not timed_out, cancel_futures=timed_out)
            except TypeError:  # pragma: no cover - very old Python
                executor.shutdown(wait=not timed_out)
            resources["shutdown"] = True

        # -- assemble the final event ----------------------------------------------------
        epoch = state["epoch"]
        sentences: list[dict[str, Any]] = []
        good_paths: list[str] = []
        good_backends: list[str] = []
        for (ep, idx), sentence in sorted(state["sentences"].items(), key=lambda kv: kv[0][1]):
            if ep != epoch:
                continue
            res, err = state["results"].get((ep, idx), (None, None))
            ok = bool(res is not None and getattr(res, "ok", False) and res.audio_path and Path(res.audio_path).is_file())
            if ok:
                good_paths.append(str(res.audio_path))
                if res.backend not in good_backends:
                    good_backends.append(str(res.backend))
            sentences.append({
                "index": idx,
                "text": sentence,
                "audio_path": str(res.audio_path) if ok else "",
                "backend": str(res.backend) if ok else "none",
                "duration_s": round(float(res.duration_s), 3) if ok else 0.0,
                "latency_s": round(float(res.latency_s), 3) if res is not None else 0.0,
                "cached": bool(res.cached) if ok else False,
                "error": None if ok else (err or ("speech synthesis failed" if speak else None)),
            })

        audio_path = ""
        audio_error: str | None = None
        audio_duration = 0.0
        audio_sr = 0
        merged = False
        if speak:
            if not sentences:
                audio_error = "no sentences to speak"
            elif not good_paths:
                first_err = next((str(s["error"]) for s in sentences if s.get("error")), "")
                audio_error = "speech synthesis failed for every sentence" + (f": {first_err}" if first_err else "")
            else:
                try:
                    info = merge_wavs(good_paths, out_path, gap_s=self.gap_s if len(good_paths) > 1 else 0.0)
                    audio_path = info["path"]
                    audio_duration = float(info["duration_s"])
                    audio_sr = int(info["sample_rate"])
                    merged = len(good_paths) > 1
                except Exception as exc:  # merging failed: keep text, report why
                    audio_error = f"could not merge sentence audio: {type(exc).__name__}: {exc}"
                if len(good_paths) < len(sentences) and audio_error is None:
                    audio_error = "some sentences failed to synthesize"
            if timed_out:
                audio_error = (
                    f"TTS timed out after {self.tts_timeout:.0f}s"
                    + (f" ({audio_error})" if audio_error else "")
                )

        result = dict(final_event)
        result.update({
            "type": "final",
            "assistant_text": final_text,
            "needs_clarification": bool(final_event.get("needs_clarification", False)),
            "audio_path": audio_path,
            "audio_backend": "+".join(good_backends),
            "audio_duration_s": round(audio_duration, 3),
            "audio_sample_rate": int(audio_sr),
            "audio_error": audio_error,
            "merged": merged,
            "voice": chosen_voice or "",
            "sentences": sentences,
        })
        self.last_result = result
        yield result

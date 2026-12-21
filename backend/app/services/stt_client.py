"""Configurable HTTP client for the external Speech-to-Text (STT) service."""

import logging
from dataclasses import dataclass
from typing import Optional

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class STTResult:
    raw_text: str = ""
    original_raw_text: Optional[str] = None
    normalized_text: Optional[str] = None
    language: Optional[str] = None
    status: str = "error"  # ok | empty | unconfigured | error
    engine: Optional[str] = None
    fallback_used: Optional[bool] = None
    error: Optional[str] = None

    @property
    def conversation_text(self) -> str:
        return self.normalized_text if self.normalized_text is not None else self.raw_text


class STTClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def status(self) -> tuple[bool, str, str]:
        if self._settings.stt_api_url:
            return True, "ok", f"Configured: {self._settings.stt_api_url}"
        return False, "unconfigured", "STT_API_URL not set"

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        session_id: str,
    ) -> STTResult:
        if not self._settings.stt_api_url:
            return STTResult(
                status="unconfigured",
                error="STT service is not configured (set STT_API_URL).",
            )

        if not audio_bytes:
            return STTResult(status="empty", error="Received empty audio file.")

        headers = {}
        if self._settings.stt_api_key:
            headers["Authorization"] = f"Bearer {self._settings.stt_api_key}"

        files = {"audio": (filename or "recording.webm", audio_bytes, content_type or "audio/webm")}
        data = {"session_id": session_id, "use_hints": "true"}

        try:
            async with httpx.AsyncClient(timeout=self._settings.stt_timeout_sec) as client:
                response = await client.post(
                    self._settings.stt_api_url,
                    files=files,
                    data=data,
                    headers=headers,
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException:
            logger.error("STT request timed out after %ss", self._settings.stt_timeout_sec)
            return STTResult(status="error", error="Speech recognition service timed out.")
        except httpx.HTTPError as exc:
            logger.error("STT HTTP error: %s", exc)
            return STTResult(status="error", error=f"Speech recognition service error: {exc}")
        except ValueError:
            logger.error("STT returned invalid JSON response")
            return STTResult(status="error", error="STT service returned an unexpected response format.")

        text_field = self._settings.stt_text_field
        lang_field = self._settings.stt_language_field
        status_field = self._settings.stt_status_field

        orig_raw = payload.get("raw_text")
        norm_text = payload.get("normalized_text")
        engine = payload.get("engine") or None
        raw_fb = payload.get("fallback_used")
        fallback_used = bool(raw_fb) if isinstance(raw_fb, bool) else None

        raw_text = str(
            payload.get(text_field)
            or norm_text
            or orig_raw
            or payload.get("text")
            or ""
        ).strip()
        original_raw_text = str(orig_raw or payload.get("text") or "").strip() or None
        normalized_text = str(norm_text or (raw_text if text_field == "normalized_text" else "")).strip() or None
        language = payload.get(lang_field)
        svc_status = str(payload.get(status_field) or ("ok" if raw_text else "empty")).lower()

        logger.info(
            "STT complete engine=%s fallback_used=%s status=%s language=%s",
            engine or "unknown",
            fallback_used,
            svc_status,
            language or "unknown",
        )

        if not raw_text:
            return STTResult(
                raw_text="",
                original_raw_text=original_raw_text,
                normalized_text=normalized_text,
                language=language,
                status="empty",
                engine=engine,
                fallback_used=fallback_used,
                error="Could not hear any speech clearly.",
            )

        return STTResult(
            raw_text=raw_text,
            original_raw_text=original_raw_text,
            normalized_text=normalized_text,
            language=language,
            status=svc_status,
            engine=engine,
            fallback_used=fallback_used,
        )

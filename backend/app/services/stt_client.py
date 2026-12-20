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
    normalized_text: Optional[str] = None
    language: Optional[str] = None
    status: str = "error"  # ok | empty | unconfigured | error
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

        selected_text = str(payload.get(text_field) or "").strip()
        raw_text = str(payload.get("raw_text") or selected_text).strip()
        language = payload.get(lang_field)
        svc_status = str(payload.get(status_field) or ("ok" if raw_text else "empty")).lower()

        if not selected_text:
            return STTResult(raw_text="", language=language, status="empty", error="Could not hear any speech clearly.")

        return STTResult(raw_text=raw_text, normalized_text=selected_text, language=language, status=svc_status)

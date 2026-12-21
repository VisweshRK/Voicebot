"""Configurable HTTP client for the external Text-to-Speech (TTS) service.

Failures are handled gracefully and never block or discard the text response.
Note: Roman-script Tanglish pronunciation varies widely across TTS engines and
should be manually tested once the team's TTS service URL is available.
"""

import base64
import logging

import httpx

from app.core.config import Settings
from app.models.response_models import AudioInfo

logger = logging.getLogger(__name__)


class TTSClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def status(self) -> tuple[bool, str, str]:
        if self._settings.tts_api_url:
            return True, "ok", f"Configured: {self._settings.tts_api_url}"
        return False, "unconfigured", "TTS_API_URL not set"

    async def synthesize(self, *, text: str, session_id: str, language: str = "ta") -> AudioInfo:
        if not self._settings.tts_api_url:
            return AudioInfo(available=False, error="TTS service is not configured (set TTS_API_URL).")

        if not text.strip():
            return AudioInfo(available=False, error="No text provided for TTS synthesis.")

        headers = {"Content-Type": "application/json"}
        if self._settings.tts_api_key:
            headers["Authorization"] = f"Bearer {self._settings.tts_api_key}"

        payload = {"text": text, "session_id": session_id, "language": language}

        try:
            async with httpx.AsyncClient(timeout=self._settings.tts_timeout_sec) as client:
                response = await client.post(
                    self._settings.tts_api_url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")

                if content_type.startswith("audio/"):
                    b64 = base64.b64encode(response.content).decode("ascii")
                    fmt = content_type.split("/")[-1].split(";")[0]
                    backend_name = response.headers.get("x-tts-backend") or None
                    cached_hdr = response.headers.get("x-tts-cached")
                    cached = cached_hdr.strip().lower() == "true" if cached_hdr is not None else None
                    # Explicit fallback representation: indicf5 is primary; edge-tts/sapi are fallbacks
                    fallback_used = (
                        backend_name.strip().lower() != "indicf5"
                        if backend_name and backend_name.strip().lower() != "unknown"
                        else None
                    )
                    logger.info(
                        "TTS synthesis complete backend=%s cached=%s fallback_used=%s",
                        backend_name or "unknown",
                        cached,
                        fallback_used,
                    )
                    return AudioInfo(
                        available=True,
                        audio_base64=b64,
                        audio_format=fmt,
                        backend=backend_name,
                        cached=cached,
                        fallback_used=fallback_used,
                    )

                data = response.json()
                audio_url = data.get("audio_url") or data.get("url")
                audio_b64 = data.get("audio_base64") or data.get("audio")
                audio_fmt = data.get("audio_format") or data.get("format") or "mp3"
                if audio_url or audio_b64:
                    return AudioInfo(
                        available=True,
                        audio_url=audio_url,
                        audio_base64=audio_b64,
                        audio_format=audio_fmt,
                    )
                return AudioInfo(available=False, error="TTS response did not contain audio data or URL.")
        except httpx.TimeoutException:
            logger.error("TTS request timed out after %ss", self._settings.tts_timeout_sec)
            return AudioInfo(available=False, error="TTS service timed out.")
        except httpx.HTTPError as exc:
            logger.error("TTS HTTP error: %s", exc)
            return AudioInfo(available=False, error=f"TTS service error: {exc}")
        except ValueError:
            logger.error("TTS returned invalid JSON response")
            return AudioInfo(available=False, error="TTS service returned an unexpected format.")

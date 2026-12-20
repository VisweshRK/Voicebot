"""Lightweight HTTP bridge for Anbu (LLM + TTS) — zero extra dependencies.

Exposes the ``llm_tts`` package to Person 3's FastAPI backend over HTTP:

* ``GET  /health``  — status of the LLM and TTS backends
* ``POST /reply``   — accepts ``{user_text, conversation_context, retrieved_products}``
                      and runs the full Anbu pipeline (intent router + sales play +
                      grounding guard + Qwen3-1.7B via llama-server)
* ``POST /tts``     — accepts ``{text, session_id?, language?, voice?}`` and returns
                      ``audio/wav`` bytes (Edge TTS with English number words and
                      no-hyphen normalization)

Run from ``llm and voice response/``::

    python -m llm_tts.service                # http://127.0.0.1:8002
    python -m llm_tts.service --port 8002

Default port ``8002`` avoids colliding with ``backend/`` (``8000``),
``stt/`` (``8001``), and ``llama-server`` (``8081``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .llm import LlamaServerBackend, SalesLLM, get_default_llm, set_default_llm
from .tts import TTSService, get_default_tts, set_default_tts

DEFAULT_HOST = os.environ.get("ANBU_SERVICE_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("ANBU_SERVICE_PORT", "8002"))
API_KEY = os.environ.get("ANBU_SERVICE_API_KEY", "").strip()


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class AnbuRequestHandler(BaseHTTPRequestHandler):
    server_version = "AnbuService/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"[anbu-service] {self.address_string()} - {format % args}\n")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_audio(self, status: int, wav_bytes: bytes, content_type: str = "audio/wav") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(wav_bytes)))
        self.end_headers()
        self.wfile.write(wav_bytes)

    def _authorized(self) -> bool:
        if not API_KEY:
            return True
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {API_KEY}"

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    # -- GET -----------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in {"/", "/health"}:
            llm = get_default_llm()
            tts = get_default_tts()
            self._send_json(200, {
                "status": "ok",
                "service": "anbu-llm-tts",
                "llm_backend": llm.backend_name,
                "tts_backends": tts.status(),
            })
            return
        self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    # -- POST ----------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return

        path = self.path.split("?", 1)[0].rstrip("/")
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return

        if path == "/reply":
            self._handle_reply(body)
            return
        if path == "/tts":
            self._handle_tts(body)
            return
        self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def _handle_reply(self, body: dict[str, Any]) -> None:
        user_text = str(body.get("user_text") or body.get("message") or "").strip()
        if not user_text:
            self._send_json(400, {"error": "user_text is required"})
            return
        ctx = body.get("conversation_context")
        if ctx is not None and not isinstance(ctx, dict):
            self._send_json(400, {"error": "conversation_context must be an object"})
            return
        products = body.get("retrieved_products")
        if products is not None and not isinstance(products, list):
            self._send_json(400, {"error": "retrieved_products must be a list"})
            return

        llm = get_default_llm()
        try:
            detailed = llm.generate_reply_detailed(user_text, ctx or {}, products or [])
        except Exception as exc:
            self._send_json(500, {"error": f"LLM failed: {type(exc).__name__}: {exc}"})
            return

        result: dict[str, Any] = dict(detailed.reply.to_contract())
        result.update({
            "response": detailed.reply.assistant_text,
            "backend": detailed.backend,
            "latency_s": round(detailed.latency_s, 3),
            "used_fallback": detailed.used_fallback,
            "play": detailed.extra.get("play"),
        })
        if detailed.error:
            result["error"] = detailed.error
        self._send_json(200, result)

    def _handle_tts(self, body: dict[str, Any]) -> None:
        text = str(body.get("text") or "").strip()
        if not text:
            self._send_json(400, {"error": "text is required"})
            return
        voice = body.get("voice")
        voice_str = str(voice).strip() if isinstance(voice, str) and voice.strip() else None

        tts = get_default_tts()
        res = tts.synthesize(text, voice=voice_str)
        if not res.ok or not res.audio_path or not Path(res.audio_path).is_file():
            self._send_json(502, {
                "error": res.error or "TTS synthesis failed",
                "backend": res.backend,
            })
            return

        try:
            wav_bytes = Path(res.audio_path).read_bytes()
        except OSError as exc:
            self._send_json(500, {"error": f"Could not read synthesized audio: {exc}"})
            return

        self._send_audio(200, wav_bytes, "audio/wav")


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    llm: SalesLLM | None = None,
    tts: TTSService | None = None,
) -> ThreadingHTTPServer:
    if llm is not None:
        set_default_llm(llm)
    if tts is not None:
        set_default_tts(tts)
    return ThreadingHTTPServer((host, int(port)), AnbuRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HTTP bridge for Anbu (LLM + TTS)")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port)
    print(f"Anbu LLM+TTS service listening on http://{args.host}:{args.port} (GET /health, POST /reply, POST /tts)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Anbu service...")
    finally:
        server.server_close()
        llm = get_default_llm()
        if isinstance(getattr(llm, "backend", None), LlamaServerBackend):
            llm.backend.stop_server()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

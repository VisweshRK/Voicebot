"""Exercise local service contracts. Supply a consented clip with --audio."""

import argparse
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.core.config import get_settings
from app.services.local_catalogue import LocalCatalogue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path)
    args = parser.parse_args()
    cfg = get_settings()
    backend = f"http://127.0.0.1:{cfg.backend_port}"
    frontend = f"http://127.0.0.1:{os.getenv('FRONTEND_PORT', '5173')}"
    results = []

    def check(name, action):
        start = time.perf_counter()
        try:
            action()
            status, detail = "PASS", ""
        except Exception as exc:
            status, detail = "FAIL", type(exc).__name__
        results.append((name, status, (time.perf_counter() - start) * 1000, detail))

    with httpx.Client(timeout=90) as client:
        def get(url):
            client.get(url).raise_for_status()

        def post(url, **kwargs):
            response = client.post(url, **kwargs)
            response.raise_for_status()
            return response

        check("STT health", lambda: get(cfg.stt_api_url.rsplit("/", 1)[0] + "/health"))
        check("LLM generation", lambda: post(cfg.llm_api_url, json={"model": cfg.llm_model,
              "messages": [{"role": "user", "content": "Say hello briefly."}], "max_tokens": 30}))

        def speech():
            audio = post(cfg.tts_api_url, json={"text": "Vanakkam"}).content
            if not audio.startswith(b"RIFF"):
                raise ValueError("Expected WAV")

        check("TTS WAV", speech)
        check("Local retrieval", lambda: assert_catalogue())
        check("Backend health", lambda: get(backend + "/health"))
        check("Frontend", lambda: get(frontend))

        def sales():
            response = post(backend + "/chat", json={"session_id": str(uuid4()),
                            "user_message": "20k kulla 3 seater sofa"}).json()
            if not response.get("products"):
                raise ValueError("No products")

        check("Typed sales", sales)

        def voice():
            if not args.audio or not args.audio.is_file():
                raise FileNotFoundError("Supply --audio")
            with args.audio.open("rb") as clip:
                response = post(backend + "/voice", data={"session_id": str(uuid4())},
                                files={"audio": (args.audio.name, clip, "audio/wav")}).json()
            if response.get("stt_status") != "ok" or not response.get("recognized_text"):
                raise ValueError("No transcription")

        check("Full voice", voice)
    for name, status, ms, detail in results:
        print(f"{status:4}  {name:18} {ms:9.1f} ms  {detail}")
    return int(any(status == "FAIL" for _, status, _, _ in results))


def assert_catalogue():
    hits = LocalCatalogue().search("sofa", {"category": "sofa", "max_price": 20000})
    if not hits or any(p.price is None or p.price > 20000 for p, _ in hits):
        raise ValueError("Unexpected catalogue results")


if __name__ == "__main__":
    raise SystemExit(main())

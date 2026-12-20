"""Command-line interface for the Person 2 module.

Commands::

    python -m llm_tts status                      # configuration + what is available
    python -m llm_tts ask "Three seater venum"    # one turn (add --speak / --stream)
    python -m llm_tts speak "Vanakkam sir!"       # text -> WAV (--out output_audio.wav)
    python -m llm_tts chat                        # interactive demo (--speak for voice)
    python -m llm_tts scenarios                   # roadmap scenarios -> report + WAVs

Environment variables (see ``llm_tts.config``) configure the LLM and TTS
backends, e.g. ``LLM_BACKEND=server|ollama|fallback|auto`` and
``TTS_BACKEND=indicf5|edge-tts|sapi|auto|none``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import LLMSettings, PROJECT_ROOT, TTSSettings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _load_json_arg(raw: str | None, name: str) -> Any:
    if raw is None:
        return None
    text = raw.strip()
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except ValueError as exc:
        raise SystemExit(f"--{name} is not valid JSON: {exc}")


def _new_llm() -> Any:
    from .llm import SalesLLM

    return SalesLLM()


def _shutdown_llm(llm: Any) -> None:
    from .llm import LlamaServerBackend

    backend = getattr(llm, "backend", None)
    if isinstance(backend, LlamaServerBackend):
        try:
            backend.stop_server()
        except Exception:
            pass


def _play(path: str) -> bool:
    """Play a WAV file synchronously. Returns True on success, False otherwise."""
    if not path:
        print("(no audio file to play)")
        return False
    audio_file = Path(path)
    if not audio_file.is_file() or audio_file.stat().st_size <= 44:
        print(f"(audio file missing or empty: {audio_file})")
        return False
    if sys.platform == "win32":
        try:
            import winsound

            flags = winsound.SND_FILENAME | getattr(winsound, "SND_NODEFAULT", 0)
            winsound.PlaySound(str(audio_file), flags)
            return True
        except Exception as exc:
            print(f"(could not play audio: {exc})")
            return False
    print(f"(open {audio_file} in your audio player)")
    return False


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _diagnostics_text(result: dict[str, Any]) -> str:
    bits = [f"backend: {result.get('backend', '-')}"]
    play = result.get("play")
    if play:
        bits.append(f"play: {play}")
    latency = result.get("latency_s")
    if isinstance(latency, (int, float)):
        bits.append(f"{latency:.2f} s")
    if result.get("repaired"):
        bits.append("guard retry used")
    if result.get("guard_fallback") or result.get("used_fallback"):
        bits.append("rule-based fallback")
    if result.get("error"):
        bits.append(f"error: {result['error']}")
    return " | ".join(bits)


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def cmd_status(args: argparse.Namespace) -> int:
    from .llm import LlamaServerBackend, OllamaBackend, create_backend
    from .tts import TTSService

    settings = LLMSettings.from_env()
    tts_settings = TTSSettings.from_env()
    backend = create_backend(settings)

    llm_info: dict[str, Any] = {
        "configured_backend": settings.backend,
        "resolved_backend": backend.name if backend is not None else "fallback",
        "model_path": settings.model_path,
        "model_exists": Path(settings.model_path).is_file(),
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "enable_thinking": settings.enable_thinking,
        "allow_fallback": settings.allow_fallback,
        "prompt_variant": settings.prompt_variant,
        "guard_enabled": settings.guard_enabled,
        "guard_retries": settings.guard_retries,
    }
    if isinstance(backend, LlamaServerBackend):
        llm_info.update({
            "server_url": backend.base_url,
            "server_running": backend.is_running(),
            "server_autostart": backend.can_autostart(),
            "server_exe": settings.server_exe,
            "server_exe_exists": Path(settings.server_exe).is_file(),
            "n_ctx": settings.n_ctx, "threads": settings.threads,
        })
    elif isinstance(backend, OllamaBackend):
        llm_info.update({"ollama_url": backend.base_url, "ollama_model": backend.model, "ollama_running": backend.is_available()})

    tts_service = TTSService(tts_settings)
    tts_rows = tts_service.status()
    tts_info = {
        "configured_backend": tts_settings.backend,
        "transliterate": tts_settings.transliterate,
        "number_words": tts_settings.number_words,
        "edge_voice": tts_settings.edge_voice,
        "output_dir": str(tts_service.output_dir),
        "backends": tts_rows,
    }
    info = {"version": __version__, "llm": llm_info, "tts": tts_info}
    if args.json:
        _print_json(info)
        return 0

    print(f"llm_tts {__version__}")
    print("\nLLM")
    for key in ("configured_backend", "resolved_backend", "model_path", "model_exists", "temperature", "max_tokens",
                "enable_thinking", "allow_fallback", "prompt_variant", "guard_enabled", "guard_retries",
                "server_url", "server_running", "server_autostart", "server_exe", "server_exe_exists", "n_ctx", "threads",
                "ollama_url", "ollama_model", "ollama_running"):
        if key in llm_info:
            print(f"  {key:20s} {llm_info[key]}")
    print("\nTTS")
    for key in ("configured_backend", "transliterate", "number_words", "edge_voice", "output_dir"):
        print(f"  {key:20s} {tts_info[key]}")
    for row in tts_rows:
        flag = "available" if row["available"] else "unavailable"
        print(f"  - {row['name']:9s} {flag:11s} voice={row['voice'] or '-'} :: {row['reason']}")
    return 0


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------

def cmd_ask(args: argparse.Namespace) -> int:
    from .streaming import StreamingVoicePipeline
    from .tts import get_default_tts

    ctx = _load_json_arg(args.context, "context")
    products = _load_json_arg(args.products, "products")
    llm = _new_llm()
    try:
        if args.speak or args.stream:
            tts = get_default_tts() if args.speak else None
            out_path = None
            if args.speak:
                out_path = args.out or str(PROJECT_ROOT / "outputs" / "audio" / "output_audio.wav")
            pipeline = StreamingVoicePipeline(llm=llm, tts=tts, voice=args.voice, output_path=out_path)
            final: dict[str, Any] | None = None
            printed = False
            for ev in pipeline.run(args.text, ctx, products, output_path=out_path, voice=args.voice):
                if ev.get("type") == "final":
                    final = ev
                if args.json:
                    continue
                etype = ev.get("type")
                if etype == "token":
                    print(ev.get("text", ""), end="", flush=True)
                    printed = True
                elif etype == "reset":
                    print("\n[guard corrected the draft]\n" if printed else "", end="", flush=True)
                    print(ev.get("text", ""), end="", flush=True)
                    printed = True
            final = final or {}
            if args.json:
                _print_json(final)
            else:
                if printed:
                    print()
                print(f"needs_clarification: {final.get('needs_clarification')} | {_diagnostics_text(final)}")
                if args.speak:
                    if final.get("audio_path"):
                        print(f"audio: {final['audio_path']} ({final.get('audio_backend')}, {float(final.get('audio_duration_s') or 0):.2f} s)")
                    else:
                        print(f"audio: none ({final.get('audio_error') or 'TTS disabled'})")
            if args.speak and args.play and final.get("audio_path"):
                _play(str(final["audio_path"]))
            return 0

        detailed = llm.generate_reply_detailed(args.text, ctx, products)
        result: dict[str, Any] = dict(detailed.reply.to_contract())
        result.update({
            "backend": detailed.backend,
            "latency_s": round(detailed.latency_s, 3),
            "used_fallback": detailed.used_fallback,
        })
        result.update(detailed.extra)
        if detailed.error:
            result["error"] = detailed.error
        if args.json:
            _print_json(result)
        else:
            print(result["assistant_text"])
            print(f"needs_clarification: {result['needs_clarification']} | {_diagnostics_text(result)}")
        return 0
    finally:
        _shutdown_llm(llm)


# ---------------------------------------------------------------------------
# speak
# ---------------------------------------------------------------------------

def cmd_speak(args: argparse.Namespace) -> int:
    from .tts import TTSService

    service = TTSService()
    out_path = args.out or str(PROJECT_ROOT / "outputs" / "audio" / "output_audio.wav")
    res = service.synthesize(args.text, voice=args.voice, output_path=out_path, force_backend=args.backend)
    if args.json:
        _print_json(res.to_dict())
    elif res.ok:
        print(f"Audio: {res.audio_path}")
        print(f"backend: {res.backend} | voice: {res.voice} | duration: {res.duration_s:.2f}s | latency: {res.latency_s:.2f}s | cached: {res.cached}")
        if res.transliterated:
            print(f"spoken text (Tamil script): {res.spoken_text}")
    else:
        print(f"TTS failed: {res.error}")
        print(f"Text reply (kept as fallback): {res.text}")
    if res.ok and args.play:
        _play(res.audio_path)
    return 0 if res.ok else 1


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

_CHAT_HELP = """Commands:
  /speak on|off   toggle voice output
  /reset          clear the demo conversation memory
  /context        show the conversation context sent to the LLM
  /help           show this help
  /exit, /quit    leave"""


def cmd_chat(args: argparse.Namespace) -> int:
    from .demo_session import ConversationSession
    from .streaming import StreamingVoicePipeline
    from .tts import get_default_tts

    session = ConversationSession()
    llm = _new_llm()
    speak = bool(args.speak)
    pipeline = StreamingVoicePipeline(llm=llm, tts=(get_default_tts() if speak else None), voice=args.voice)
    out_path = str(PROJECT_ROOT / "outputs" / "audio" / "output_audio.wav")
    try:
        print("Anbu (furniture sales assistant) - demo chat. Type /help for commands.")
        while True:
            try:
                text = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            low = text.lower()
            if low in {"/exit", "/quit", "exit", "quit"}:
                break
            if low == "/help":
                print(_CHAT_HELP)
                continue
            if low == "/reset":
                session.reset()
                print("(conversation memory cleared)")
                continue
            if low == "/context":
                _print_json(session.context())
                continue
            if low.startswith("/speak"):
                arg = low.split(maxsplit=1)[1].strip() if " " in low else ""
                if arg in {"on", "off"}:
                    speak = arg == "on"
                    pipeline = StreamingVoicePipeline(llm=llm, tts=(get_default_tts() if speak else None), voice=args.voice)
                print(f"voice output: {'on' if speak else 'off'}")
                continue
            if low.startswith("/"):
                print("Unknown command. Type /help.")
                continue

            ctx, products = session.prepare(text)
            ids = ", ".join(str(p.get("id")) for p in products if p.get("id") is not None) or "none"
            print(f"[intent: {session.conversation_intent} | retrieved: {ids}]")
            final: dict[str, Any] | None = None
            print("Anbu: ", end="", flush=True)
            printed = False
            for ev in pipeline.run(text, ctx, products, output_path=(out_path if speak else None), voice=args.voice):
                etype = ev.get("type")
                if etype == "token":
                    print(ev.get("text", ""), end="", flush=True)
                    printed = True
                elif etype == "reset":
                    print("\n[guard corrected the draft] Anbu: " + ev.get("text", ""), end="", flush=True)
                    printed = True
                elif etype == "final":
                    final = ev
            final = final or {}
            if printed:
                print()
            print(f"[{_diagnostics_text(final)}]")
            if speak:
                if final.get("audio_path"):
                    print(f"[audio: {final['audio_path']} ({final.get('audio_backend')}, {float(final.get('audio_duration_s') or 0):.2f} s)]")
                    if not getattr(args, "no_play", False):
                        _play(str(final["audio_path"]))
                else:
                    print(f"[audio: none ({final.get('audio_error') or 'TTS disabled'})]")
            session.record(text, str(final.get("assistant_text") or ""))
        return 0
    finally:
        _shutdown_llm(llm)


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------

def cmd_scenarios(args: argparse.Namespace) -> int:
    from .scenario_runner import run_scenarios, write_report

    llm = _new_llm()
    try:
        report = run_scenarios(
            llm=llm,
            speak=not args.no_speak,
            scenario_filter=args.only.split(",") if args.only else None,
            audio_dir=args.audio_dir,
            log=print,
        )
        md, js = write_report(report, md_path=args.report, json_path=args.json_report)
    finally:
        _shutdown_llm(llm)
    t = report["totals"]
    print(
        f"\nScenarios {t['scenarios_passed']}/{t['scenarios']} | turns {t['turns_passed']}/{t['turns']} | "
        f"checks {t['checks_passed']}/{t['checks']} | LLM first-pass {t['llm_first_pass']}/{t['llm_turns']} | "
        f"avg LLM {t['avg_llm_latency_s']:.2f}s | avg wall {t['avg_wall_s']:.2f}s | audio files {t['audio_files']}"
    )
    print(f"Report: {md}")
    print(f"JSON:   {js}")
    return 0 if t["scenarios_passed"] == t["scenarios"] else 1


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m llm_tts",
        description="Tanglish furniture sales assistant (Person 2): local Qwen LLM + voice output",
    )
    parser.add_argument("--version", action="version", version=f"llm_tts {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="show resolved configuration and backend availability")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_ask = sub.add_parser("ask", help="answer one customer turn")
    p_ask.add_argument("text", help="what the customer said (Tanglish)")
    p_ask.add_argument("--context", default=None, help="conversation_context as JSON or @file.json")
    p_ask.add_argument("--products", default=None, help="retrieved_products as JSON list or @file.json")
    p_ask.add_argument("--speak", action="store_true", help="also synthesize the reply to a WAV")
    p_ask.add_argument("--stream", action="store_true", help="print tokens as they are generated")
    p_ask.add_argument("--voice", default=None, help="TTS voice override (e.g. ta-IN-ValluvarNeural)")
    p_ask.add_argument("--out", default=None, help="WAV output path when --speak is used")
    p_ask.add_argument("--play", action="store_true", help="play the WAV after synthesis (Windows)")
    p_ask.add_argument("--json", action="store_true", help="print the final result as JSON")
    p_ask.set_defaults(func=cmd_ask)

    p_speak = sub.add_parser("speak", help="synthesize text to a WAV file (contract: generate_speech)")
    p_speak.add_argument("text")
    p_speak.add_argument("--out", default=None, help="output WAV path (default outputs/audio/output_audio.wav)")
    p_speak.add_argument("--voice", default=None, help="voice override")
    p_speak.add_argument("--backend", default=None, help="force first backend: indicf5 | edge-tts | sapi | auto")
    p_speak.add_argument("--play", action="store_true")
    p_speak.add_argument("--json", action="store_true")
    p_speak.set_defaults(func=cmd_speak)

    p_chat = sub.add_parser("chat", help="interactive demo with the sample catalogue")
    p_chat.add_argument("--speak", action="store_true", help="enable voice output (auto-plays each reply)")
    p_chat.add_argument("--voice", default=None)
    p_chat.add_argument("--play", action="store_true", help="play each reply WAV (enabled by default with --speak)")
    p_chat.add_argument("--no-play", action="store_true", help="synthesize WAV with --speak without auto-playing")
    p_chat.set_defaults(func=cmd_chat)

    p_scen = sub.add_parser("scenarios", help="run the roadmap scenarios and write a report")
    p_scen.add_argument("--no-speak", action="store_true", help="skip TTS (faster)")
    p_scen.add_argument("--only", default=None, help="comma-separated scenario ids, e.g. 5,8,10")
    p_scen.add_argument("--report", default=None, help="markdown report path (default outputs/scenario_report.md)")
    p_scen.add_argument("--json-report", default=None, help="JSON report path (default next to the markdown report)")
    p_scen.add_argument("--audio-dir", default=None, help="folder for scenario WAV files")
    p_scen.set_defaults(func=cmd_scenarios)

    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

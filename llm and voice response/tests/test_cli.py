"""End-to-end CLI tests for ``python -m llm_tts``.

Every test runs a real subprocess with the rule-based fallback backend and TTS
disabled, so the suite is offline, deterministic and never spawns llama-server.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRODUCTS = ROOT / "llm_tts" / "sample_data" / "sample_products.json"


class CLI:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.env = os.environ.copy()
        self.env.update({
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "LLM_BACKEND": "fallback",
            "TTS_BACKEND": "none",
            "TTS_OUTPUT_DIR": str(tmp_path / "audio"),
            "TTS_CACHE": "0",
            "TTS_TRANSLITERATE": "never",
            "LLM_PROMPT_VARIANT": "final",
        })
        # Make sure an ambient token/URL can never change behaviour.
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "LLM_SERVER_URL", "OLLAMA_HOST"):
            self.env.pop(key, None)
        self._n = 0

    def run(self, *args: str, stdin: str | None = None, env: dict[str, str] | None = None,
            timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        full_env = dict(self.env)
        if env:
            full_env.update(env)
        return subprocess.run(
            [sys.executable, "-m", "llm_tts", *args],
            cwd=str(ROOT), env=full_env, input=stdin, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )

    def write_json(self, name: str, obj) -> str:
        self._n += 1
        p = self.tmp / f"{self._n}_{name}"
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        return str(p)


@pytest.fixture
def cli(tmp_path):
    return CLI(tmp_path)


def _json_stdout(proc: subprocess.CompletedProcess[str]) -> dict:
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:  # pragma: no cover - helpful failure message
        raise AssertionError(f"stdout is not JSON ({exc}):\n{proc.stdout}\nstderr:\n{proc.stderr}") from exc


# ---------------------------------------------------------------------------
# --version / --help
# ---------------------------------------------------------------------------

def test_version(cli):
    proc = cli.run("--version")
    assert proc.returncode == 0
    assert proc.stdout.strip() == "llm_tts 1.0.0"


def test_help_lists_all_commands(cli):
    proc = cli.run("--help")
    assert proc.returncode == 0
    out = proc.stdout
    assert "status" in out and "ask" in out and "speak" in out and "chat" in out and "scenarios" in out
    assert "Tanglish" in out


def test_missing_command_is_usage_error(cli):
    proc = cli.run()
    assert proc.returncode != 0
    assert "usage:" in proc.stderr.lower()


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def test_status_json_reports_resolved_backends(cli):
    proc = cli.run("status", "--json")
    assert proc.returncode == 0, proc.stderr
    info = _json_stdout(proc)
    assert info["version"] == "1.0.0"
    llm = info["llm"]
    assert llm["configured_backend"] == "fallback"
    assert llm["resolved_backend"] == "fallback"
    assert llm["prompt_variant"] == "final"
    assert llm["guard_enabled"] is True
    assert isinstance(llm["model_path"], str) and llm["model_path"]
    tts = info["tts"]
    assert tts["configured_backend"] == "none"
    assert tts["backends"] == []
    assert tts["transliterate"] == "never"
    assert tts["output_dir"] == str(cli.tmp / "audio")


def test_status_text(cli):
    proc = cli.run("status")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "llm_tts 1.0.0" in out
    assert "LLM" in out and "TTS" in out
    assert "resolved_backend" in out
    assert "fallback" in out
    assert "configured_backend" in out


def test_status_json_with_edge_tts_backend_lists_chain(cli):
    # Only introspection: status() probes availability, it does not synthesize.
    proc = cli.run("status", "--json", env={"TTS_BACKEND": "edge-tts"})
    assert proc.returncode == 0, proc.stderr
    info = _json_stdout(proc)
    names = [row["name"] for row in info["tts"]["backends"]]
    assert names[0] == "edge-tts"
    assert "sapi" in names and "indicf5" in names
    for row in info["tts"]["backends"]:
        assert set(row) == {"name", "available", "reason", "voice"}
        assert isinstance(row["available"], bool)
        assert isinstance(row["reason"], str) and row["reason"]


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------

def test_ask_json_vague_request_asks_clarification(cli):
    proc = cli.run("ask", "Oru sofa venum", "--json")
    assert proc.returncode == 0, proc.stderr
    res = _json_stdout(proc)
    assert set(res) >= {"assistant_text", "needs_clarification", "backend", "play", "latency_s", "used_fallback"}
    assert res["assistant_text"].strip()
    assert "?" in res["assistant_text"]
    assert res["needs_clarification"] is True
    assert res["backend"] == "fallback"
    assert res["play"] == "clarify"
    assert res["used_fallback"] is True
    assert isinstance(res["latency_s"], (int, float))
    assert "error" not in res


def test_ask_text_output(cli):
    proc = cli.run("ask", "Oru sofa venum")
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert "?" in lines[0]
    assert "needs_clarification: True" in lines[1]
    assert "backend: fallback" in lines[1]
    assert "play: clarify" in lines[1]
    assert "rule-based fallback" in lines[1]


def test_ask_with_context_and_products_file(cli):
    products_file = cli.write_json("products.json", [
        {"id": "S3", "name": "Cozy Nest 3-Seater Sofa", "category": "sofa", "price": 15499, "colour": "brown",
         "material": "fabric", "seating_capacity": 3, "availability": "in stock"},
    ])
    proc = cli.run("ask", "20k kulla irukanum", "--context", '{"category": "sofa", "seating_capacity": 3}',
                   "--products", f"@{products_file}", "--json")
    assert proc.returncode == 0, proc.stderr
    res = _json_stdout(proc)
    assert res["needs_clarification"] is False
    assert res["play"] == "recommend"
    assert "Cozy Nest 3-Seater Sofa" in res["assistant_text"]
    assert "15,499" in res["assistant_text"]
    assert "18,999" not in res["assistant_text"]


def test_ask_with_inline_products_and_sample_file(cli):
    proc = cli.run("ask", "Three seater venum", "--context", '{"category": "sofa", "budget": 20000}',
                   "--products", f"@{SAMPLE_PRODUCTS}", "--json")
    assert proc.returncode == 0, proc.stderr
    res = _json_stdout(proc)
    text = res["assistant_text"]
    assert res["needs_clarification"] is False
    assert res["play"] == "recommend"
    # a 3-seater within the 20k budget, never the 2-seater loveseat
    assert any(name in text for name in ("Cozy Nest 3-Seater Sofa", "Metro Modern 3-Seater Sofa", "Ocean Blue 3-Seater Sofa"))
    assert any(price in text for price in ("15,499", "18,999", "19,999"))
    assert "2-Seater" not in text and "2-seater" not in text.lower()
    assert "14,999" not in text and "24,500" not in text and "21,999" not in text

    # inline JSON works the same way as @file
    inline = cli.run("ask", "20k kulla irukanum", "--context", '{"category": "sofa", "seating_capacity": 3}',
                     "--products", '[{"id": "S3", "name": "Cozy Nest 3-Seater Sofa", "category": "sofa", '
                                   '"price": 15499, "seating_capacity": 3}]', "--json")
    assert inline.returncode == 0, inline.stderr
    res2 = _json_stdout(inline)
    assert res2["play"] == "recommend"
    assert res2["needs_clarification"] is False
    assert "Cozy Nest 3-Seater Sofa" in res2["assistant_text"]
    assert "15,499" in res2["assistant_text"]


def test_ask_unclear_speech_repeat_without_llm(cli):
    proc = cli.run("ask", "uhmm ... ka ... th ...", "--json")
    assert proc.returncode == 0, proc.stderr
    res = _json_stdout(proc)
    assert res["backend"] == "guard"
    assert res["attempts"] == 0
    assert res["needs_clarification"] is True
    assert res["play"] == "repeat"
    assert res["assistant_text"].strip()


def test_ask_stream_prints_reply_and_diagnostics(cli):
    proc = cli.run("ask", "Vanakkam", "--stream")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "needs_clarification: True" in out
    assert "backend: fallback" in out
    first_line = out.splitlines()[0].strip()
    assert first_line
    assert any(w in first_line.lower() for w in ("vanakkam", "hello", "welcome", "hi"))


def test_ask_stream_json_emits_only_final_event(cli):
    proc = cli.run("ask", "Oru sofa venum", "--stream", "--json")
    assert proc.returncode == 0, proc.stderr
    ev = _json_stdout(proc)
    assert ev["type"] == "final"
    assert ev["assistant_text"].strip()
    assert ev["needs_clarification"] is True
    assert ev["backend"] == "fallback"
    assert ev["play"] == "clarify"
    assert ev["audio_path"] == ""
    assert ev["audio_error"] is None


def test_ask_speak_with_tts_disabled_still_returns_text(cli):
    out_wav = cli.tmp / "ask.wav"
    proc = cli.run("ask", "Oru sofa venum", "--speak", "--json", "--out", str(out_wav))
    assert proc.returncode == 0, proc.stderr
    ev = _json_stdout(proc)
    assert ev["type"] == "final"
    assert ev["assistant_text"].strip()
    assert ev["needs_clarification"] is True
    assert ev["audio_path"] == ""
    assert ev["audio_error"]
    assert "disabled" in ev["audio_error"].lower()
    assert not out_wav.exists()


def test_ask_speak_text_output_reports_missing_audio(cli):
    out_wav = cli.tmp / "ask_text.wav"
    proc = cli.run("ask", "Oru sofa venum", "--speak", "--out", str(out_wav))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "needs_clarification: True" in out
    assert "audio: none (" in out
    assert not out_wav.exists()


def test_ask_invalid_context_json_exits_nonzero(cli):
    proc = cli.run("ask", "Oru sofa venum", "--context", "{bad", "--json")
    assert proc.returncode != 0
    assert "not valid JSON" in proc.stderr
    assert "--context" in proc.stderr
    assert proc.stdout.strip() == ""


def test_ask_invalid_products_json_exits_nonzero(cli):
    proc = cli.run("ask", "Oru sofa venum", "--products", "[not json", "--json")
    assert proc.returncode != 0
    assert "--products" in proc.stderr
    assert "not valid JSON" in proc.stderr


# ---------------------------------------------------------------------------
# speak
# ---------------------------------------------------------------------------

def test_speak_with_tts_disabled_keeps_text_fallback(cli):
    out_wav = cli.tmp / "spoken.wav"
    proc = cli.run("speak", "Vanakkam sir!", "--out", str(out_wav))
    assert proc.returncode == 1
    assert "TTS failed:" in proc.stdout
    assert "Text reply (kept as fallback): Vanakkam sir!" in proc.stdout
    assert not out_wav.exists()


def test_speak_json_with_tts_disabled(cli):
    out_wav = cli.tmp / "spoken_json.wav"
    proc = cli.run("speak", "Vanakkam sir!", "--out", str(out_wav), "--json")
    assert proc.returncode == 1
    res = _json_stdout(proc)
    assert res["ok"] is False
    assert res["audio_path"] == ""
    assert res["text"] == "Vanakkam sir!"
    assert res["backend"] == "none"
    assert res["error"]
    assert not out_wav.exists()


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

def test_chat_piped_commands(cli):
    script = "\n".join([
        "Oru sofa venum",
        "/context",
        "/reset",
        "/context",
        "/speak off",
        "/help",
        "/unknown",
        "/exit",
    ]) + "\n"
    proc = cli.run("chat", stdin=script)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "Anbu (furniture sales assistant) - demo chat. Type /help for commands." in out
    assert "retrieved: none]" in out
    assert "Anbu: " in out
    assert "[backend: fallback | play: clarify" in out
    assert "rule-based fallback]" in out
    assert '"category": "sofa"' in out          # /context after the first turn
    assert "(conversation memory cleared)" in out
    assert '"category": null' in out            # /context after /reset
    assert out.count('"category": "sofa"') == 1
    assert "voice output: off" in out
    assert "Commands:" in out and "/reset" in out and "/exit" in out
    assert "Unknown command. Type /help." in out


def test_chat_eof_exits_cleanly(cli):
    proc = cli.run("chat", stdin="")
    assert proc.returncode == 0, proc.stderr
    assert "Anbu (furniture sales assistant)" in proc.stdout


def test_chat_multi_turn_remembers_budget(cli):
    script = "Oru sofa venum\n20k kulla irukanum\nEn budget evlo sonnen?\n3 seater venum\n/context\n/quit\n"
    proc = cli.run("chat", stdin=script)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert '"budget": 20000' in out
    assert '"category": "sofa"' in out
    assert '"seating_capacity": 3' in out
    # memory recall answers directly from state
    assert "Neenga 20,000 rupees budget sonneenga sir!" in out
    # after seating capacity is confirmed, recommends a 3-seater sofa within 20k
    assert any(p in out for p in ("15,499", "18,999", "19,999"))


def test_chat_with_speak_and_tts_disabled_reports_no_audio(cli):
    proc = cli.run("chat", "--speak", stdin="Vanakkam\n/exit\n")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "Anbu: " in out
    assert "[audio: none (" in out


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------

def test_scenarios_subset_writes_reports(cli):
    md = cli.tmp / "reports" / "r.md"
    js = cli.tmp / "reports" / "r.json"
    proc = cli.run("scenarios", "--no-speak", "--only", "1,9", "--report", str(md), "--json-report", str(js))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert "Scenarios 2/2 | turns 3/3 |" in out
    assert "LLM first-pass 0/1 |" in out
    assert "audio files 0" in out
    assert f"Report: {md}" in out
    assert f"JSON:   {js}" in out
    assert md.is_file() and js.is_file()

    md_text = md.read_text(encoding="utf-8")
    assert "Scenarios passed: **2/2**" in md_text
    assert "Turns passed: **3/3**" in md_text
    assert "Voice output: disabled (text only)" in md_text
    report = json.loads(js.read_text(encoding="utf-8"))
    assert [s["id"] for s in report["scenarios"]] == ["01", "09"]
    assert report["totals"]["scenarios_passed"] == 2
    assert report["totals"]["turns"] == 3
    assert report["totals"]["llm_turns"] == 1
    assert report["totals"]["audio_files"] == 0
    assert report["backend"] == "fallback"


def test_scenarios_speak_with_tts_disabled_fails_audio_checks(cli):
    md = cli.tmp / "r_speak.md"
    js = cli.tmp / "r_speak.json"
    proc = cli.run("scenarios", "--only", "9", "--report", str(md), "--json-report", str(js),
                   "--audio-dir", str(cli.tmp / "scen_audio"))
    # Text replies are fine, but with TTS disabled the audio_ok check cannot pass.
    assert proc.returncode == 1, proc.stdout + proc.stderr
    report = json.loads(js.read_text(encoding="utf-8"))
    t = report["totals"]
    assert t["scenarios"] == 1 and t["turns"] == 2
    assert t["audio_files"] == 0
    for sc in report["scenarios"]:
        for turn in sc["turns"]:
            assert turn["assistant_text"].strip()
            audio_check = next(c for c in turn["checks"] if c["name"] == "audio_ok")
            assert audio_check["ok"] is False


def test_scenarios_unknown_filter_reports_zero_and_passes(cli):
    md = cli.tmp / "r_empty.md"
    js = cli.tmp / "r_empty.json"
    proc = cli.run("scenarios", "--no-speak", "--only", "99", "--report", str(md), "--json-report", str(js))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Scenarios 0/0 | turns 0/0 |" in proc.stdout
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["scenarios"] == []
    assert report["totals"]["scenarios"] == 0

"""LLM inference for the furniture sales assistant (Person 2).

Runtimes (selected with ``LLM_BACKEND``):

* ``server``  - local ``llama-server`` (llama.cpp, OpenAI-compatible HTTP API).
                If nothing is listening on ``LLM_SERVER_URL`` the module starts
                the bundled ``llama-server.exe`` with the local Qwen GGUF and
                stops it again at exit. This is the default and fastest path.
* ``ollama``  - a running Ollama instance (``/api/chat``), model ``qwen2.5:1.5b``.
* ``fallback``- deterministic rule-based responder (no model needed).
* ``auto``    - server (if bundled binary + model exist) -> Ollama -> fallback.

Public API (frozen contract):
    generate_reply(user_text, conversation_context=None, retrieved_products=None)
        -> {"assistant_text": str, "needs_clarification": bool}
    stream_reply(...) -> iterator of events:
        {"type": "token", "text": "..."}            incremental assistant text
        {"type": "reset", "text": "..."}            (rare) replace accumulated text
        {"type": "final", "assistant_text": ..., "needs_clarification": ..., ...}
"""
from __future__ import annotations

import atexit
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .config import LLMSettings, PROJECT_ROOT
from .fallback import rule_based_reply
from .guard import GuardResult, correction_message, validate_reply
from .prompt import build_messages, examples_for_variant
from .sales_play import Play, analyse_turn
from .schema import LLMReply, LLMResult, normalize_llm_inputs

ASK_REPEAT_TEXT = "Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class LLMError(RuntimeError):
    """Any failure while talking to an LLM runtime."""


class LLMUnavailableError(LLMError):
    """The configured LLM runtime cannot be reached or started."""


# ---------------------------------------------------------------------------
# Output parsing / cleaning
# ---------------------------------------------------------------------------

_EMOJI_RE = re.compile(
    "[" "\U0001F000-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "\U0000FE0F" "\U0000200D" "\U00002B00-\U00002BFF" "]",
    flags=re.UNICODE,
)
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_ASSISTANT_KEYS = ("assistant_text", "assistant_reply", "reply", "response", "text")
_KEY_PATTERN = re.compile(r'"(assistant_text|assistant_reply|reply|response|text)"\s*:')


def clean_assistant_text(text: str) -> str:
    """Normalise the reply so it is short, speakable and free of markup."""
    if not text:
        return ""
    out = str(text).strip()
    out = _FENCE_RE.sub("", out).strip()
    out = out.replace("\r", " ").replace("\n", " ")
    out = _EMOJI_RE.sub("", out)
    out = out.replace("**", "").replace("__", "").replace("`", "")
    # leading speaker labels like "Assistant:" / "Anbu:"
    out = re.sub(r"^\s*(assistant|anbu|bot|reply|answer)\s*[:：-]\s*", "", out, flags=re.IGNORECASE)
    # leading bullet markers
    out = re.sub(r"^\s*[-*•]+\s*", "", out)
    # strip wrapping quotes (straight or curly)
    while len(out) >= 2 and out[0] in "\"“”'" and out[-1] in "\"“”'":
        out = out[1:-1].strip()
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    if len(out) > 600:
        cut = out[:600]
        last = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        out = (cut[: last + 1] if last > 200 else cut.rstrip()) .strip()
    return out


@dataclass
class ParsedOutput:
    assistant_text: str
    needs_clarification: bool | None
    was_json: bool


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    low = str(value).strip().lower()
    if low in {"true", "yes", "1"}:
        return True
    if low in {"false", "no", "0"}:
        return False
    return None


def parse_llm_output(raw: str) -> ParsedOutput:
    """Parse the model output, tolerating small-model JSON imperfections."""
    if raw is None:
        return ParsedOutput("", None, False)
    text = str(raw).strip()
    text = _FENCE_RE.sub("", text).strip()

    # 1) Straight JSON (possibly surrounded by chatter)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start: end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                for key in _ASSISTANT_KEYS:
                    if key in obj and obj[key] is not None:
                        return ParsedOutput(
                            clean_assistant_text(str(obj[key])),
                            _coerce_bool(obj.get("needs_clarification")),
                            True,
                        )
        except (ValueError, TypeError):
            pass

    # 2) Broken JSON: pull out the assistant_text string with a regex
    m = re.search(r'"assistant_text"\s*:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.DOTALL)
    if m:
        try:
            decoded = json.loads('"' + m.group(1) + '"')
        except ValueError:
            decoded = m.group(1)
        needs_m = re.search(r'"needs_clarification"\s*:\s*(true|false)', text, flags=re.IGNORECASE)
        needs = None
        if needs_m:
            needs = needs_m.group(1).lower() == "true"
        return ParsedOutput(clean_assistant_text(decoded), needs, True)

    # 3) Plain text answer (model ignored the JSON instruction)
    return ParsedOutput(clean_assistant_text(text), None, False)


def text_needs_clarification(text: str) -> bool:
    """Heuristic used only when the model did not provide the flag."""
    low = (text or "").lower()
    if not low.strip():
        return True
    if "?" in low:
        return True
    markers = ("sollunga", "venuma", "irukka", "konjam clear", "once more", "please tell", "evlo", "which one")
    return any(m in low for m in markers)


def finalize_output(raw: str) -> LLMReply:
    """Turn raw model output into the validated contract reply."""
    parsed = parse_llm_output(raw)
    text = parsed.assistant_text
    if not text:
        return LLMReply(ASK_REPEAT_TEXT, True)
    needs = parsed.needs_clarification if parsed.needs_clarification is not None else text_needs_clarification(text)
    # Safety: an empty reply or a reply with only punctuation is treated as unclear.
    if len(re.sub(r"[^A-Za-z\u0B80-\u0BFF]", "", text)) < 2:
        return LLMReply(ASK_REPEAT_TEXT, True)
    return LLMReply(text, bool(needs))


class StreamingJSONFieldExtractor:
    """Incrementally extract the string value of ``assistant_text`` from a
    streamed JSON object.

    * Handles the value being split across arbitrary token boundaries.
    * Handles JSON escapes (``\\"``, ``\\n``, ``\\uXXXX`` ...).
    * Tolerates markdown code fences around the JSON.
    * If the model ignores the JSON format and starts with plain text, the
      extractor switches to "loose" mode and passes the text through.
    """

    _FENCE = "```"

    def __init__(self) -> None:
        self.state = "start"
        self.pending = ""
        self.emitted: list[str] = []
        self.raw_parts: list[str] = []
        self.saw_key = False
        self.loose = False
        self._escape_next = False
        self._unicode_buf = ""

    # -- public API --------------------------------------------------------
    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self.raw_parts.append(chunk)
        data = self.pending + chunk
        self.pending = ""
        emitted = self._process(data)
        if emitted:
            self.emitted.append(emitted)
        return emitted

    def finish(self) -> str:
        return ""

    @property
    def text(self) -> str:
        return "".join(self.emitted)

    @property
    def raw(self) -> str:
        return "".join(self.raw_parts)

    # -- state machine -----------------------------------------------------
    def _process(self, data: str) -> str:
        out: list[str] = []
        i = 0
        n = len(data)
        while i < n:
            if self.state == "start":
                # Skip whitespace, a leading BOM, and markdown fences.
                rest = data[i:].lstrip()
                if not rest:
                    return "".join(out)
                if rest.startswith("```"):
                    # fence plus optional language tag up to newline
                    nl = rest.find("\n")
                    if nl == -1:
                        if len(rest) < 24:  # could be "```json" split across chunks
                            self.pending = data[i:]
                            return "".join(out)
                        # strange fence without newline: drop the backticks only
                        rest = rest.lstrip("`")
                        i = n - len(rest)
                    else:
                        rest = rest[nl + 1:].lstrip()
                        i = n - len(rest)
                    if not rest:
                        return "".join(out)
                if rest[0] == "{":
                    self.state = "seek_key"
                    i = n - len(rest) + 1
                else:
                    self.loose = True
                    self.state = "loose"
                    i = n - len(rest)
                continue

            if self.state == "loose":
                out.append(data[i:])
                return "".join(out)

            if self.state == "seek_key":
                window = data[i:]
                m = _KEY_PATTERN.search(window)
                if not m:
                    # keep a short tail that could be the beginning of the key
                    keep = 24
                    if len(window) > keep:
                        i = n - keep
                        self.pending = data[i:]
                        return "".join(out)
                    self.pending = data[i:]
                    return "".join(out)
                self.saw_key = True
                self.state = "after_colon"
                i += m.end()
                continue

            if self.state == "after_colon":
                c = data[i]
                if c in " \t\r\n":
                    i += 1
                    continue
                if c == '"':
                    self.state = "in_string"
                    i += 1
                    continue
                if c in "},":
                    # key without a string value -> treat as empty
                    self.state = "done"
                    continue
                # something unexpected (e.g. null): stop extracting
                self.state = "done"
                continue

            if self.state == "in_string":
                c = data[i]
                if self._escape_next:
                    self._escape_next = False
                    if c == "n" or c == "r" or c == "t":
                        out.append(" ")
                    elif c == "b" or c == "f":
                        pass
                    elif c == "u":
                        self._unicode_buf = ""
                        self.state = "unicode"
                    else:
                        out.append(c)
                    i += 1
                    continue
                if c == "\\":
                    self._escape_next = True
                    i += 1
                    continue
                if c == '"':
                    self.state = "string_done"
                    i += 1
                    continue
                out.append(c)
                i += 1
                continue

            if self.state == "unicode":
                c = data[i]
                if c in "0123456789abcdefABCDEF":
                    self._unicode_buf += c
                    i += 1
                    if len(self._unicode_buf) == 4:
                        try:
                            out.append(chr(int(self._unicode_buf, 16)))
                        except ValueError:
                            pass
                        self.state = "in_string"
                    continue
                # malformed \u escape: recover
                self.state = "in_string"
                continue

            if self.state == "string_done":
                i = n
                break

            if self.state == "done":
                i = n
                break
        return "".join(out)


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only)
# ---------------------------------------------------------------------------

def _http_post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise LLMError(f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Cannot reach {url}: {exc}") from exc
    try:
        return json.loads(body)
    except ValueError as exc:
        raise LLMError(f"Invalid JSON from {url}: {body[:300]}") from exc


def _http_get(url: str, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read().decode("utf-8", errors="replace")
        except Exception:
            return exc.code, ""


def _sse_stream(url: str, payload: dict[str, Any], timeout: float) -> Iterator[str]:
    """Yield ``delta.content`` strings from an OpenAI-compatible SSE stream."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise LLMError(f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Cannot reach {url}: {exc}") from exc

    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("error"):
                err = obj["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise LLMError(f"LLM runtime error: {msg}")
            choices = obj.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if piece:
                yield str(piece)


def _ndjson_stream(url: str, payload: dict[str, Any], timeout: float) -> Iterator[dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise LLMError(f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Cannot reach {url}: {exc}") from exc
    with resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class ChatBackend:
    name = "base"

    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> str:  # pragma: no cover
        raise NotImplementedError

    def stream(self, messages: list[dict[str, str]], params: dict[str, Any]) -> Iterator[str]:  # pragma: no cover
        raise NotImplementedError


class LlamaServerBackend(ChatBackend):
    """llama.cpp ``llama-server`` with an optional managed subprocess."""

    name = "llama-server"
    _spawn_lock = threading.Lock()

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        self.base_url = settings.server_url.rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8081
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self._started_by_us = False
        self._atexit_registered = False

    # -- availability --------------------------------------------------------
    def can_autostart(self) -> bool:
        return bool(self.settings.server_autostart) and Path(self.settings.server_exe).is_file() and Path(self.settings.model_path).is_file()

    def is_running(self, timeout: float = 1.5) -> bool:
        try:
            status, body = _http_get(self.base_url + "/health", timeout=timeout)
            return status == 200
        except Exception:
            return False

    def ensure_server(self) -> None:
        if self.is_running():
            return
        with LlamaServerBackend._spawn_lock:
            if self.is_running():
                return
            if self._proc is not None and self._proc.poll() is None:
                self._wait_until_ready()
                return
            if not self.can_autostart():
                raise LLMUnavailableError(
                    "llama-server is not reachable at "
                    f"{self.base_url} and auto-start is not possible "
                    f"(server_autostart={self.settings.server_autostart}, "
                    f"exe exists={Path(self.settings.server_exe).is_file()}, "
                    f"model exists={Path(self.settings.model_path).is_file()}). "
                    "Run 'python -m llm_tts status' for details."
                )
            self._spawn()
            self._wait_until_ready()

    def _spawn(self) -> None:
        exe = Path(self.settings.server_exe)
        model = Path(self.settings.model_path)
        log_dir = PROJECT_ROOT / "outputs" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = log_dir / "llama-server.log"
        self._log_handle = open(self._log_path, "ab")
        cmd = [
            str(exe),
            "-m", str(model),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(self.settings.n_ctx),
            "-ngl", str(self.settings.n_gpu_layers),
            "-t", str(self.settings.threads),
            "-np", str(self.settings.parallel_slots),
            "--jinja",  # honour chat_template_kwargs (Qwen3 enable_thinking=false)
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(exe.parent),
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise LLMUnavailableError(f"Could not start llama-server ({exe}): {exc}") from exc
        self._started_by_us = True
        if not self._atexit_registered:
            atexit.register(self.stop_server)
            self._atexit_registered = True

    def _wait_until_ready(self) -> None:
        deadline = time.time() + max(5.0, float(self.settings.server_start_timeout))
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = ""
                try:
                    tail = self._log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                except Exception:
                    pass
                raise LLMUnavailableError(f"llama-server exited with code {self._proc.returncode}. Log tail: {tail}")
            if self.is_running(timeout=1.0):
                return
            time.sleep(0.25)
        raise LLMUnavailableError(f"llama-server did not become ready within {self.settings.server_start_timeout:.0f}s")

    def stop_server(self) -> None:
        proc = self._proc
        if proc is not None and self._started_by_us and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except Exception:
                pass
        self._proc = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    # -- requests ------------------------------------------------------------
    def _payload(self, messages: list[dict[str, str]], params: dict[str, Any], stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": "local",
            "messages": messages,
            "max_tokens": int(params.get("max_tokens", 200)),
            "temperature": float(params.get("temperature", 0.3)),
            "top_p": float(params.get("top_p", 0.9)),
            "repeat_penalty": float(params.get("repeat_penalty", 1.08)),
            "stream": stream,
        }
        model_name = Path(self.settings.model_path).name.lower()
        if "qwen3" in model_name and not self.settings.enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> str:
        self.ensure_server()
        url = self.base_url + "/v1/chat/completions"
        obj = _http_post_json(url, self._payload(messages, params, stream=False), timeout=float(params.get("timeout", 120.0)))
        try:
            return str(obj["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response from llama-server: {str(obj)[:300]}") from exc

    def stream(self, messages: list[dict[str, str]], params: dict[str, Any]) -> Iterator[str]:
        self.ensure_server()
        url = self.base_url + "/v1/chat/completions"
        yield from _sse_stream(url, self._payload(messages, params, stream=True), timeout=float(params.get("timeout", 120.0)))


class OllamaBackend(ChatBackend):
    """Ollama's native ``/api/chat`` endpoint."""

    name = "ollama"

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        self.base_url = settings.ollama_url.rstrip("/")
        self.model = settings.ollama_model

    def is_available(self, timeout: float = 1.5) -> bool:
        try:
            status, _ = _http_get(self.base_url + "/api/tags", timeout=timeout)
            return status == 200
        except Exception:
            return False

    def _payload(self, messages: list[dict[str, str]], params: dict[str, Any], stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": float(params.get("temperature", 0.3)),
                "top_p": float(params.get("top_p", 0.9)),
                "repeat_penalty": float(params.get("repeat_penalty", 1.08)),
                "num_predict": int(params.get("max_tokens", 200)),
                "num_ctx": int(self.settings.n_ctx),
            },
        }
        if "qwen3" in self.model.lower() and not self.settings.enable_thinking:
            payload["think"] = False
        return payload

    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> str:
        if not self.is_available(timeout=2.0):
            raise LLMUnavailableError(f"Ollama is not reachable at {self.base_url}")
        obj = _http_post_json(self.base_url + "/api/chat", self._payload(messages, params, stream=False), timeout=float(params.get("timeout", 120.0)))
        if obj.get("error"):
            raise LLMError(f"Ollama error: {obj['error']}")
        try:
            return str(obj["message"]["content"] or "")
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected response from Ollama: {str(obj)[:300]}") from exc

    def stream(self, messages: list[dict[str, str]], params: dict[str, Any]) -> Iterator[str]:
        if not self.is_available(timeout=2.0):
            raise LLMUnavailableError(f"Ollama is not reachable at {self.base_url}")
        for obj in _ndjson_stream(self.base_url + "/api/chat", self._payload(messages, params, stream=True), timeout=float(params.get("timeout", 120.0))):
            if obj.get("error"):
                raise LLMError(f"Ollama error: {obj['error']}")
            message = obj.get("message") or {}
            piece = message.get("content")
            if piece:
                yield str(piece)
            if obj.get("done"):
                break


def create_backend(settings: LLMSettings | None = None) -> ChatBackend | None:
    """Resolve the backend from settings. Returns ``None`` for fallback mode."""
    settings = settings or LLMSettings.from_env()
    choice = (settings.backend or "auto").strip().lower()
    if choice in {"fallback", "rule", "rules", "mock", "none", "rulebased", "rule-based"}:
        return None
    if choice in {"server", "llama-server", "llamaserver", "llamacpp", "llama_cpp", "local"}:
        return LlamaServerBackend(settings)
    if choice == "ollama":
        return OllamaBackend(settings)
    # auto
    server = LlamaServerBackend(settings)
    if server.is_running() or server.can_autostart():
        return server
    ollama = OllamaBackend(settings)
    if ollama.is_available():
        return ollama
    return None


# ---------------------------------------------------------------------------
# SalesLLM facade
# ---------------------------------------------------------------------------

class SalesLLM:
    """Stateless sales assistant: play -> prompt -> LLM -> grounding guard -> reply.

    For every turn :func:`llm_tts.sales_play.analyse_turn` computes a
    deterministic sales play (the ``SALES NOTE`` plus guard expectations).
    The LLM phrases the reply; :mod:`llm_tts.guard` then validates it and, if
    needed, retries once with a corrective message before falling back to the
    deterministic rule-based Tanglish reply.  Unclear/empty speech is answered
    immediately without calling the model.
    """

    def __init__(self, backend: ChatBackend | None = None, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings.from_env()
        self.backend: ChatBackend | None = backend if backend is not None else create_backend(self.settings)

    @property
    def backend_name(self) -> str:
        return self.backend.name if self.backend is not None else "fallback"

    def _params(self) -> dict[str, Any]:
        return {
            "max_tokens": self.settings.max_tokens,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
            "repeat_penalty": self.settings.repeat_penalty,
            "timeout": self.settings.request_timeout,
        }

    # -- prompt / guard helpers -------------------------------------------------
    def _messages(
        self,
        text: str,
        ctx: dict[str, Any],
        products: list[Any],
        play: Play,
    ) -> list[dict[str, str]]:
        return build_messages(
            text, ctx, products, self.settings, play=play,
            examples=examples_for_variant(self.settings.prompt_variant),
        )

    @staticmethod
    def _apply_needs(reply: LLMReply, play: Play) -> LLMReply:
        """The play knows deterministically whether a clarification is expected."""
        if play.needs_clarification is None:
            return reply
        return LLMReply(reply.assistant_text, bool(play.needs_clarification))

    def _rule_reply(
        self,
        text: str,
        ctx: dict[str, Any],
        products: list[Any],
        play: Play,
    ) -> LLMReply:
        if play.kind == "repeat":
            return LLMReply(ASK_REPEAT_TEXT, True)
        return self._apply_needs(rule_based_reply(text, ctx, products), play)

    def _check(
        self,
        reply_text: str,
        play: Play,
        text: str,
        ctx: dict[str, Any],
        products: list[Any],
    ) -> GuardResult:
        if not self.settings.guard_enabled:
            return GuardResult(True, [], {})
        return validate_reply(reply_text, play, text, ctx, products)

    @staticmethod
    def _with_correction(
        messages: list[dict[str, str]],
        previous_raw: str,
        correction: str,
    ) -> list[dict[str, str]]:
        """Append the rejected answer + a corrective user turn."""
        return list(messages) + [
            {"role": "assistant", "content": previous_raw or "{}"},
            {"role": "user", "content": correction},
        ]

    def _guarded_finalize(
        self,
        first_raw: str,
        messages: list[dict[str, str]],
        text: str,
        ctx: dict[str, Any],
        products: list[Any],
        play: Play,
        first_guard: GuardResult | None = None,
    ) -> tuple[LLMReply, str, dict[str, Any]]:
        """Validate the model output; retry with a correction; finally rule-based."""
        raw = first_raw
        rejected: list[list[str]] = []
        attempts = 0
        pending = first_guard
        while True:
            parsed = parse_llm_output(raw)
            candidate = parsed.assistant_text
            if pending is not None:
                guard = pending
            elif not candidate:
                guard = GuardResult(False, ["empty"], {})
            else:
                guard = self._check(candidate, play, text, ctx, products)
            pending = None
            if guard.ok:
                needs = parsed.needs_clarification
                if needs is None:
                    needs = text_needs_clarification(candidate)
                reply = self._apply_needs(LLMReply(candidate, bool(needs)), play)
                meta: dict[str, Any] = {
                    "attempts": attempts + 1,
                    "rejected": rejected,
                    "repaired": attempts > 0,
                    "guard_fallback": False,
                    "guard_issues": [],
                }
                return reply, raw, meta

            rejected.append(list(guard.issues))
            if attempts >= self.settings.guard_retries:
                break
            attempts += 1
            retry_messages = self._with_correction(messages, raw, correction_message(play, guard))
            try:
                raw = self.backend.generate(retry_messages, self._params())  # type: ignore[union-attr]
            except Exception as exc:  # retry failed -> rule-based fallback below
                rejected.append([f"retry_error:{type(exc).__name__}"])
                break

        fallback = self._rule_reply(text, ctx, products, play)
        meta = {
            "attempts": attempts + 1,
            "rejected": rejected,
            "repaired": True,
            "guard_fallback": True,
            "guard_issues": rejected[-1] if rejected else [],
        }
        return fallback, raw, meta

    # -- non-streaming ----------------------------------------------------------
    def generate_reply_detailed(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None = None,
        retrieved_products: list[Any] | None = None,
    ) -> LLMResult:
        text, ctx, products = normalize_llm_inputs(user_text, conversation_context, retrieved_products)
        t0 = time.perf_counter()
        play = analyse_turn(text, ctx, products)

        # Unclear / empty speech: fixed safe reply, no model call needed.
        if play.kind == "repeat":
            reply = LLMReply(ASK_REPEAT_TEXT, True)
            return LLMResult(
                reply, backend="guard", latency_s=time.perf_counter() - t0,
                extra={"play": play.kind, "attempts": 0},
            )

        # Direct state-backed intents (memory recall / product detail / order
        # tracking / out-of-scope): answer directly from state without calling
        # the LLM or drifting into product recommendations.
        if play.kind in {"memory_recall", "product_detail", "order_tracking", "out_of_scope"}:
            reply = self._rule_reply(text, ctx, products, play)
            return LLMResult(
                reply, backend="state", latency_s=time.perf_counter() - t0,
                extra={"play": play.kind, "attempts": 0},
            )

        if self.backend is None:
            reply = self._rule_reply(text, ctx, products, play)
            return LLMResult(
                reply, backend="fallback", latency_s=time.perf_counter() - t0,
                used_fallback=True, extra={"play": play.kind},
            )

        messages = self._messages(text, ctx, products, play)
        prompt_chars = sum(len(m["content"]) for m in messages)
        try:
            raw = self.backend.generate(messages, self._params())
        except Exception as exc:  # runtime failure -> optional safety net
            if not self.settings.allow_fallback:
                raise
            reply = self._rule_reply(text, ctx, products, play)
            return LLMResult(
                reply, backend="fallback", latency_s=time.perf_counter() - t0, used_fallback=True,
                error=f"{type(exc).__name__}: {exc}", prompt_chars=prompt_chars,
                extra={"play": play.kind, "guard_fallback": True},
            )

        reply, final_raw, meta = self._guarded_finalize(raw, messages, text, ctx, products, play)
        guard_fallback = bool(meta.pop("guard_fallback", False))
        return LLMResult(
            reply,
            backend="fallback" if guard_fallback else self.backend.name,
            latency_s=time.perf_counter() - t0,
            used_fallback=guard_fallback,
            raw_output=final_raw or "",
            prompt_chars=prompt_chars,
            extra={"play": play.kind, **meta},
        )

    def generate_reply(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None = None,
        retrieved_products: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Contract function: returns exactly {assistant_text, needs_clarification}."""
        return self.generate_reply_detailed(user_text, conversation_context, retrieved_products).reply.to_contract()

    # -- streaming --------------------------------------------------------------
    def stream_reply(
        self,
        user_text: str,
        conversation_context: dict[str, Any] | None = None,
        retrieved_products: list[Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream the reply as events; always ends with a ``final`` event.

        Events:
          ``{"type": "token", "text": ...}``  incremental reply text
          ``{"type": "reset", "text": ...}``  discard all text/audio produced so far, use this text
          ``{"type": "final", ...}``          authoritative final reply (always the last event)
        """
        text, ctx, products = normalize_llm_inputs(user_text, conversation_context, retrieved_products)
        t0 = time.perf_counter()
        play = analyse_turn(text, ctx, products)

        def _final_event(
            reply: LLMReply,
            backend: str,
            first_token_s: float | None = None,
            error: str | None = None,
            used_fallback: bool = False,
            **extra: Any,
        ) -> dict[str, Any]:
            event: dict[str, Any] = {
                "type": "final",
                "assistant_text": reply.assistant_text,
                "needs_clarification": bool(reply.needs_clarification),
                "backend": backend,
                "latency_s": time.perf_counter() - t0,
                "first_token_s": first_token_s,
                "used_fallback": used_fallback,
                "error": error,
                "play": play.kind,
            }
            event.update(extra)
            return event

        # 1) unclear speech: no model call needed
        if play.kind == "repeat":
            reply = LLMReply(ASK_REPEAT_TEXT, True)
            yield {"type": "token", "text": reply.assistant_text}
            yield _final_event(reply, "guard", attempts=0, repaired=False)
            return

        # 1b) direct state-backed intents: answer directly from state
        if play.kind in {"memory_recall", "product_detail", "order_tracking", "out_of_scope"}:
            reply = self._rule_reply(text, ctx, products, play)
            yield {"type": "token", "text": reply.assistant_text}
            yield _final_event(reply, "state", attempts=0, repaired=False)
            return

        # 2) rule-based only mode
        if self.backend is None:
            reply = self._rule_reply(text, ctx, products, play)
            yield {"type": "token", "text": reply.assistant_text}
            yield _final_event(reply, "fallback", used_fallback=True)
            return

        messages = self._messages(text, ctx, products, play)
        extractor = StreamingJSONFieldExtractor()
        chunks: list[str] = []
        first_token_s: float | None = None
        error: str | None = None

        try:
            for chunk in self.backend.stream(messages, self._params()):
                piece = extractor.feed(chunk)
                if piece:
                    if first_token_s is None:
                        first_token_s = time.perf_counter() - t0
                    chunks.append(piece)
                    yield {"type": "token", "text": piece}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if not self.settings.allow_fallback:
                raise
            reply = self._rule_reply(text, ctx, products, play)
            streamed_so_far = clean_assistant_text("".join(chunks))
            if streamed_so_far and streamed_so_far != reply.assistant_text:
                yield {"type": "reset", "text": reply.assistant_text}
            elif not streamed_so_far:
                yield {"type": "token", "text": reply.assistant_text}
            yield _final_event(reply, "fallback", first_token_s, error, True, guard_fallback=True)
            return

        raw = extractor.raw
        streamed_raw = "".join(chunks)
        streamed_clean = clean_assistant_text(streamed_raw)

        if extractor.saw_key and streamed_clean:
            first_text = streamed_clean
            parsed_needs = parse_llm_output(raw).needs_clarification
        else:
            parsed = finalize_output(raw)
            first_text = parsed.assistant_text
            parsed_needs = parsed.needs_clarification

        if not first_text:
            guard = GuardResult(False, ["empty"], {})
        else:
            guard = self._check(first_text, play, text, ctx, products)

        if guard.ok:
            needs = parsed_needs if parsed_needs is not None else text_needs_clarification(first_text)
            reply = self._apply_needs(LLMReply(first_text, bool(needs)), play)
            if not chunks:
                yield {"type": "token", "text": reply.assistant_text}
            elif streamed_raw != reply.assistant_text:
                yield {"type": "reset", "text": reply.assistant_text}
            yield _final_event(reply, self.backend.name, first_token_s, None, False, attempts=1, repaired=False)
            return

        # Guard rejected the streamed reply: correct once, then rule-based fallback.
        reply, final_raw, meta = self._guarded_finalize(
            raw, messages, text, ctx, products, play, first_guard=guard,
        )
        guard_fallback = bool(meta.pop("guard_fallback", False))
        if streamed_raw != reply.assistant_text:
            yield {"type": "reset", "text": reply.assistant_text}
        elif not chunks:
            yield {"type": "token", "text": reply.assistant_text}
        yield _final_event(
            reply, "fallback" if guard_fallback else self.backend.name,
            first_token_s, error, guard_fallback, guard_fallback=guard_fallback, **meta,
        )


# ---------------------------------------------------------------------------
# Module-level default instance + contract functions
# ---------------------------------------------------------------------------

_default_llm: SalesLLM | None = None
_default_lock = threading.Lock()


def get_default_llm() -> SalesLLM:
    """Lazily create the shared SalesLLM instance (backend resolved from env)."""
    global _default_llm
    with _default_lock:
        if _default_llm is None:
            _default_llm = SalesLLM()
        return _default_llm


def set_default_llm(llm: SalesLLM | None) -> None:
    """Inject a custom SalesLLM (used by tests and by the central backend)."""
    global _default_llm
    with _default_lock:
        _default_llm = llm


def generate_reply(
    user_text: str,
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
) -> dict[str, Any]:
    """Contract: customer text + context + products -> Tanglish reply JSON."""
    return get_default_llm().generate_reply(user_text, conversation_context, retrieved_products)


def stream_reply(
    user_text: str,
    conversation_context: dict[str, Any] | None = None,
    retrieved_products: list[Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Contract: streaming version of :func:`generate_reply`."""
    return get_default_llm().stream_reply(user_text, conversation_context, retrieved_products)


def shutdown() -> None:
    """Stop a llama-server that this module started (never stops external ones)."""
    global _default_llm
    with _default_lock:
        llm = _default_llm
        _default_llm = None
    if llm is not None and isinstance(llm.backend, LlamaServerBackend):
        llm.backend.stop_server()


__all__ = [
    "ASK_REPEAT_TEXT",
    "ChatBackend",
    "LLMError",
    "LLMUnavailableError",
    "LlamaServerBackend",
    "OllamaBackend",
    "ParsedOutput",
    "SalesLLM",
    "StreamingJSONFieldExtractor",
    "clean_assistant_text",
    "create_backend",
    "finalize_output",
    "generate_reply",
    "get_default_llm",
    "parse_llm_output",
    "set_default_llm",
    "shutdown",
    "stream_reply",
    "text_needs_clarification",
]

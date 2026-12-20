"""Runtime configuration for the Person 2 module (LLM + TTS).

Everything is configurable through environment variables so that the central
backend (Person 3) can override behaviour without touching code.

Run ``python -m llm_tts status`` to see the resolved configuration.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

# The reference prompt shipped with ai4bharat/IndicF5 (Punjabi female speaker).
# A Tamil reference clip is strongly recommended for Tamil output; override
# with INDICF5_REF_AUDIO / INDICF5_REF_TEXT.
INDICF5_DEFAULT_PROMPT_FILE = "prompts/PAN_F_HAPPY_00001.wav"
INDICF5_DEFAULT_REF_TEXT = (
    "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, "
    "ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ ਹਨ।"
)


def _as_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _as_int(value: object, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _as_float(value: object, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _env(name: str, default: str | None = None) -> str | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _default_model_path() -> str:
    """Pick the first Qwen 1.5B-1.7B checkpoint that exists locally."""
    # Qwen3-1.7B is the validated default (much better Tanglish + JSON
    # instruction following than Qwen2.5-1.5B on the same prompt).
    candidates = [
        PROJECT_ROOT / "models" / "Qwen3-1.7B-Q4_K_M.gguf",
        PROJECT_ROOT / "models" / "qwen3-1.7b-q4_k_m.gguf",
        PROJECT_ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return str(candidates[0])


def _default_server_exe() -> str:
    """Pick the bundled llama.cpp server binary (Vulkan first, then CPU)."""
    candidates = [
        PROJECT_ROOT / "tools" / "llama-vulkan" / "llama-server.exe",
        PROJECT_ROOT / "tools" / "llama-cpu" / "llama-server.exe",
        PROJECT_ROOT / "tools" / "llama-vulkan" / "llama-server",
        PROJECT_ROOT / "tools" / "llama-cpu" / "llama-server",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return str(candidates[0])


@dataclass
class LLMSettings:
    """Settings for the LLM half of the module."""

    # auto = local llama-server -> Ollama -> rule-based fallback
    backend: str = "auto"
    # --- managed llama-server (OpenAI-compatible) -------------------------
    server_url: str = "http://127.0.0.1:8081"
    server_exe: str = ""
    server_autostart: bool = True
    server_start_timeout: float = 90.0
    model_path: str = ""
    n_ctx: int = 4096
    n_gpu_layers: int = 99       # ignored by the CPU build, enables Vulkan/GPU offload
    threads: int = 4
    parallel_slots: int = 1
    # --- Ollama (alternative runtime) -------------------------------------
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:1.7b"
    # --- generation --------------------------------------------------------
    temperature: float = 0.3
    top_p: float = 0.9
    repeat_penalty: float = 1.08
    max_tokens: int = 200
    request_timeout: float = 120.0
    enable_thinking: bool = False  # Qwen3 "thinking" mode (off = faster replies, ~1-2 s/turn)
    allow_fallback: bool = True    # rule-based reply if the LLM runtime fails at call time
    # --- prompt / guard ----------------------------------------------------
    prompt_variant: str = "final"  # "final" (5 examples) | "with_unavailable" (6 examples, A/B)
    guard_enabled: bool = True     # validate + repair generated replies (grounding guard)
    guard_retries: int = 1         # corrective retries before the rule-based fallback
    # --- prompt budget -----------------------------------------------------
    max_products: int = 8
    max_history: int = 8
    max_description_chars: int = 220

    @classmethod
    def from_env(cls) -> "LLMSettings":
        return cls(
            backend=(_env("LLM_BACKEND", "auto") or "auto").lower(),
            server_url=_env("LLM_SERVER_URL", "http://127.0.0.1:8081") or "http://127.0.0.1:8081",
            server_exe=_env("LLM_SERVER_EXE", _default_server_exe()) or _default_server_exe(),
            server_autostart=_as_bool(_env("LLM_SERVER_AUTOSTART"), True),
            server_start_timeout=_as_float(_env("LLM_SERVER_START_TIMEOUT"), 90.0),
            model_path=_env("LLM_MODEL_PATH", _default_model_path()) or _default_model_path(),
            n_ctx=_as_int(_env("LLM_N_CTX"), 4096),
            n_gpu_layers=_as_int(_env("LLM_N_GPU_LAYERS"), 99),
            threads=_as_int(_env("LLM_THREADS"), 4),
            parallel_slots=_as_int(_env("LLM_PARALLEL_SLOTS"), 1),
            ollama_url=_env("OLLAMA_HOST", "http://127.0.0.1:11434") or "http://127.0.0.1:11434",
            ollama_model=_env("OLLAMA_MODEL", "qwen3:1.7b") or "qwen3:1.7b",
            temperature=_as_float(_env("LLM_TEMPERATURE"), 0.3),
            top_p=_as_float(_env("LLM_TOP_P"), 0.9),
            repeat_penalty=_as_float(_env("LLM_REPEAT_PENALTY"), 1.08),
            max_tokens=_as_int(_env("LLM_MAX_TOKENS"), 200),
            request_timeout=_as_float(_env("LLM_REQUEST_TIMEOUT"), 120.0),
            enable_thinking=_as_bool(_env("LLM_ENABLE_THINKING"), False),
            allow_fallback=_as_bool(_env("LLM_ALLOW_FALLBACK"), True),
            prompt_variant=(_env("LLM_PROMPT_VARIANT", "final") or "final").lower(),
            guard_enabled=_as_bool(_env("LLM_GUARD"), True),
            guard_retries=max(0, _as_int(_env("LLM_GUARD_RETRIES"), 1)),
            max_products=_as_int(_env("LLM_MAX_PRODUCTS"), 8),
            max_history=_as_int(_env("LLM_MAX_HISTORY"), 8),
            max_description_chars=_as_int(_env("LLM_MAX_DESCRIPTION_CHARS"), 220),
        )


@dataclass
class TTSSettings:
    """Settings for the Text-to-Speech half of the module."""

    # auto = IndicF5 (if usable) -> Edge TTS (Tamil neural voice) -> Windows SAPI
    backend: str = "auto"
    output_dir: str = ""
    cache: bool = True
    # --- IndicF5 (primary, gated Hugging Face model) -----------------------
    indicf5_model_id: str = "ai4bharat/IndicF5"
    indicf5_ref_audio: str = ""     # local reference wav; empty -> repo default prompt
    indicf5_ref_text: str = ""      # transcript of the reference audio
    hf_token: str = ""
    # --- Edge TTS fallback (neural, needs internet) -----------------------
    edge_voice: str = "ta-IN-PallaviNeural"
    edge_rate: str = "+0%"
    edge_pitch: str = "+0Hz"
    edge_volume: str = "+0%"
    # --- Windows SAPI fallback (offline, English voices only) -------------
    sapi_voice: str = ""
    # --- Tanglish handling --------------------------------------------------
    # auto = transliterate to Tamil script for Tamil-speaking voices
    transliterate: str = "auto"
    number_words: bool = False
    sample_rate: int = 24000

    @classmethod
    def from_env(cls) -> "TTSSettings":
        translit = (_env("TTS_TRANSLITERATE", "auto") or "auto").lower()
        if translit not in {"auto", "always", "never"}:
            translit = "auto"
        return cls(
            backend=(_env("TTS_BACKEND", "auto") or "auto").lower(),
            output_dir=_env("TTS_OUTPUT_DIR", "") or "",
            cache=_as_bool(_env("TTS_CACHE"), True),
            indicf5_model_id=_env("INDICF5_MODEL_ID", "ai4bharat/IndicF5") or "ai4bharat/IndicF5",
            indicf5_ref_audio=_env("INDICF5_REF_AUDIO", "") or "",
            indicf5_ref_text=_env("INDICF5_REF_TEXT", "") or "",
            hf_token=_env("HF_TOKEN", "") or _env("HUGGING_FACE_HUB_TOKEN", "") or "",
            edge_voice=_env("EDGE_TTS_VOICE", "ta-IN-PallaviNeural") or "ta-IN-PallaviNeural",
            edge_rate=_env("EDGE_TTS_RATE", "+0%") or "+0%",
            edge_pitch=_env("EDGE_TTS_PITCH", "+0Hz") or "+0Hz",
            edge_volume=_env("EDGE_TTS_VOLUME", "+0%") or "+0%",
            sapi_voice=_env("SAPI_VOICE", "") or "",
            transliterate=translit,
            number_words=_as_bool(_env("TTS_NUMBER_WORDS"), False),
            sample_rate=_as_int(_env("TTS_SAMPLE_RATE"), 24000),
        )

    def resolved_output_dir(self) -> Path:
        if self.output_dir:
            return Path(self.output_dir)
        return PROJECT_ROOT / "outputs" / "audio"


@dataclass
class ModuleSettings:
    """Bundle of everything, handy for tests."""

    llm: LLMSettings = field(default_factory=LLMSettings.from_env)
    tts: TTSSettings = field(default_factory=TTSSettings.from_env)

    @classmethod
    def from_env(cls) -> "ModuleSettings":
        return cls(llm=LLMSettings.from_env(), tts=TTSSettings.from_env())

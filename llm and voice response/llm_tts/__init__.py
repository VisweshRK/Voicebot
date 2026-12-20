"""Person 2 deliverable - Tanglish furniture sales assistant: LLM + voice output.

Public API
----------
LLM (frozen contract)::

    generate_reply(user_text, conversation_context=None, retrieved_products=None)
        -> {"assistant_text": str, "needs_clarification": bool}
    stream_reply(...) -> iterator of token / reset / final events

TTS (frozen contract)::

    generate_speech(text) -> path of a playable WAV file ("" when TTS is unavailable)

Streaming voice output::

    StreamingVoicePipeline().run(user_text, context, products)  # token/sentence/reset/final events

Classes: :class:`SalesLLM`, :class:`TTSService`, :class:`StreamingVoicePipeline`.
CLI: ``python -m llm_tts --help`` (``status``, ``ask``, ``speak``, ``chat``, ``scenarios``).
"""
from .guard import GuardResult, validate_reply
from .llm import (
    ASK_REPEAT_TEXT,
    LLMError,
    LLMUnavailableError,
    SalesLLM,
    generate_reply,
    get_default_llm,
    set_default_llm,
    shutdown,
    stream_reply,
)
from .sales_play import Play, analyse_turn
from .schema import LLMReply, LLMResult
from .streaming import SentenceSplitter, StreamingVoicePipeline, merge_wavs
from .tts import (
    DEFAULT_AUDIO_NAME,
    TTSResult,
    TTSService,
    generate_speech,
    get_default_tts,
    set_default_tts,
)

__version__ = "1.0.0"

__all__ = [
    "ASK_REPEAT_TEXT",
    "DEFAULT_AUDIO_NAME",
    "GuardResult",
    "LLMError",
    "LLMReply",
    "LLMResult",
    "LLMUnavailableError",
    "Play",
    "SalesLLM",
    "SentenceSplitter",
    "StreamingVoicePipeline",
    "TTSResult",
    "TTSService",
    "__version__",
    "analyse_turn",
    "generate_reply",
    "generate_speech",
    "get_default_llm",
    "get_default_tts",
    "merge_wavs",
    "set_default_llm",
    "set_default_tts",
    "shutdown",
    "stream_reply",
    "validate_reply",
]

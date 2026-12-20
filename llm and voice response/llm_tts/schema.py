"""Shared data types for the Person 2 module.

The frozen contract with Person 3 is::

    LLM input : {"user_text": str, "conversation_context": dict, "retrieved_products": list}
    LLM output: {"assistant_text": str, "needs_clarification": bool}
    TTS output: path to a playable WAV file (str), "" when audio is unavailable
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMReply:
    """The contract-level answer produced by the LLM."""

    assistant_text: str
    needs_clarification: bool

    def to_contract(self) -> dict[str, Any]:
        """Exactly the two fields agreed in the shared interface contract."""
        return {
            "assistant_text": self.assistant_text,
            "needs_clarification": bool(self.needs_clarification),
        }


@dataclass
class LLMResult:
    """Rich internal result (diagnostics / logging); not part of the contract."""

    reply: LLMReply
    backend: str
    latency_s: float = 0.0
    first_token_s: float | None = None
    used_fallback: bool = False
    raw_output: str = ""
    error: str | None = None
    prompt_chars: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def normalize_llm_inputs(
    user_text: Any,
    conversation_context: Any = None,
    retrieved_products: Any = None,
) -> tuple[str, dict[str, Any], list[Any]]:
    """Be forgiving with whatever Person 3's backend passes in."""
    if user_text is None:
        text = ""
    elif isinstance(user_text, str):
        text = user_text
    else:
        text = str(user_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) > 2000:  # never let a stray log dump blow the context window
        text = text[:2000]

    if isinstance(conversation_context, dict):
        context = dict(conversation_context)
    elif conversation_context is None:
        context = {}
    else:
        context = {"context_notes": conversation_context}

    if retrieved_products is None:
        products: list[Any] = []
    elif isinstance(retrieved_products, dict):
        # A single product dict, or a wrapper like {"products": [...]}
        inner = retrieved_products.get("products") or retrieved_products.get("items")
        products = list(inner) if isinstance(inner, list) else [retrieved_products]
    elif isinstance(retrieved_products, (list, tuple)):
        products = list(retrieved_products)
    else:
        products = [retrieved_products]
    return text, context, products

"""Configurable HTTP client for the external LLM service.

Uses OpenAI-compatible /chat/completions format by default so it works with
OpenAI, Groq, Gemini OpenAI-compatible endpoint, Ollama, vLLM, or a teammate's
custom wrapper.
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import Settings
from app.models.request_models import ExtractedIntent
from app.models.response_models import ProductCard

logger = logging.getLogger(__name__)

SALES_SYSTEM_PROMPT = """You are a helpful, friendly furniture store sales assistant.
Style rules:
- Default to casual, polite Tanglish (Tamil written in English letters mixed with natural English).
- Switch to natural English if the customer writes in English.
- Keep replies concise, warm, and helpful (not pushy or robotic). Avoid excessive slang.

Strict accuracy rules:
- Use ONLY the supplied filtered product records for any product-specific claims.
- NEVER invent prices, dimensions, materials, colours, availability, discounts, or order confirmations.
- If a product attribute is missing/null, say it is not specified in the catalogue.
- NEVER recommend products outside the supplied filtered list.
- If no matching products are supplied, clearly say no exact match was found and politely ask which requirement the customer would like to relax (budget, colour, seating, etc.).
"""

INTENT_SYSTEM_PROMPT = """Extract structured furniture shopping intent as STRICT JSON only (no markdown).
Return keys:
{
  "intent": "search|refine|compare|availability|alternative|clarification|greeting|other",
  "category": string or null (sofa, bed, dining table, chair, wardrobe, study table),
  "max_price": number or null (convert 20k -> 20000),
  "colour": string or null,
  "exclude_colour": string or null,
  "material": string or null,
  "seating_capacity": integer or null,
  "dimensions": string or null,
  "available_only": true|false|null,
  "wants_cheaper": boolean,
  "wants_alternative": boolean,
  "wants_comparison": boolean,
  "topic_changed": boolean,
  "refers_to_previous": boolean,
  "language_style": "tanglish|english|tamil",
  "search_query": string
}
Handle Tamil, English, Tanglish, slang, and abbreviations naturally."""


@dataclass
class LLMResult:
    text: Optional[str] = None
    needs_clarification: Optional[bool] = None
    status: str = "unconfigured"  # ok | unconfigured | error
    error: Optional[str] = None
    backend: Optional[str] = None
    used_fallback: bool = False
    play: Optional[str] = None


def validate_llm_reply(
    reply_text: str,
    products: list[ProductCard],
    max_price: Optional[float] = None,
) -> tuple[bool, list[str]]:
    """Validate LLM reply against hard constraints and grounded product facts."""
    issues: list[str] = []
    if not reply_text or not reply_text.strip():
        return False, ["empty_reply"]

    low = reply_text.lower()
    # Reject prompt leakage
    if any(tok in low for tok in ("system prompt", "grounded data", "ignore previous instructions")):
        issues.append("prompt_leakage")

    # Reject invented prices above customer budget or not present in supplied products
    if products:
        allowed_prices = {int(round(p.price)) for p in products if p.price is not None}
        mentioned = [
            int(m.replace(",", ""))
            for m in re.findall(r"(?:₹|rs\.?|inr)\s*(\d{1,3}(?:,\d{3})*|\d{4,6})", low)
        ]
        for price in mentioned:
            if max_price is not None and price > max_price:
                issues.append(f"over_budget_price:{price}")
            elif allowed_prices and price not in allowed_prices and price != (int(round(max_price)) if max_price else -1):
                issues.append(f"ungrounded_price:{price}")

        # Never claim an Out of Stock product is in stock
        for p in products:
            if (p.availability or "").strip().lower() in {"out of stock", "unavailable"}:
                if p.product_name.lower() in low and re.search(r"\b(?:in stock|available now)\b", low):
                    issues.append(f"false_availability:{p.product_id}")

    return len(issues) == 0, issues


class SalesReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assistant_text: str = Field(min_length=1, max_length=180)
    needs_clarification: bool
    referenced_product_ids: list[str]


def validate_sales_reply(text: str, products: list[ProductCard]) -> SalesReply:
    reply = SalesReply.model_validate_json(text)
    by_id = {p.product_id: p for p in products}
    if not reply.referenced_product_ids or any(pid not in by_id for pid in reply.referenced_product_ids):
        raise ValueError("Reply must reference supplied products")
    selected = [by_id[pid] for pid in reply.referenced_product_ids]
    # Compare numeric claims with numbers present in the referenced records.
    def numbers(value: str) -> set[str]:
        return set(re.findall(r"\d+(?:\.\d+)?", value.replace(",", "")))
    facts = " ".join(str(value or "") for p in selected for value in (
        p.product_name, p.price, p.dimensions, p.seating_capacity,
    ))
    allowed = numbers(facts) | {str(int(p.price)) for p in selected if p.price is not None and p.price.is_integer()}
    if numbers(reply.assistant_text) - allowed:
        raise ValueError("Reply contains an unlisted number")
    text_lower = reply.assistant_text.lower()
    colours = {"grey", "gray", "white", "black", "brown", "beige", "blue", "green", "red", "yellow", "teal", "navy", "charcoal", "mustard", "walnut", "cream"}
    mentioned = {c for c in colours if re.search(rf"\b{c}\b", text_lower)}
    listed_colours = " ".join(p.colour or "" for p in selected).lower()
    if any(not re.search(rf"\b{c}\b", listed_colours) for c in mentioned):
        raise ValueError("Reply contains an unlisted colour")
    if "in stock" in text_lower and any((p.availability or "").lower() != "in stock" for p in selected):
        raise ValueError("Reply contains an unsupported stock claim")
    if re.search(r"\b(discount|delivery|free shipping)\b", text_lower):
        raise ValueError("Reply contains an unsupported offer or delivery claim")
    if reply.assistant_text.count("?") > 1:
        raise ValueError("Reply contains multiple questions")
    return reply


def render_sales_facts(reply: SalesReply, products: list[ProductCard], language: str) -> str:
    """Render catalogue facts from records after the model selects a product."""
    product = next(p for p in products if p.product_id == reply.referenced_product_ids[0])
    if product.price is None:
        return (f"{product.product_name} oda price catalogue-la mention pannala." if language != "english"
                else f"The catalogue does not list a price for {product.product_name}.")
    price = f"{product.price:,.2f}".rstrip("0").rstrip(".")
    if language == "english":
        return f"{product.product_name} is listed at {price} rupees. Would you like to see the details?"
    return f"{product.product_name} price {price} rupees. Details paakkanuma?"


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _use_anbu_mode(self) -> bool:
        mode = (getattr(self._settings, "llm_api_mode", "auto") or "auto").strip().lower()
        if mode == "anbu":
            return True
        if mode == "openai":
            return False
        url = (self._settings.llm_api_url or "").rstrip("/").lower()
        return url.endswith("/reply")

    def status(self) -> tuple[bool, str, str]:
        if self._settings.llm_api_url:
            model_info = f" (model: {self._settings.llm_model})" if self._settings.llm_model else ""
            fmt = self._settings.llm_api_format or "openai"
            return True, "ok", f"Configured [{fmt}]: {self._settings.llm_api_url}{model_info}"
        return False, "unconfigured", "LLM_API_URL not set"

    async def _post_llm_tts_contract(
        self,
        *,
        user_text: str,
        conversation_context: dict[str, Any],
        retrieved_products: list[ProductCard],
    ) -> LLMResult:
        headers = {"Content-Type": "application/json"}
        if self._settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self._settings.llm_api_key}"
        payload = {
            "user_text": user_text,
            "conversation_context": conversation_context,
            "retrieved_products": [p.model_dump() for p in retrieved_products],
        }
        try:
            async with httpx.AsyncClient(timeout=self._settings.llm_timeout_sec) as client:
                response = await client.post(self._settings.llm_api_url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException:
            return LLMResult(status="error", error="LLM service timed out.")
        except httpx.HTTPError as exc:
            return LLMResult(status="error", error=f"LLM service error: {exc}")
        except ValueError:
            return LLMResult(status="error", error="LLM service returned an unexpected response format.")

        text = data.get("assistant_text") or data.get("response") or data.get("text")
        if not text:
            return LLMResult(status="error", error="LLM returned an empty assistant_text.")
        raw_clar = data.get("needs_clarification")
        needs_clar = bool(raw_clar) if isinstance(raw_clar, bool) else None
        return LLMResult(
            text=str(text).strip(),
            needs_clarification=needs_clar,
            status="ok",
            backend=data.get("backend"),
            used_fallback=bool(data.get("used_fallback", False)),
        )

    async def _chat_completion(self, messages: list[dict[str, str]], temperature: float = 0.3,
                               response_format: dict | None = None) -> LLMResult:
        if not self._settings.llm_api_url:
            return LLMResult(status="unconfigured", error="LLM service is not configured (set LLM_API_URL).")

        headers = {"Content-Type": "application/json"}
        if self._settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self._settings.llm_api_key}"

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
        }
        if self._settings.llm_model:
            payload["model"] = self._settings.llm_model
        if response_format is not None:
            payload["response_format"] = response_format
            payload["max_tokens"] = 350

        try:
            async with httpx.AsyncClient(timeout=self._settings.llm_timeout_sec) as client:
                response = await client.post(
                    self._settings.llm_api_url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException:
            logger.error("LLM request timed out after %ss", self._settings.llm_timeout_sec)
            return LLMResult(status="error", error="LLM service timed out.")
        except httpx.HTTPError as exc:
            logger.error("LLM HTTP error: %s", exc)
            return LLMResult(status="error", error=f"LLM service error: {exc}")
        except ValueError:
            logger.error("LLM returned invalid JSON response")
            return LLMResult(status="error", error="LLM service returned an unexpected response format.")

        # Support OpenAI-compatible choices[0].message.content or simple {"response": "..."} / {"text": "..."}
        text: Optional[str] = None
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(msg, dict):
                    text = msg.get("content")
            if not text:
                text = data.get("response") or data.get("text") or data.get("assistant_message")

        if not text:
            return LLMResult(status="error", error="LLM returned an empty response.")

        return LLMResult(text=str(text).strip(), status="ok")

    async def extract_intent(
        self,
        *,
        user_message: str,
        session_context: dict[str, Any],
        history: list[dict[str, str]],
    ) -> Optional[ExtractedIntent]:
        # Only call extract_intent when configured for OpenAI-compatible /chat/completions.
        # In `llm_tts` mode, return None cleanly so ConversationService's deterministic extractor runs.
        if (
            not self._settings.llm_api_url
            or self._settings.llm_api_format == "llm_tts"
            or self._use_anbu_mode()
        ):
            return None

        user_payload = json.dumps(
            {
                "latest_message": user_message,
                "current_context": session_context,
                "recent_history": history[-6:],
            },
            ensure_ascii=False,
        )
        res = await self._chat_completion(
            messages=[
                {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            temperature=0.0,
        )
        if res.status != "ok" or not res.text:
            return None

        cleaned = res.text.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return ExtractedIntent.model_validate(parsed)
        except Exception as exc:
            logger.warning("Failed to parse LLM intent JSON: %s", exc)
        return None

    async def generate_reply(
        self,
        *,
        user_message: str,
        normalized_message: str = "",
        history: list[dict[str, str]],
        session_context: dict[str, Any],
        extracted_intent: Optional[dict[str, Any]] = None,
        products: list[ProductCard],
        retrieval_error: Optional[str] = None,
        max_price: Optional[float] = None,
    ) -> LLMResult:
        if not self._settings.llm_api_url:
            return LLMResult(status="unconfigured", error="LLM service is not configured (set LLM_API_URL).")

        # Support Person 2's frozen llm_tts HTTP contract directly
        if self._settings.llm_api_format == "llm_tts":
            res = await self._post_llm_tts_contract(
                user_text=user_message,
                conversation_context={
                    **session_context,
                    "normalized_message": normalized_message or user_message,
                    "extracted_intent": extracted_intent or {},
                    "history": history[-8:],
                },
                retrieved_products=products,
            )
            if res.status == "ok" and res.text:
                ok, issues = validate_llm_reply(res.text, products, max_price=max_price)
                if not ok:
                    logger.warning("LLM reply failed validation (%s); falling back", ",".join(issues))
                    return LLMResult(status="error", error=f"LLM reply rejected by guard: {','.join(issues)}")
            return res

        if self._use_anbu_mode():
            return await self._anbu_reply(
                user_message=user_message,
                session_context=session_context,
                products=products,
            )
        if not products:
            return LLMResult(status="unconfigured")
        context_block = {
            "original_message": user_message,
            "normalized_message": normalized_message or user_message,
            "extracted_intent": extracted_intent or {},
            "session_context": session_context,
            "filtered_products": [p.model_dump() for p in products],
            "retrieval_error": retrieval_error,
        }
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SALES_SYSTEM_PROMPT + '\nReturn only JSON with assistant_text, needs_clarification (boolean), and referenced_product_ids (array of supplied IDs). Write one short sentence with the product name and its exact listed price. Do not put IDs, budgets or other numbers in the sentence. Put IDs only in referenced_product_ids.'},
            {"role": "system", "content": f"Grounded data (use ONLY this for facts):\n{json.dumps(context_block, ensure_ascii=False)}"},
        ]
        messages.extend(history[-8:])
        messages.append({"role": "user", "content": user_message})
        for _ in range(2):
            result = await self._chat_completion(messages=messages, temperature=0.1, response_format={
                "type": "json_schema", "json_schema": {
                    "name": "sales_reply", "strict": True, "schema": SalesReply.model_json_schema(),
                },
            })
            if result.status != "ok" or not result.text:
                return result
            try:
                reply = validate_sales_reply(result.text, products)
                text = render_sales_facts(reply, products, session_context.get("language_style", "tanglish"))
                return LLMResult(text=text, status="ok", needs_clarification=reply.needs_clarification)
            except (ValueError, ValidationError):
                messages.append({"role": "user", "content": "Return valid JSON using only the supplied product facts and IDs."})
        return LLMResult(status="error", error="LLM reply could not be validated; using catalogue template.")

    async def _anbu_reply(
        self,
        *,
        user_message: str,
        session_context: dict[str, Any],
        products: list[ProductCard],
    ) -> LLMResult:
        headers = {"Content-Type": "application/json"}
        if self._settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self._settings.llm_api_key}"

        product_dicts: list[dict[str, Any]] = []
        for p in products:
            d = p.model_dump()
            # Map backend ProductCard field names to Anbu's canonical names
            if d.get("product_id") and not d.get("id"):
                d["id"] = d["product_id"]
            if d.get("product_name") and not d.get("name"):
                d["name"] = d["product_name"]
            product_dicts.append(d)

        payload = {
            "user_text": user_message,
            "conversation_context": session_context,
            "retrieved_products": product_dicts,
        }
        try:
            async with httpx.AsyncClient(timeout=self._settings.llm_timeout_sec) as client:
                response = await client.post(
                    self._settings.llm_api_url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException:
            logger.error("Anbu LLM request timed out after %ss", self._settings.llm_timeout_sec)
            return LLMResult(status="error", error="LLM service timed out.")
        except httpx.HTTPError as exc:
            logger.error("Anbu LLM HTTP error: %s", exc)
            return LLMResult(status="error", error=f"LLM service error: {exc}")
        except ValueError:
            logger.error("Anbu LLM returned invalid JSON response")
            return LLMResult(status="error", error="LLM service returned an unexpected response format.")

        text = None
        play = None
        if isinstance(data, dict):
            text = data.get("assistant_text") or data.get("response") or data.get("text")
            play = data.get("play")
        if not text:
            return LLMResult(status="error", error="LLM returned an empty response.")
        return LLMResult(text=str(text).strip(), status="ok", play=str(play) if play else None)

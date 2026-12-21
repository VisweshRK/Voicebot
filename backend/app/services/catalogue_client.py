"""Catalogue retrieval client for the external Langflow v2 RAG workflow API.

Uses the official Langflow v2 workflow endpoint:
    POST {LANGFLOW_BASE_URL}/api/v2/workflows

Request body (non-streaming):
    {
        "flow_id": "{LANGFLOW_FLOW_ID}",
        "input_value": "<customer query>"
    }

Headers:
    {
        "Content-Type": "application/json",
        "x-api-key": "{LANGFLOW_API_KEY}"
    }

Returns both:
  A. Structured `products: list[ProductCard]` parsed safely from `output.text`
  B. Readable `raw_text: str` (`output.text`) for downstream LLM context

Does NOT implement RAG, embeddings, vector databases, filtering, or TTS.
A clearly marked MockCatalogueAdapter is provided ONLY for local development
when USE_MOCK_CATALOGUE=true. It is never used silently when Langflow fails.
"""

import asyncio
import csv
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import requests

from app.core.config import Settings
from app.models.response_models import ProductCard

logger = logging.getLogger(__name__)
_DEMO_CSV_PATH = Path(__file__).resolve().parents[3] / "data" / "synthetic_furniture_catalogue.csv"


def load_local_demo_catalogue(csv_path: Path = _DEMO_CSV_PATH) -> list[ProductCard]:
    """Load the synthetic demonstration CSV read-only. Never presented as live inventory."""
    if not csv_path.is_file():
        return []
    items: list[ProductCard] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            card = map_record_to_product(row)
            if card is not None:
                items.append(card)
    return items

# Metadata keys commonly present in Langflow payloads — never treat as product fields.
_LANGFLOW_METADATA_KEYS = {
    "properties",
    "sender",
    "sender_name",
    "timestamp",
    "session_metadata",
    "session_id",
    "flow_id",
    "files",
    "error",
    "edit",
    "category_id",
}

_FIELD_PATTERNS: list[tuple[str, str]] = [
    ("product_id", r"^(?:product[\s_-]*id|sku|id)$"),
    ("product_name", r"^(?:product[\s_-]*name|name|title)$"),
    ("category", r"^(?:category|type)$"),
    ("description", r"^(?:description|details|summary)$"),
    ("price", r"^(?:price(?:\s*\(?inr\)?)?|price[\s_-]*inr|cost|mrp)$"),
    ("colour", r"^(?:colou?r)$"),
    ("material", r"^(?:material)$"),
    ("dimensions", r"^(?:dimensions?(?:\s*\(?cm\)?)?|dimensions[\s_-]*cm|size)$"),
    ("seating_capacity", r"^(?:seating[\s_-]*capacity|seating|capacity)$"),
    ("availability", r"^(?:availability|stock|status)$"),
    ("image_url", r"^(?:product[\s_-]*image[\s_-]*url|image[\s_-]*url|image|photo[\s_-]*url)$"),
]


@dataclass
class RetrievalResult:
    products: list[ProductCard] = field(default_factory=list)
    raw_text: str = ""
    source: str = "unavailable"  # langflow | mock_dev | unavailable
    error: Optional[str] = None


def _parse_float(value: Any) -> Optional[float]:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan", "n/a", "not specified"}:
        return None
    # Strip currency prefixes (including the dot in "Rs.") and thousand-separator commas
    text = re.sub(r"(?i)\b(?:rs\.?|inr)\b|₹", " ", text).replace(",", "").strip()
    # Reject malformed multi-dot numbers like "19.999.00"
    if re.search(r"\d+\.\d+\.\d+", text):
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _parse_int(value: Any) -> Optional[int]:
    num = _parse_float(value)
    if num is None:
        return None
    return int(round(num))


def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith("<") and text.endswith(">"):
        return text[1:-1].strip() or None
    return text if text and text.lower() not in {"none", "null", "nan", "n/a", "not specified"} else None


def _normalize_label(label: str) -> Optional[str]:
    clean = re.sub(r"[*_`#]", "", label).strip().lower()
    if clean in _LANGFLOW_METADATA_KEYS:
        return None
    for field_name, pattern in _FIELD_PATTERNS:
        if re.fullmatch(pattern, clean):
            return field_name
    return None


def map_record_to_product(record: dict[str, Any]) -> Optional[ProductCard]:
    """Map a single raw dict record into a ProductCard, ignoring Langflow metadata."""
    if not isinstance(record, dict):
        return None

    pid = _clean_str(record.get("product_id") or record.get("id"))
    name = _clean_str(record.get("product_name") or record.get("name"))
    if not pid and not name:
        return None
    if not pid:
        # Derive stable placeholder only if name is present? No — keep explicit missing-safe value
        pid = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-") or "unknown"
    if not name:
        name = pid

    price = _parse_float(
        record.get("price") if record.get("price") is not None else record.get("price_inr")
    )
    dimensions = _clean_str(record.get("dimensions") or record.get("dimensions_cm"))
    seating = _parse_int(record.get("seating_capacity"))

    # Preserve original image URL cleanly (do not strip query strings)
    raw_img = record.get("image_url")
    image_url = _clean_str(raw_img)
    if image_url:
        md_img = re.search(r"\((https?://[^)\s]+)\)", image_url)
        if md_img:
            image_url = md_img.group(1)

    return ProductCard(
        product_id=pid,
        product_name=name,
        category=_clean_str(record.get("category")),
        description=_clean_str(record.get("description")),
        price=price,
        currency="INR",
        colour=_clean_str(record.get("colour") or record.get("color")),
        material=_clean_str(record.get("material")),
        dimensions=dimensions,
        seating_capacity=seating,
        availability=_clean_str(record.get("availability")),
        image_url=image_url,
    )


def _extract_json_payload(text: str) -> Any:
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return None


_INLINE_FIELD_LABELS = [
    ("product_id", r"Product\s+ID"),
    ("product_name", r"Product\s+Name"),
    ("category", r"Category"),
    ("description", r"Description"),
    ("price", r"Price(?:\s*\(INR\))?"),
    ("colour", r"Colou?r"),
    ("material", r"Material"),
    ("dimensions", r"Dimensions(?:\s*\(cm\))?"),
    ("seating_capacity", r"Seating\s+Capacity"),
    ("availability", r"Availability"),
    ("image_url", r"Product\s+Image(?:\s+URL)?|Image\s+URL"),
]

_INLINE_KEY_RE = re.compile(
    r"(?:" + "|".join(f"(?P<{name}>{pat})" for name, pat in _INLINE_FIELD_LABELS) + r")\s*:\s*",
    re.IGNORECASE,
)


def _extract_inline_product_records(text: str) -> list[dict[str, Any]]:
    """Extract one or more records from inline 'Furniture Product Information  Product ID: ...' text."""
    segments = re.split(r"(?=Furniture\s+Product\s+Information\b)", text, flags=re.IGNORECASE)
    records: list[dict[str, Any]] = []
    for seg in segments:
        matches = list(_INLINE_KEY_RE.finditer(seg))
        if not matches:
            continue
        record: dict[str, Any] = {}
        for idx, match in enumerate(matches):
            field_name = match.lastgroup
            if not field_name:
                continue
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(seg)
            value = seg[start:end].strip()
            if field_name not in record:
                record[field_name] = value
        if "product_id" in record or "product_name" in record:
            records.append(record)
    return records


def _extract_inline_product_record(text: str) -> Optional[dict[str, Any]]:
    """Extract fields from a single-line 'Furniture Product Information  Product ID: ...' string."""
    recs = _extract_inline_product_records(text)
    return recs[0] if recs else None


def _extract_all_json_blocks(text: str) -> list[Any]:
    """Extract one or more ```json ... ``` blocks (or a single JSON document) from text."""
    fences = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    results: list[Any] = []
    if fences:
        for block in fences:
            try:
                results.append(json.loads(block.strip()))
            except json.JSONDecodeError:
                continue
        return results
    try:
        results.append(json.loads(text.strip()))
    except json.JSONDecodeError:
        pass
    return results


def _merge_or_append_product(products_by_id: dict[str, ProductCard], card: ProductCard) -> None:
    """Deduplicate by product_id while preferring entries with a valid image_url."""
    existing = products_by_id.get(card.product_id)
    if existing is None:
        products_by_id[card.product_id] = card
        return
    # Prefer the record that actually has an image_url or more populated fields
    if not existing.image_url and card.image_url:
        products_by_id[card.product_id] = card


def parse_products_from_text(text: str) -> list[ProductCard]:
    """Parse structured furniture product records from readable text in output.text."""
    if not text or not text.strip():
        return []

    products_by_id: dict[str, ProductCard] = {}

    # 1. Extract all JSON blocks (Langflow v2 may return multiple ```json { ..., "text": "..." } ``` blocks)
    json_blocks = _extract_all_json_blocks(text)
    inner_texts: list[str] = []
    for obj in json_blocks:
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    card = map_record_to_product(item)
                    if card:
                        _merge_or_append_product(products_by_id, card)
        elif isinstance(obj, dict):
            # Langflow message wrapper containing "text" alongside metadata (properties, sender, flow_id, etc.)
            if isinstance(obj.get("text"), str):
                inner_texts.append(obj["text"])
            elif isinstance(obj.get("products"), list):
                for item in obj["products"]:
                    if isinstance(item, dict):
                        card = map_record_to_product(item)
                        if card:
                            _merge_or_append_product(products_by_id, card)
            elif any(k in obj for k in ("product_id", "product_name")):
                card = map_record_to_product(obj)
                if card:
                    _merge_or_append_product(products_by_id, card)

    if products_by_id:
        return list(products_by_id.values())

    texts_to_parse = inner_texts if inner_texts else [text]

    # 2. Parse inline single-line format ("Product ID: SF004 Product Name: ... Product Image: https://...")
    for chunk in texts_to_parse:
        for inline_rec in _extract_inline_product_records(chunk):
            card = map_record_to_product(inline_rec)
            if card:
                _merge_or_append_product(products_by_id, card)

    if products_by_id:
        return list(products_by_id.values())

    # 3. Parse multi-line key: value text blocks (supports bullets, numbering, bold markdown)
    records: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    last_field: Optional[str] = None

    for chunk in texts_to_parse:
        for raw_line in chunk.splitlines():
            line = raw_line.strip()
            if not line:
                last_field = None
                continue

            if re.fullmatch(r"[-=*_]{3,}", line):
                if current and ("product_id" in current or "product_name" in current):
                    records.append(current)
                    current = {}
                last_field = None
                continue

            cleaned_line = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", line).strip()
            kv_match = re.match(r"^([*_`#]*[A-Za-z][A-Za-z0-9\s_()/-]{0,40}?[*_`#]*)\s*:\s*(.*)$", cleaned_line)
            if kv_match:
                raw_key, raw_val = kv_match.group(1), kv_match.group(2).strip()
                field_name = _normalize_label(raw_key)
                if field_name:
                    if field_name in current and field_name in {"product_id", "product_name"}:
                        records.append(current)
                        current = {}
                    current[field_name] = raw_val
                    last_field = field_name
                    continue

            if last_field == "description" and current.get("description") is not None:
                current["description"] = f"{current['description']} {cleaned_line}".strip()
            elif re.match(r"^https?://\S+$", cleaned_line) and "image_url" not in current:
                current["image_url"] = cleaned_line

        if current and ("product_id" in current or "product_name" in current):
            records.append(current)
            current = {}

    for rec in records:
        card = map_record_to_product(rec)
        if card:
            _merge_or_append_product(products_by_id, card)
    return list(products_by_id.values())


def extract_output_text(payload: Any) -> Optional[str]:
    """Safely extract result['output']['text'] from a Langflow v2 workflow response."""
    if not isinstance(payload, dict):
        return None
    output = payload.get("output")
    if isinstance(output, dict) and isinstance(output.get("text"), str):
        return output["text"]
    return None


def parse_langflow_response(payload: Any) -> list[ProductCard]:
    """Parse products from a Langflow v2 API response (or legacy list/dict)."""
    text = extract_output_text(payload)
    if text is not None:
        return parse_products_from_text(text)

    if isinstance(payload, list):
        cards = [c for r in payload if isinstance(r, dict) and (c := map_record_to_product(r)) is not None]
        return cards
    if isinstance(payload, dict) and isinstance(payload.get("products"), list):
        return [c for r in payload["products"] if isinstance(r, dict) and (c := map_record_to_product(r)) is not None]
    return []


class MockCatalogueAdapter:
    """DEV-ONLY adapter returning a small clearly synthetic sample list.

    NEVER used automatically when Langflow fails. Enabled only when
    USE_MOCK_CATALOGUE=true is explicitly set in environment variables.
    """

    _DEV_ITEMS: list[dict[str, Any]] = [
        {
            "product_id": "DEV-SF001",
            "product_name": "[DEV SAMPLE] Compact 3-Seater Sofa",
            "category": "Sofa",
            "description": "Development-only sample record for offline UI testing.",
            "price_inr": 18500,
            "colour": "Grey",
            "material": "Fabric",
            "dimensions_cm": "180 x 80 x 85 cm",
            "seating_capacity": 3,
            "availability": "In Stock",
            "image_url": "",
        },
        {
            "product_id": "DEV-SF002",
            "product_name": "[DEV SAMPLE] Classic 3-Seater Sofa",
            "category": "Sofa",
            "description": "Development-only sample record for offline UI testing.",
            "price_inr": 19500,
            "colour": "Beige",
            "material": "Fabric",
            "dimensions_cm": "185 x 82 x 86 cm",
            "seating_capacity": 3,
            "availability": "In Stock",
            "image_url": "",
        },
        {
            "product_id": "DEV-DT001",
            "product_name": "[DEV SAMPLE] 4-Seater Dining Table",
            "category": "Dining Table",
            "description": "Development-only sample record for offline UI testing.",
            "price_inr": 15000,
            "colour": "Walnut",
            "material": "Engineered Wood",
            "dimensions_cm": "120 x 75 x 75 cm",
            "seating_capacity": 4,
            "availability": "In Stock",
            "image_url": "",
        },
    ]

    def retrieve(self) -> RetrievalResult:
        products = [c for item in self._DEV_ITEMS if (c := map_record_to_product(item)) is not None]
        raw_text = "\n\n".join(
            f"Product ID: {p.product_id}\nProduct Name: {p.product_name}\nPrice: {p.price}"
            for p in products
        )
        return RetrievalResult(products=products, raw_text=raw_text, source="mock_dev", error=None)


class CatalogueClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._mock = MockCatalogueAdapter()
        self._local = None
        if settings.retriever == "local" and not settings.use_mock_catalogue:
            from app.services.local_catalogue import LocalCatalogue
            self._local = LocalCatalogue(ranker=settings.retrieval_ranker)

    @property
    def _workflow_endpoint(self) -> str:
        if self._settings.langflow_base_url:
            return f"{self._settings.langflow_base_url}/api/v2/workflows"
        return self._settings.langflow_api_url

    def status(self) -> tuple[bool, str, str]:
        if self._local is not None:
            return True, "ok", f"Local catalogue: {len(self._local.products)} records"
        has_v2 = bool(self._settings.langflow_base_url and self._settings.langflow_flow_id)
        if has_v2:
            key_state = "API key set" if self._settings.langflow_api_key else "API key missing"
            return bool(self._settings.langflow_api_key), (
                "ok" if self._settings.langflow_api_key else "unconfigured"
            ), f"v2 endpoint {self._workflow_endpoint} ({key_state})"
        if self._settings.langflow_api_url:
            return True, "ok", f"Configured: {self._settings.langflow_api_url}"
        if self._settings.use_mock_catalogue:
            return True, "mock_dev", "USE_MOCK_CATALOGUE=true (dev-only sample adapter active)"
        return False, "unconfigured", "LANGFLOW_BASE_URL / LANGFLOW_FLOW_ID not set"

    def retrieve_sync(self, query: str) -> RetrievalResult:
        """Call Langflow v2 /api/v2/workflows synchronously using `requests` (non-streaming)."""
        endpoint = self._workflow_endpoint
        flow_id = self._settings.langflow_flow_id
        api_key = self._settings.langflow_api_key

        if not endpoint or not flow_id:
            if self._settings.use_mock_catalogue:
                logger.warning("Using DEV-ONLY MockCatalogueAdapter (USE_MOCK_CATALOGUE=true)")
                return self._mock.retrieve()
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error="Langflow is not configured (set LANGFLOW_BASE_URL and LANGFLOW_FLOW_ID in .env).",
            )

        if not api_key:
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error="LANGFLOW_API_KEY is missing in .env. Add your Langflow API key to connect.",
            )

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
        }
        payload = {
            "flow_id": flow_id,
            "input_value": query,
        }

        try:
            response = requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self._settings.langflow_timeout_sec,
            )
        except requests.exceptions.ConnectionError:
            logger.error("Connection refused/failed while calling Langflow at %s", endpoint)
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error=f"Could not connect to Langflow at {endpoint}. Make sure Docker/Langflow is running.",
            )
        except requests.exceptions.Timeout:
            logger.error("Langflow request timed out after %ss", self._settings.langflow_timeout_sec)
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error="Catalogue retrieval service timed out. Please try again.",
            )
        except requests.exceptions.RequestException as exc:
            logger.error("Langflow request error: %s", exc)
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error=f"Catalogue retrieval request failed: {exc}",
            )

        if response.status_code in {401, 403}:
            logger.error("Langflow rejected authentication (HTTP %d)", response.status_code)
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error=f"Langflow authentication failed (HTTP {response.status_code}). Check LANGFLOW_API_KEY in .env.",
            )

        if not response.ok:
            logger.error("Langflow returned HTTP %d", response.status_code)
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error=f"Langflow returned HTTP {response.status_code}.",
            )

        try:
            data = response.json()
        except ValueError:
            logger.error("Langflow returned invalid JSON")
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error="Langflow returned an invalid JSON response.",
            )

        raw_text = extract_output_text(data)
        if raw_text is None:
            logger.error("Langflow response missing output.text")
            return RetrievalResult(
                products=[],
                raw_text="",
                source="unavailable",
                error="Langflow response did not contain output.text.",
            )

        products = parse_products_from_text(raw_text)
        logger.info("Retrieved %d candidate products from Langflow v2", len(products))
        if len(products) <= 1 and self._settings.use_local_catalogue_fallback:
            demo_items = load_local_demo_catalogue()
            if demo_items:
                logger.warning(
                    "Langflow returned %d unique product(s); supplementing with synthetic local demo CSV (%d items) because USE_LOCAL_CATALOGUE_FALLBACK=true",
                    len(products),
                    len(demo_items),
                )
                merged: dict[str, ProductCard] = {p.product_id: p for p in demo_items}
                # Preserve Langflow-retrieved record metadata (e.g. image URLs) over blank CSV values
                for p in products:
                    existing = merged.get(p.product_id)
                    if existing is None or (p.image_url and not existing.image_url):
                        merged[p.product_id] = p
                return RetrievalResult(
                    products=list(merged.values()),
                    raw_text=raw_text,
                    source="langflow+local_demo_csv",
                    error=None,
                )
        return RetrievalResult(
            products=products,
            raw_text=raw_text,
            source="langflow",
            error=None,
        )

    async def retrieve(self, query: str, context: Optional[dict[str, Any]] = None) -> RetrievalResult:
        """Async wrapper around retrieve_sync for FastAPI endpoints."""
        if self._local is not None:
            ranked = self._local.search(query, context)
            return RetrievalResult(products=[product for product, _ in ranked], source="local")
        return await asyncio.to_thread(self.retrieve_sync, query)

"""Demo helpers that simulate Person 3's side of the contract.

Person 2 does not own retrieval, session memory or the website.  To make the
module runnable on its own (CLI ``chat``/``ask`` and the roadmap scenario
runner) this file provides:

* :class:`SampleCatalogue` - loads ``sample_data/sample_products.json`` and
  retrieves a few plausible products for an utterance with a small heuristic
  (category / seating / budget / style / colour / "cheaper" / "bigger" /
  "another colour" / "shown earlier").  It is a stand-in for Person 3's RAG
  layer, not a real retriever.
* :class:`ConversationSession` - keeps budget / category / seating / style,
  the current product and the previously shown products, builds the
  ``conversation_context`` dict and updates it after each reply.

Both are intentionally dependency-free and deterministic.  When integrating
with Person 3's backend, pass the real context and retrieved products straight
to :func:`llm_tts.generate_reply` / :func:`llm_tts.stream_reply` instead.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .context import extract_preferences, flatten_context
from .fallback import (
    CHEAPER_WORDS,
    COLOUR_CHANGE_WORDS,
    LARGER_WORDS,
    MATERIAL_STYLE_WORDS,
    RECALL_WORDS,
    REJECTION_WORDS,
    SEATING_CATEGORIES,
    SPECIFIC_HINTS,
    _product_colour,
    _product_in_stock,
    _product_name,
    _product_price,
    _product_seating,
    is_unclear,
    parse_budget,
    parse_category,
    parse_colours,
    parse_material,
    parse_seating,
    parse_styles,
)
from .guard import mentions_product
from .intent import (
    DIRECT_INTENTS,
    INTENT_ALTERNATIVES,
    INTENT_ORDER_TRACKING,
    INTENT_PRODUCT_DETAIL,
    INTENT_PRODUCT_DISCOVERY,
    classify_intent,
)

SAMPLE_PRODUCTS_PATH = Path(__file__).resolve().parent / "sample_data" / "sample_products.json"


def load_sample_products(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the demo furniture catalogue (12 products)."""
    p = Path(path) if path else SAMPLE_PRODUCTS_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"catalogue must be a JSON list: {p}")
    return [dict(item) for item in data if isinstance(item, dict)]


def _haystack(product: dict[str, Any]) -> str:
    """Searchable lowercase text of a product (hyphens treated as spaces)."""
    raw = " ".join(str(v) for v in product.values() if v not in (None, ""))
    return re.sub(r"\s+", " ", raw.lower().replace("-", " ")).strip()


def _has_any(low: str, phrases: tuple[str, ...]) -> bool:
    return any(p in low for p in phrases)


# Seating hints ("3 seater", "six seater", ...) are handled by parse_seating +
# the seating_capacity field; only the other hints ("king size", "water bed",
# "l-shape", ...) are matched against the product text.
_NON_SEATING_HINTS: tuple[str, ...] = tuple(h for h in SPECIFIC_HINTS if parse_seating(h) is None)


class SampleCatalogue:
    """Tiny stand-in for Person 3's retrieval over the sample products."""

    def __init__(self, products: list[dict[str, Any]] | None = None) -> None:
        self._products: list[dict[str, Any]] = list(products) if products is not None else load_sample_products()
        self._by_id = {str(p.get("id")): p for p in self._products if p.get("id") is not None}

    # -- basic access ----------------------------------------------------------
    def all(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self._products]

    def get(self, product_id: Any) -> dict[str, Any] | None:
        p = self._by_id.get(str(product_id))
        return dict(p) if p else None

    def by_ids(self, *ids: str) -> list[dict[str, Any]]:
        out = []
        for pid in ids:
            p = self.get(pid)
            if p is not None:
                out.append(p)
        return out

    # -- retrieval heuristic -----------------------------------------------------
    def retrieve(
        self,
        user_text: str,
        context: dict[str, Any] | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Return 0-``limit`` plausible products for the utterance.

        Returns ``[]`` whenever the request is too vague, unclear, recalls an
        earlier product (which lives in the context), or asks for something the
        catalogue does not have - exactly the situations where the assistant
        must clarify or honestly say it is unavailable.
        """
        text = user_text or ""
        low = text.lower()
        if is_unclear(text) or not text.strip():
            return []
        ctx = flatten_context(context)
        prefs = extract_preferences(context)
        cur: dict[str, Any] | None = None
        if isinstance(ctx.get("current_product"), dict):
            cur = dict(ctx["current_product"])
        elif ctx.get("current_product_id") not in (None, ""):
            cur = self.get(ctx["current_product_id"])
        elif isinstance(ctx.get("current_product"), str) and ctx["current_product"].strip():
            cur = self.get(ctx["current_product"].strip())

        pool = [p for p in self._products if _product_in_stock(p) is not False]
        limit = max(1, int(limit))

        intent = classify_intent(text, context)
        # Direct-answer intents (memory recall / product detail / order tracking)
        # must never trigger a catalogue search.
        if intent in DIRECT_INTENTS:
            return []

        # 1) "the model shown earlier" -> Person 3 would not re-retrieve; the
        #    assistant answers from conversation_context.previous_products.
        if _has_any(low, RECALL_WORDS):
            return []

        category = parse_category(text) or prefs.get("category")
        budget = parse_budget(text)
        if budget is None:
            budget = prefs.get("budget")
        seating = parse_seating(text)
        if seating is None:
            seating = prefs.get("seating_capacity")
        styles = [s for s in parse_styles(text) if s not in MATERIAL_STYLE_WORDS]
        if not styles and prefs.get("style"):
            styles = [s.strip() for s in str(prefs["style"]).split(",") if s.strip()]
        colours = parse_colours(text)
        if not colours and prefs.get("colour"):
            colours = [str(prefs["colour"]).strip().lower()]
        material = parse_material(text) or prefs.get("material")
        colour_change = _has_any(low, COLOUR_CHANGE_WORDS) or bool(
            re.search(r"(vera|veru|other|another|different)\s+colou?r", low)
        )
        cheaper = _has_any(low, CHEAPER_WORDS) or _has_any(low, REJECTION_WORDS)
        larger = _has_any(low, LARGER_WORDS)

        # 2) "another colour" -> same category & seating, different colour,
        #    closest price first, one per colour.
        if colour_change:
            if not cur:
                return []
            cur_cat = str(cur.get("category") or "").lower()
            cur_col = _product_colour(cur).lower()
            cur_seats = _product_seating(cur)
            alts = [
                p for p in pool
                if str(p.get("category") or "").lower() == cur_cat
                and _product_colour(p).lower() != cur_col
                and (cur_seats is None or _product_seating(p) == cur_seats)
            ]
            alts.sort(key=lambda p: abs((_product_price(p) or 0) - (_product_price(cur) or 0)))
            picked: list[dict[str, Any]] = []
            seen_colours: set[str] = set()
            for p in alts:
                col = _product_colour(p).lower()
                if col in seen_colours:
                    continue
                seen_colours.add(col)
                picked.append(p)
            return [cur] + picked[: limit - 1]

        # 3) "too costly / any cheaper?" -> the current product + same-category
        #    options ordered by price so the assistant can find real cheaper ones.
        if cheaper and cur:
            cur_cat = str(cur.get("category") or "").lower()
            cur_seats = _product_seating(cur)
            base = [
                p for p in pool
                if str(p.get("category") or "").lower() == cur_cat
                and (cur_seats is None or _product_seating(p) == cur_seats)
                and _product_price(p) is not None
            ]
            base.sort(key=lambda p: _product_price(p) or 0)
            result = base[:limit]
            if cur not in result and str(cur.get("id")) not in {str(p.get("id")) for p in result}:
                result.append(cur)
            return result

        # 4) "anything bigger?" -> the current product + larger same-category
        #    options (more seats, then higher price).
        if larger and cur:
            cur_cat = str(cur.get("category") or "").lower()
            cur_seats = _product_seating(cur) or 0
            base = [
                p for p in pool
                if str(p.get("category") or "").lower() == cur_cat
                and _product_seating(p) is not None
                and (_product_seating(p) or 0) > cur_seats
            ]
            base.sort(key=lambda p: (_product_seating(p) or 0, _product_price(p) or 0))
            return [cur] + base[: limit - 1]

        # 5) specific variant (e.g. "king size water bed", "L-shape sofa"):
        #    the variant hint in the utterance must be found in the product text.
        hints = [h for h in _NON_SEATING_HINTS if h in low]
        if category and hints:
            cands = [
                p for p in pool
                if str(p.get("category") or "").lower() == category
                and any(h in _haystack(p) for h in hints)
            ]
            return cands[:limit]

        # 5b) "compare these two dining tables" -> two same-category products
        if category and any(w in low for w in ("compare", "comparison", "difference", " vs ", "versus")):
            cands = [p for p in pool if str(p.get("category") or "").lower() == category]
            cands.sort(key=lambda p: _product_price(p) or 0)
            return cands[:2]

        # 5c) "Vera options irukka?" -> genuinely different products matching
        #     confirmed preferences, excluding the current product (and
        #     previously shown products when other matches exist).
        if intent == INTENT_ALTERNATIVES:
            if not category and seating is None and not cur:
                return []
            target_cat = category or (str(cur.get("category") or "").lower() if cur else None)
            cur_id = str(cur.get("id") or cur.get("name")) if cur else ""
            prev_ids = {
                str(p.get("id") or p.get("name"))
                for p in (ctx.get("previous_products") or [])
                if isinstance(p, dict)
            }
            if cur_id:
                prev_ids.add(cur_id)

            def alt_matches(p: dict[str, Any], use_styles: bool = True, use_colours: bool = True, use_material: bool = True, use_budget: bool = True) -> bool:
                if target_cat and str(p.get("category") or "").lower() != target_cat:
                    return False
                if seating is not None and _product_seating(p) != seating:
                    return False
                if use_colours and colours and _product_colour(p).lower() not in colours:
                    return False
                if use_material and material and material.lower() not in str(p.get("material") or "").lower():
                    return False
                if use_styles and styles and not any(s in _haystack(p) for s in styles):
                    return False
                if use_budget and budget is not None and (_product_price(p) or 0) > budget:
                    return False
                return True

            base_cands = [p for p in pool if alt_matches(p)]
            if not base_cands and (styles or colours or material):
                base_cands = [p for p in pool if alt_matches(p, use_styles=False, use_colours=False, use_material=False)]
            unseen = [p for p in base_cands if str(p.get("id") or p.get("name")) not in prev_ids]
            diff_cur = [p for p in base_cands if str(p.get("id") or p.get("name")) != cur_id]
            chosen = unseen or diff_cur
            chosen.sort(key=lambda p: (_product_price(p) or 0, str(p.get("name") or "")))
            return chosen[:limit]

        # 6) ordinary search: need at least a category or a seating capacity,
        #    and at least one qualifier (budget / seating / style / colour / material).
        #    For seating categories (sofa/chair/recliner/dining table), do not
        #    narrow down before seating capacity is confirmed.
        if not category and seating is None:
            return []
        if seating is None and budget is None and not styles and not colours and not material:
            return []
        if category in SEATING_CATEGORIES and seating is None and not styles and not colours and not material:
            return []

        def matches(
            p: dict[str, Any],
            use_styles: bool = True,
            use_colours: bool = True,
            use_material: bool = True,
            use_budget: bool = True,
        ) -> bool:
            if category and str(p.get("category") or "").lower() != category:
                return False
            if seating is not None and _product_seating(p) != seating:
                return False
            if use_colours and colours and _product_colour(p).lower() not in colours:
                return False
            if use_material and material and material.lower() not in str(p.get("material") or "").lower():
                return False
            if use_styles and styles and not any(s in _haystack(p) for s in styles):
                return False
            if use_budget and budget is not None and (_product_price(p) or 0) > budget:
                return False
            return True

        found = [p for p in pool if matches(p)]
        if not found and (styles or colours or material):
            # no exact style/colour/material match: relax those, keep category/seating/budget
            found = [p for p in pool if matches(p, use_styles=False, use_colours=False, use_material=False)]
        if not found and budget is not None:
            # everything is above budget: return the cheapest candidates so the
            # assistant can honestly say the cheapest option is over budget
            relaxed = [p for p in pool if matches(p, use_budget=False)]
            relaxed.sort(key=lambda p: _product_price(p) or 0)
            found = relaxed[:3]
        if not found:
            return []
        found.sort(key=lambda p: (_product_price(p) or 0, str(p.get("name") or "")))
        return found[:limit]


class ConversationSession:
    """Conversation memory + retrieval for the CLI demo and scenario runner.

    ``context()`` keeps explicitly provided customer preferences strictly
    separate from recommended/discussed products::

        {
          "customer_preferences": {
            "category": "sofa",
            "budget": 20000,
            "seating_capacity": null,
            "colour": null,
            "material": null,
            "style": null
          },
          "current_product": null,
          "previous_products": [],
          "conversation_intent": "product_discovery"
        }
    """

    def __init__(self, catalogue: SampleCatalogue | None = None) -> None:
        self.catalogue = catalogue or SampleCatalogue()
        self.reset()

    def reset(self) -> None:
        self.budget: int | None = None
        self.category: str | None = None
        self.seating_capacity: int | None = None
        self.colour: str | None = None
        self.material: str | None = None
        self.style: str | None = None
        self.current_product: dict[str, Any] | None = None
        self.shown_products: list[dict[str, Any]] = []   # oldest first
        self.conversation_intent: str = INTENT_PRODUCT_DISCOVERY
        self.history: list[dict[str, str]] = []
        self.last_context: dict[str, Any] = {}
        self.last_retrieved: list[dict[str, Any]] = []

    @property
    def seating(self) -> int | None:
        return self.seating_capacity

    @seating.setter
    def seating(self, value: int | None) -> None:
        self.seating_capacity = value

    # -- memory ------------------------------------------------------------------
    def _absorb_preferences(self, user_text: str) -> None:
        b = parse_budget(user_text)
        if b is not None:
            self.budget = b
        c = parse_category(user_text)
        if c:
            self.category = c
        s = parse_seating(user_text)
        if s is not None:
            self.seating_capacity = s
        mat = parse_material(user_text)
        if mat:
            self.material = mat
        st = [token for token in parse_styles(user_text) if token not in MATERIAL_STYLE_WORDS]
        if st:
            self.style = ", ".join(st)
        cols = parse_colours(user_text)
        low_text = (user_text or "").lower()
        is_col_change = _has_any(low_text, COLOUR_CHANGE_WORDS) or bool(
            re.search(r"(vera|veru|other|another|different)\s+colou?r", low_text)
        )
        if cols and not is_col_change:
            self.colour = cols[0]

    def context(self) -> dict[str, Any]:
        """The structured ``conversation_context`` dict handed to the LLM."""
        return {
            "customer_preferences": {
                "category": self.category,
                "budget": self.budget,
                "seating_capacity": self.seating_capacity,
                "colour": self.colour,
                "material": self.material,
                "style": self.style,
            },
            "current_product": dict(self.current_product) if self.current_product else None,
            "previous_products": [dict(p) for p in self.shown_products],
            "conversation_intent": self.conversation_intent,
        }

    def prepare(self, user_text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Classify intent, update explicit preferences, build context + retrieve products."""
        pre_ctx = self.context()
        intent = classify_intent(user_text, pre_ctx)
        self.conversation_intent = intent

        # Direct-answer questions never overwrite customer preferences and never
        # trigger a fresh catalogue search.
        if intent not in DIRECT_INTENTS:
            self._absorb_preferences(user_text)

        ctx = self.context()
        if intent == INTENT_PRODUCT_DETAIL:
            products = [dict(self.current_product)] if self.current_product else []
        elif intent in DIRECT_INTENTS:
            products = []
        else:
            products = self.catalogue.retrieve(user_text, ctx)

        self.last_context = ctx
        self.last_retrieved = products
        return ctx, products

    def record(self, user_text: str, assistant_text: str) -> None:
        """Store the turn and update current/previous products from the reply.

        Never modifies ``customer_preferences`` (category, budget, seating,
        colour, material, style).
        """
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})

        if self.conversation_intent in (DIRECT_INTENTS - {INTENT_PRODUCT_DETAIL}) or self.conversation_intent == INTENT_ORDER_TRACKING:
            return

        # pool of candidate products for mention detection, in priority order
        pool: list[dict[str, Any]] = []
        seen: set[str] = set()
        candidates = (
            list(self.last_retrieved)
            + list(self.shown_products)
            + ([self.current_product] if self.current_product else [])
            + self.catalogue.all()
        )
        for p in candidates:
            if not isinstance(p, dict):
                continue
            key = str(p.get("id") or p.get("name"))
            if key not in seen:
                seen.add(key)
                pool.append(p)

        low = (assistant_text or "").lower()
        mentioned: list[tuple[int, dict[str, Any]]] = []
        for p in pool:
            name = _product_name(p)
            if not name or not mentions_product(assistant_text or "", name):
                continue
            pos = low.find(name.lower())
            if pos < 0:
                pos = low.find(name.split()[0].lower())
            mentioned.append((pos if pos >= 0 else 10 ** 6, p))
        mentioned.sort(key=lambda item: item[0])

        if mentioned:
            top = dict(mentioned[0][1])
            self.current_product = top
            key = str(top.get("id") or top.get("name"))
            if all(str(q.get("id") or q.get("name")) != key for q in self.shown_products):
                self.shown_products.append(top)
        elif self.current_product is None and self.last_retrieved:
            self.current_product = dict(self.last_retrieved[0])

    # -- seeded state (handy for tests and scenarios) -------------------------------
    def seed(self, **state: Any) -> "ConversationSession":
        """Set session fields explicitly, e.g. ``seed(budget=20000, category='sofa')``."""
        for key, value in state.items():
            if not hasattr(self, key):
                raise AttributeError(f"unknown session field: {key}")
            setattr(self, key, value)
        return self


__all__ = [
    "ConversationSession",
    "SAMPLE_PRODUCTS_PATH",
    "SampleCatalogue",
    "load_sample_products",
]

"""Local catalogue loading and lexical ranking over structured records."""

import csv
import math
import re
from collections import Counter
from pathlib import Path

from app.models.response_models import ProductCard
from app.services.catalogue_client import map_record_to_product
from app.services.product_filter import apply_strict_filters

CATALOGUE_PATH = Path(__file__).resolve().parents[3] / "data" / "synthetic_furniture_catalogue.csv"
_SYNONYMS = {
    "sofa": "couch sectional", "bed": "cot queen king single", "wardrobe": "cupboard almirah",
    "chair": "narkali", "wood": "maram", "modern": "contemporary minimal",
    "grey": "gray saambal", "white": "vellai", "black": "karuppu", "blue": "neelam",
    "dining": "saapadu", "study": "padippu",
}


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9\u0b80-\u0bff]+", text.lower())
    words = [{"sofas": "sofa", "beds": "bed", "chairs": "chair", "wardrobes": "wardrobe",
              "desks": "desk", "tables": "table"}.get(word, word) for word in words]
    return words + [extra for word in words for extra in _SYNONYMS.get(word, "").split()]


class LocalCatalogue:
    def __init__(self, path: Path = CATALOGUE_PATH, ranker: str = "bm25") -> None:
        with path.open(encoding="utf-8-sig", newline="") as source:
            self.products = [p for row in csv.DictReader(source) if (p := map_record_to_product(row))]
        self._documents = {
            p.product_id: Counter(_tokens(" ".join(str(v or "") for v in (
                p.product_name, p.category, p.description, p.colour, p.material,
            )))) for p in self.products
        }
        self._average_length = sum(sum(d.values()) for d in self._documents.values()) / max(1, len(self._documents))
        self._frequency = Counter(word for doc in self._documents.values() for word in doc)
        self._encoder = None
        self._vectors = {}
        if ranker == "hybrid":
            from app.services.e5_encoder import E5Encoder
            self._encoder = E5Encoder()
            texts = ["passage: " + " ".join(str(v or "") for v in (
                p.product_name, p.category, p.description, p.colour, p.material,
            )) for p in self.products]
            self._vectors = dict(zip((p.product_id for p in self.products), self._encoder.encode(texts)))
        elif ranker != "bm25":
            raise ValueError("Ranker must be bm25 or hybrid")

    def search(self, query: str, filters: dict | None = None, limit: int = 5) -> list[tuple[ProductCard, float]]:
        filters = filters or {}
        allowed = {"category", "max_price", "colour", "exclude_colours", "material", "seating_capacity", "dimensions", "available_only"}
        candidates = apply_strict_filters(self.products, **{k: v for k, v in filters.items() if k in allowed}).products
        terms = set(_tokens(query))
        count = len(self._documents)

        def score(product: ProductCard) -> float:
            doc = self._documents[product.product_id]
            length = sum(doc.values())
            result = 0.0
            for term in terms:
                tf = doc[term]
                if tf:
                    df = self._frequency[term]
                    idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
                    result += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / self._average_length))
            return result

        ranked = [(p, score(p)) for p in candidates]
        if self._encoder is not None and ranked and query.strip():
            vector = self._encoder.encode(["query: " + query])[0]
            max_score = max((value for _, value in ranked), default=0) or 1
            ranked = [(p, 0.75 * value / max_score + 0.25 * float(vector @ self._vectors[p.product_id]))
                      for p, value in ranked]
        if terms:
            ranked = [(p, value) for p, value in ranked if value > 0]
        return sorted(ranked, key=lambda item: (-item[1], item[0].product_id))[:limit]

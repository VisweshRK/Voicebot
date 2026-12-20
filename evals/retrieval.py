"""Evaluate the deterministic extractor and local catalogue together."""

import sys
import argparse
from time import perf_counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services.conversation_service import rule_based_extract_intent
from app.services.local_catalogue import LocalCatalogue
from app.services.product_filter import apply_strict_filters
from app.services.session_service import SessionContext
from evals.retrieval_cases import CASES


def run(ranker="bm25"):
    start = perf_counter()
    catalogue = LocalCatalogue(ranker=ranker)
    recalls, precisions, reciprocal_ranks, violations = [], [], [], 0
    for query, expected in CASES:
        intent = rule_based_extract_intent(query, SessionContext("eval"))
        filters = {key: value for key, value in {
            "category": intent.category, "max_price": intent.max_price,
            "colour": intent.colour, "material": intent.material,
            "seating_capacity": intent.seating_capacity,
        }.items() if value is not None}
        hits = [p for p, _ in catalogue.search(query, filters)]
        ids = {p.product_id for p in hits}
        reciprocal_ranks.append(next((1 / i for i, p in enumerate(hits, 1) if p.product_id in expected), 0))
        recalls.append(len(ids & set(expected)) / len(expected))
        precisions.append(len(ids & set(expected)) / 5)
        valid = {p.product_id for p in apply_strict_filters(catalogue.products, **filters).products}
        violations += len(ids - valid)
        if not ids.intersection(expected):
            print(f"MISS {query!r}: {sorted(ids)}")
    result = {"queries": len(CASES), "recall@5": sum(recalls) / len(recalls),
              "precision@5": sum(precisions) / len(precisions), "constraint violations": violations,
              "MRR@5": sum(reciprocal_ranks) / len(reciprocal_ranks),
              "elapsed seconds": perf_counter() - start}
    print(" | ".join(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}"
                     for key, value in result.items()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranker", choices=["bm25", "hybrid"], default="bm25")
    run(parser.parse_args().ranker)

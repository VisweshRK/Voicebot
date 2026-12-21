"""Typed multi-turn checks for the local catalogue and session context."""

import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from fastapi.testclient import TestClient
from app.core.config import Settings
from app.main import create_app

# Each case contains an initial request and a follow-up with expected filters.
CASES = [
    ("20k kulla 3 seater sofa", "cheaper", {"category": "sofa", "max_price": 18998.0}),
    ("20k sofa", "vera colour", {"category": "sofa", "max_price": 20000.0}),
    ("sofa", "under 15000", {"category": "sofa", "max_price": 15000.0}),
    ("bed", "white", {"category": "bed", "colour": "white"}),
    ("chair", "black", {"category": "chair", "colour": "black"}),
    ("wardrobe", "grey", {"category": "wardrobe", "colour": "grey"}),
    ("dining table", "4 seater", {"category": "dining table"}),
    ("study desk", "white", {"category": "study table", "colour": "white"}),
    ("sofa", "wooden", {"category": "sofa", "material": "wood"}),
    ("sofa", "velvet", {"category": "sofa", "material": "velvet"}),
    ("sofa", "3 seater", {"category": "sofa", "seating_capacity": 3}),
    ("bed", "20k kulla", {"category": "bed", "max_price": 20000.0}),
    ("chair", "under 5000", {"category": "chair", "max_price": 5000.0}),
    ("sofa 20k", "bed", {"category": "bed"}),
    ("bed 20k", "chair", {"category": "chair"}),
    ("sofa grey", "white", {"category": "sofa", "colour": "white"}),
    ("sofa 20k", "remove budget restriction", {"category": "sofa"}),
    ("chair black", "any colour", {"category": "chair"}),
    ("sofa", "compare", {"category": "sofa"}),
    ("sofa", "second one", {"category": "sofa"}),
    ("bed", "second one", {"category": "bed"}),
    ("wardrobe", "second one", {"category": "wardrobe"}),
    ("chair", "show me another", {"category": "chair"}),
    ("sofa", "available", {"category": "sofa", "available_only": True}),
    ("dining chair", "black", {"category": "chair", "colour": "black"}),
]


def run():
    client = TestClient(create_app(Settings(session_db_path="", llm_api_url="", retriever="local", use_mock_catalogue=False)))
    failures, latencies = [], []
    for index, (first, second, expected) in enumerate(CASES):
        for message in (first, second):
            start = perf_counter()
            response = client.post("/chat", json={"session_id": f"eval-{index}", "user_message": message})
            latencies.append((perf_counter() - start) * 1000)
            response.raise_for_status()
        actual = response.json()["filters_applied"]
        if any(actual.get(key) != value for key, value in expected.items()):
            failures.append((index, second, actual))
    for failure in failures:
        print("Conversation FAIL", failure)
    print(f"Conversation: {len(CASES)-len(failures)}/{len(CASES)} scripts; mean {sum(latencies)/len(latencies):.1f} ms/turn (typed, no LLM)")
    return len(failures)


if __name__ == "__main__":
    run()

"""Measure live structured-reply acceptance and latency against local llama.cpp."""

import asyncio
import statistics
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.core.config import Settings
from app.services.llm_client import LLMClient
from app.services.local_catalogue import LocalCatalogue

CASES = [
    ("Show me a sofa under 20000", "SF001"), ("Is this sofa grey?", "SF001"),
    ("Tell me about this wooden sofa", "SF004"), ("Show this bed", "BD001"),
    ("Tell me about this office chair", "CH001"), ("Show this dining table", "DT001"),
    ("Tell me about this wardrobe", "WR001"), ("Show this study desk", "ST004"),
]


async def run():
    catalogue = {p.product_id: p for p in LocalCatalogue().products}
    llm = LLMClient(Settings(llm_api_url="http://127.0.0.1:8081/v1/chat/completions",
                             llm_api_mode="openai", llm_model="furniture-local", llm_timeout_sec=120))
    times, accepted = [], 0
    for question, pid in CASES:
        start = perf_counter()
        result = await llm.generate_reply(user_message=question, history=[], session_context={}, products=[catalogue[pid]])
        times.append(perf_counter() - start)
        accepted += result.status == "ok"
        print(f"{pid} {result.status} {times[-1]:.2f}s")
    print(f"Accepted {accepted}/{len(CASES)}; median {statistics.median(times):.2f}s; total {sum(times):.2f}s")


if __name__ == "__main__":
    asyncio.run(run())

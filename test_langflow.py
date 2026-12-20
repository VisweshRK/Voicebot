"""Independent connection test for the Langflow v2 RAG workflow API.

Usage:
    python test_langflow.py

Reads LANGFLOW_BASE_URL, LANGFLOW_FLOW_ID, and LANGFLOW_API_KEY from `.env`.
Never prints or logs the API key.
"""

import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

# Ensure backend package can be imported for shared parsing logic
ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.catalogue_client import extract_output_text, parse_products_from_text

TEST_QUERY = "Show me a sofa"


def main() -> int:
    load_dotenv(ROOT_DIR / ".env", override=False)

    base_url = os.getenv("LANGFLOW_BASE_URL", "").strip().rstrip("/")
    flow_id = os.getenv("LANGFLOW_FLOW_ID", "").strip()
    api_key = os.getenv("LANGFLOW_API_KEY", "").strip()
    timeout_sec = float(os.getenv("LANGFLOW_TIMEOUT_SEC", "30") or "30")

    print("=== Langflow v2 Connection Test ===")
    if not base_url:
        print("FAIL: LANGFLOW_BASE_URL is missing in .env (expected: http://localhost:7860)")
        return 1
    if not flow_id:
        print("FAIL: LANGFLOW_FLOW_ID is missing in .env")
        return 1
    if not api_key:
        print("FAIL: LANGFLOW_API_KEY is missing/empty in .env.")
        print("Action: Open your .env file and paste your Langflow API key after LANGFLOW_API_KEY=")
        return 1

    endpoint = f"{base_url}/api/v2/workflows"
    print(f"Endpoint : {endpoint}")
    print(f"Flow ID  : {flow_id}")
    print(f"API Key  : [configured, hidden]")
    print(f"Query    : {TEST_QUERY}")
    print("-" * 40)

    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
    }
    payload = {
        "flow_id": flow_id,
        "input_value": TEST_QUERY,
    }

    try:
        response = requests.post(endpoint, json=payload, headers=headers, timeout=timeout_sec)
    except requests.exceptions.ConnectionError:
        print("FAIL: Connection refused / unreachable.")
        print("Tip : Make sure Docker Desktop and the `furniture-langflow` container are running.")
        return 1
    except requests.exceptions.Timeout:
        print(f"FAIL: Request timed out after {timeout_sec}s.")
        return 1
    except requests.exceptions.RequestException as exc:
        print(f"FAIL: Request error: {exc}")
        return 1

    if response.status_code in {401, 403}:
        print(f"FAIL: Authentication failed (HTTP {response.status_code}).")
        print("Tip : Check that LANGFLOW_API_KEY in .env is valid and active in Langflow.")
        return 1

    if not response.ok:
        print(f"FAIL: Langflow returned HTTP {response.status_code}.")
        print(f"Body: {response.text[:400]}")
        return 1

    try:
        data = response.json()
    except ValueError:
        print("FAIL: Langflow returned invalid JSON.")
        return 1

    output_text = extract_output_text(data)
    if output_text is None:
        print("FAIL: Response JSON did not contain result['output']['text'].")
        print(f"Top-level keys received: {list(data.keys()) if isinstance(data, dict) else type(data).__name__}")
        return 1

    print("SUCCESS: Connected to Langflow v2 workflow API!")
    print("\n--- Raw output.text ---")
    print(output_text)

    products = parse_products_from_text(output_text)
    print(f"\n--- Parsed Products ({len(products)}) ---")
    if not products:
        print("No structured products could be parsed from output.text (empty retrieval or custom format).")
        return 0

    for idx, p in enumerate(products, start=1):
        price_str = f"INR {int(round(p.price)):,}" if p.price is not None else "Not specified"
        print(
            f"{idx}. {p.product_name} | ID: {p.product_id} | Price: {price_str} | "
            f"Image URL: {p.image_url or 'Not specified'}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

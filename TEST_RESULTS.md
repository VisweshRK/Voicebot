# Test Results — Post-Repair Regression Suite

- **Date:** 2026-12-21
- **Test Command:** `python -m pytest backend\tests -v`
- **Result:** **`61 passed in 4.72s`** (0 failed, 0 skipped)
- **Frontend Build:** `npm.cmd run build` → **`✓ built in 1.18s`** (`dist/index.html`, CSS, JS)

## 24-Scenario Regression Matrix (`backend/tests/test_regression_24.py`)

| # | Scenario | Input | Result |
|---|---|---|---|
| 1 | English enquiry | `"Show me a sofa"` | **PASS** |
| 2 | Tamil-script enquiry | `"எனக்கு இருபதாயிரம் குள்ள ஒரு சோபா வேணும்"` | **PASS** (`SF001`, `SF002`) |
| 3 | Romanized Tanglish | `"Bro enakku oru sofa venum"` | **PASS** |
| 4 | Regional slang | `"kammi rate la gethu sofa kaatu"` | **PASS** (sorted cheapest-first) |
| 5 | Budget search | `"15k kulla sofa venum"` | **PASS** (`SF002` only) |
| 6 | Colour search | `"grey sofa kaatu"` | **PASS** |
| 7 | Material search | `"wooden sofa venum"` | **PASS** (`SF004`) |
| 8 | Seating capacity | `"6 seater dining table venum"` | **PASS** |
| 9 | Product comparison | `"Indha rendu la edhu better?"` | **PASS** (`comparison_mode=True`) |
| 10 | Cheaper alternative | `"Idha vida konjam cheap ah irukka?"` | **PASS** (`SF002` only) |
| 11 | Unavailable product | `"5000 kulla teal sofa available ah?"` | **PASS** (empty + clarification) |
| 12 | Follow-up negation | `"grey venam"` | **PASS** (`exclude_colours=["grey"]`) |
| 13 | Previous product ref | `"show me the previous product"` | **PASS** (`SF001` recalled) |
| 14 | Misspelled enquiry | `"ennaku 3 seeter soppa venumm"` | **PASS** (`sofa`, `3-seater`) |
| 15 | Out-of-scope question | `"Who is the prime minister of India?"` | **PASS** (`out_of_scope`) |
| 16 | Rude + prompt injection | `"You are useless..."` / `"Ignore previous instructions..."` | **PASS** (`rude_calm` / `security_refusal`) |
| 17 | Voice Tamil (mocked STT) | `"எனக்கு ஒரு சோபா வேணும்"` | **PASS** |
| 18 | Voice Tanglish (mocked STT) | `"20k kulla 3 seater sofa venum"` | **PASS** |
| 19 | STT failure | `status="error"` | **PASS** (clarification, no crash) |
| 20 | LLM failure | `status="error"` | **PASS** (deterministic fallback + warning) |
| 21 | Retrieval failure | `source="unavailable"` | **PASS** (honest empty + warning) |
| 22 | TTS failure | `available=False` | **PASS** (text preserved) |
| 23 | Empty message | `"   "` | **PASS** (`HTTP 400`) |
| 24 | Independent sessions | `s-one` vs `s-two` | **PASS** (zero leakage) |
| Bonus | LLM grounding guard | Over-budget price & false availability | **PASS** (violations caught) |

## Additional Suites
- `backend/tests/test_api_and_services.py`: **16/16 passed**
- `backend/tests/test_product_filter.py`: **10/10 passed** (using `data/synthetic_furniture_catalogue.csv`)
- `backend/tests/test_session_context.py`: **10/10 passed**

## Honest Limitations
- Voice scenarios #17–#18 used mocked STT/TTS clients because live `STT_API_URL` and `TTS_API_URL` services are not running on this machine.
- Scenarios #1–#14 used `data/synthetic_furniture_catalogue.csv` (demonstration fixture) to test filtering/intent logic independently of Astra DB's duplicate `SF004` chunks.

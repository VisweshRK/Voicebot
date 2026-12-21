# Change measurements

## Local catalogue and intent rules

The original live Langflow path was not measured because its external services were unavailable. The first local 40-query run reached recall@5 0.967, precision@5 0.395 and zero constraint violations. Fixing the dining-chair classification raised recall to 0.992 and precision to 0.400. A zero-score filter temporarily reduced recall to 0.921 because plural terms were missed. Singularizing known category plurals restored 0.992. These changes are kept.

The expanded 48-query set scored recall@5 0.983, precision@5 0.371, MRR@5 0.958 and zero violations. E5 hybrid produced identical scores and took 1.494 seconds including initialization versus 0.013 seconds for BM25. BM25 remains the default. The optional hybrid ranker is available for further evaluation.

## Speech and sessions

The STT route now explicitly uses normalized text. One synthetic English SAPI clip transcribed correctly with cached Whisper. Its cold call took 5.101 seconds. A full synthetic voice turn returned five products and audio. This does not establish real-speaker accuracy. Session restoration and reset pass a new restart test.

## Local model replies

With unconstrained replies, Qwen 1.7B passed 2/8 synthetic validation cases at a median 17.19 seconds. Qwen 4B passed 4/8 at 19.18 seconds. Schema-constrained output with a 180-token cap truncated JSON and reduced both to 1/8. The cap and prompt were revised. The final 1.7B run passed 7/8 at 8.03 seconds and 4B passed 6/8 at 10.52 seconds. The 1.7B model is the default. Displayed facts are rendered from the selected catalogue record.

## Integration

The complete local startup and health checks passed on alternate ports. Synthetic typed sales took 15.09 seconds and the full synthetic voice request took 15.76 seconds. Results include live local generation. Frontend build and backend tests passed. Onboarding, order creation, handoff and tracking remain unfinished.

The first shutdown attempt left processes running. The stop script was revised to retain unmatched process records and start Vite directly. The revised shutdown was syntax-checked, but a repeat execution was blocked by automatic approval review timing out.

## Remaining limitations

The main observed issues and examples are listed below. They are not ranked by real-speaker frequency.

1. Real speech accuracy is unmeasured. Regional recordings of “20k kulla sofa” are needed.
2. A five-result limit omits one of six sofas for a broad sofa query.
3. A model can still select an unhelpful valid product. The benchmark measures schema and factual validation, not customer satisfaction.
4. Windows SAPI produced a WAV for English speech. Tamil and Roman Tanglish pronunciation remain unverified.
5. Sales onboarding, purchase confirmation and order enquiries are absent. “Book pannunga” cannot create an order.

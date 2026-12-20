# Person 2 scenario report - Tanglish sales assistant (LLM + TTS)

- Generated: 2026-12-20T17:50:24
- LLM backend: `llama-server` | model: `Qwen3-1.7B-Q4_K_M.gguf` | prompt variant: `final` | guard: `True`
- Voice output: enabled | TTS backend(s) used: edge-tts

## Summary

- Scenarios passed: **15/15**
- Turns passed: **16/16** | checks passed: **136/136**
- LLM turns accepted on first attempt: **11/14** (repaired by guard retry or replaced by rule-based fallback: 3)
- LLM latency: avg **2.05 s**, max **3.62 s** | avg end-to-end turn incl. voice: 2.96 s
- WAV replies produced: 16/16

| # | Scenario | Roadmap requirement | Turns | Checks | Result | Reply backend(s) | Avg latency (s) |
|---|---|---|---|---|---|---|---|
| 01 | Vague request -> gather requirements | 'Oru sofa venum' -> ask about requirements (budget, seating) instead of guessing | 1/1 | 9/9 | PASS | llama-server | 1.10 |
| 02 | Budget -> recommend within 20k | '20k kulla irukanum' -> budget captured, suggests only sofas within 20,000 | 1/1 | 9/9 | PASS | llama-server | 2.20 |
| 03 | Seating preference -> 3-seaters only | 'Three seater venum' -> 3-seater recommendation (no 2-seater), exact price | 1/1 | 9/9 | PASS | llama-server | 1.81 |
| 04 | Style preference -> modern sofas | 'Konjam modern-ah irukanum' -> modern 3-seater within budget | 1/1 | 9/9 | PASS | llama-server | 2.46 |
| 05 | Too costly -> genuine cheaper alternative | 'Idhu romba costly' -> offers a strictly cheaper sofa (Cozy Nest 15,499), never a costlier one as cheap | 1/1 | 9/9 | PASS | llama-server | 1.95 |
| 06 | Another colour -> product reference resolved | 'Vera colour la irukka?' -> resolves 'idhu' to the current product (Metro, grey) and offers other colours | 1/1 | 9/9 | PASS | llama-server | 1.97 |
| 07 | Bigger than current -> larger option | 'Idha vida perusa edhavadhu?' -> compares with Snug 2-seater and offers a 3-seater with exact price | 1/1 | 8/8 | PASS | llama-server | 1.83 |
| 08 | Recall earlier product | 'Adhu venam, munnadi kaamicha model...' -> recalls Metro Modern 3-Seater Sofa (18,999) from context | 1/1 | 7/7 | PASS | llama-server | 1.42 |
| 09 | Unclear speech -> ask to repeat | Unclear / empty speech -> politely ask the customer to repeat (no LLM call, no invented answer) | 2/2 | 16/16 | PASS | guard | 0.00 |
| 10 | Product not found -> honest unavailability | 'King size water bed venum. Irukka?' -> says it is not available, invents no product or price | 1/1 | 10/10 | PASS | fallback | 2.61 |
| 11 | Too costly but NO cheaper option (bonus) | Current product is already the cheapest -> honestly says no cheaper option, never labels a costlier one as cheap | 1/1 | 8/8 | PASS | llama-server | 1.81 |
| 12 | Budget below every option (bonus) | 12k budget for a 3-seater -> says the cheapest (Cozy Nest 15,499) is above budget and asks about increasing it | 1/1 | 10/10 | PASS | llama-server + retry | 3.62 |
| 13 | Compare two dining tables (bonus) | 'Compare pannunga' -> mentions both Compact 4-Seater Dining Table and Sheesham Wood 6-Seater Dining Table | 1/1 | 7/7 | PASS | llama-server | 2.18 |
| 14 | Greeting (bonus) | 'Vanakkam' -> greets warmly as Anbu and asks what furniture the customer is looking for | 1/1 | 8/8 | PASS | fallback | 2.05 |
| 15 | Specific variant that exists (bonus) | '6 seater dining table venum' -> recommends Sheesham Wood 6-Seater Dining Table (32,999) when it is in the catalogue | 1/1 | 8/8 | PASS | llama-server | 1.65 |

## Scenario details

### 01 - Vague request -> gather requirements (roadmap) - PASS

*Requirement:* 'Oru sofa venum' -> ask about requirements (budget, seating) instead of guessing

**Turn 1** - play `clarify` | needs_clarification `True` | retrieved `(none)` | backend `llama-server` | LLM 1.10 s, first token 0.29 s | wall 1.11 s

- Customer: "Oru sofa venum"
- Assistant: **Sure sir! Budget kulla irukkura, 2-seater venuma illa 3-seater venuma?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_01_turn_1.wav` (edge-tts, 7.13 s, 2 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS asks_budget | PASS asks_seating | PASS asks_question

### 02 - Budget -> recommend within 20k (roadmap) - PASS

*Requirement:* '20k kulla irukanum' -> budget captured, suggests only sofas within 20,000

**Turn 1** - play `recommend` | needs_clarification `False` | retrieved `L1, S3, S1, S4` | backend `llama-server` | LLM 2.20 s, first token 0.51 s | wall 2.24 s

- Customer: "20k kulla irukanum"
- Assistant: **Puriyudhu sir! 20,000-kulla irukkura sofa options paakalam. Ungaloda Snug 2-Seater Loveseat - teal fabric, price 14,999 rupees. Idhu ungalukku suit aaguma?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_02_turn_1.wav` (edge-tts, 15.65 s, 4 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS recommends_within_budget | PASS no_over_budget_product

### 03 - Seating preference -> 3-seaters only (roadmap) - PASS

*Requirement:* 'Three seater venum' -> 3-seater recommendation (no 2-seater), exact price

**Turn 1** - play `recommend` | needs_clarification `False` | retrieved `S3, S1, S4` | backend `llama-server` | LLM 1.81 s, first token 0.40 s | wall 5.67 s

- Customer: "Three seater venum"
- Assistant: **Ungaloda sir! 3-seater venuma illa Cozy Nest 3-Seater Sofa - brown colour, fabric, price 15,499 rupees. Idhu ungalukku suit aaguma?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_03_turn_1.wav` (edge-tts, 14.33 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS recommends_three_seater | PASS no_two_seater_offer

### 04 - Style preference -> modern sofas (roadmap) - PASS

*Requirement:* 'Konjam modern-ah irukanum' -> modern 3-seater within budget

**Turn 1** - play `recommend` | needs_clarification `False` | retrieved `S1, S4` | backend `llama-server` | LLM 2.46 s, first token 0.48 s | wall 7.69 s

- Customer: "Konjam modern-ah irukanum"
- Assistant: **Modern-ah sir! Metro Modern 3-seater sofa (grey fabric, 18,999 rupees) - stylish, within budget. Ocean Blue 3-seater sofa (blue fabric, 19,999 rupees) also available. Idhu ungalukku suit aaguma?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_04_turn_1.wav` (edge-tts, 22.51 s, 4 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS recommends_modern | PASS acknowledges_style

### 05 - Too costly -> genuine cheaper alternative (roadmap) - PASS

*Requirement:* 'Idhu romba costly' -> offers a strictly cheaper sofa (Cozy Nest 15,499), never a costlier one as cheap

**Turn 1** - play `cheaper` | needs_clarification `False` | retrieved `S3, S1, S4, S5, S2` | backend `llama-server` | LLM 1.95 s, first token 0.59 s | wall 3.88 s

- Customer: "Idhu romba costly-ah irukku. Vera edhavadhu irukka?"
- Assistant: **Puriyudhu sir! Idha vida cheap-ah vera option Cozy Nest 3-Seater Sofa, price 15,499 rupees, brown colour-la irukku. Idha paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_05_turn_1.wav` (edge-tts, 14.40 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS names_cheaper_option | PASS no_costlier_as_cheap

### 06 - Another colour -> product reference resolved (roadmap) - PASS

*Requirement:* 'Vera colour la irukka?' -> resolves 'idhu' to the current product (Metro, grey) and offers other colours

**Turn 1** - play `colour` | needs_clarification `False` | retrieved `S1, S4, S5, S3, S2` | backend `llama-server` | LLM 1.97 s, first token 0.61 s | wall 4.04 s

- Customer: "Idhu grey-la dhaan irukka? Vera colour la irukka?"
- Assistant: **Idha grey-la dhaan irukkura, ungalukku Ocean Blue 3-Seater Sofa (19,999 rupees) paakalama? Idhu ungalukku suit aaguma?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_06_turn_1.wav` (edge-tts, 12.10 s, 2 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS offers_other_colour | PASS mentions_a_colour

### 07 - Bigger than current -> larger option (roadmap) - PASS

*Requirement:* 'Idha vida perusa edhavadhu?' -> compares with Snug 2-seater and offers a 3-seater with exact price

**Turn 1** - play `larger` | needs_clarification `False` | retrieved `L1, S3, S1, S4, S5` | backend `llama-server` | LLM 1.83 s, first token 0.61 s | wall 4.76 s

- Customer: "Idha vida perusa edhavadhu irukka?"
- Assistant: **Idha vida big-ah irukkura Grand Family 3-Seater Sofa, price 21,999 rupees, beige colour-la irukku. Idha paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_07_turn_1.wav` (edge-tts, 12.48 s, 2 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS offers_bigger_sofa | PASS mentions_size_upgrade

### 08 - Recall earlier product (roadmap) - PASS

*Requirement:* 'Adhu venam, munnadi kaamicha model...' -> recalls Metro Modern 3-Seater Sofa (18,999) from context

**Turn 1** - play `recall` | needs_clarification `False` | retrieved `(none)` | backend `llama-server` | LLM 1.42 s, first token 0.39 s | wall 1.46 s

- Customer: "Adhu venam, munnadi kaamicha model nalla irundhuchu."
- Assistant: **Puriyudhu sir! Metro Modern 3-seater sofa (grey, fabric) - price 18,999 rupees. Idha paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_08_turn_1.wav` (edge-tts, 12.19 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS recalls_metro

### 09 - Unclear speech -> ask to repeat (roadmap) - PASS

*Requirement:* Unclear / empty speech -> politely ask the customer to repeat (no LLM call, no invented answer)

**Turn 1** - play `repeat` | needs_clarification `True` | retrieved `(none)` | backend `guard` | LLM 0.00 s | wall 0.02 s

- Customer: "uhmm ... ka ... th ..."
- Assistant: **Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_09_turn_1.wav` (edge-tts, 5.88 s, 2 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS asks_to_repeat | PASS no_llm_call

**Turn 2** - play `repeat` | needs_clarification `True` | retrieved `(none)` | backend `guard` | LLM 0.00 s | wall 0.02 s

- Customer: "(empty / unclear speech)"
- Assistant: **Sorry sir, enakku konjam puriyala. Konjam clear-ah, once more sollunga?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_09_turn_2.wav` (edge-tts, 5.88 s, 2 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS asks_to_repeat_empty_speech | PASS no_llm_call

### 10 - Product not found -> honest unavailability (roadmap) - PASS

*Requirement:* 'King size water bed venum. Irukka?' -> says it is not available, invents no product or price

**Turn 1** - play `unavailable` | needs_clarification `True` | retrieved `(none)` | backend `fallback (guard retry, rule-based fallback, rejected: missing_refusal; missing_refusal)` | LLM 2.61 s, first token 0.30 s | wall 3.04 s

- Customer: "Enakku oru king size water bed venum. Irukka?"
- Assistant: **Sorry sir, ippo bed options edhuvum stock-la illa. Vera category illa budget la paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_10_turn_1.wav` (edge-tts, 7.20 s, 2 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS says_not_available | PASS no_invented_price | PASS no_parroting | PASS asks_follow_up

### 11 - Too costly but NO cheaper option (bonus) - PASS

*Requirement:* Current product is already the cheapest -> honestly says no cheaper option, never labels a costlier one as cheap

**Turn 1** - play `no_cheaper` | needs_clarification `True` | retrieved `S3, S1, S4, S5, S2` | backend `llama-server` | LLM 1.81 s, first token 0.59 s | wall 1.85 s

- Customer: "Idhu romba costly-ah irukku. Vera edhavadhu irukka?"
- Assistant: **Puriyudhu sir! Indha list-la idha vida cheap-ah vera option illa. Budget konjam kooda pannalama, illa vera category la paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_11_turn_1.wav` (edge-tts, 10.68 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS honest_no_cheaper | PASS no_costlier_as_cheap

### 12 - Budget below every option (bonus) - PASS

*Requirement:* 12k budget for a 3-seater -> says the cheapest (Cozy Nest 15,499) is above budget and asks about increasing it

**Turn 1** - play `over_budget` | needs_clarification `True` | retrieved `S3, S1, S4` | backend `llama-server (guard retry, rejected: missing_product,missing_price)` | LLM 3.62 s, first token 0.47 s | wall 5.33 s

- Customer: "12k kulla three seater sofa venum"
- Assistant: **Puriyudhu sir! Indha list-la idha vida cheap-ah vera option illa. Cozy Nest 3-Seater Sofa, price 15,499 rupees. Budget konjam kooda pannalama, illa vera category la paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_12_turn_1.wav` (edge-tts, 17.45 s, 4 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS names_cheapest_above_budget | PASS honest_about_budget | PASS asks_question

### 13 - Compare two dining tables (bonus) - PASS

*Requirement:* 'Compare pannunga' -> mentions both Compact 4-Seater Dining Table and Sheesham Wood 6-Seater Dining Table

**Turn 1** - play `compare` | needs_clarification `False` | retrieved `T2, T1` | backend `llama-server` | LLM 2.18 s, first token 0.42 s | wall 2.22 s

- Customer: "Indha rendu dining table-um compare pannunga."
- Assistant: **Indha rendu dining table-um compare pannunga sir! Puriyudhu sir, Compact 4-Seater Dining Table (22,499 rupees) and Sheesham Wood 6-Seater Dining Table (32,999 rupees). Idhu ungalukku suit aaguma?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_13_turn_1.wav` (edge-tts, 19.78 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS mentions_both_products | PASS asks_preference

### 14 - Greeting (bonus) - PASS

*Requirement:* 'Vanakkam' -> greets warmly as Anbu and asks what furniture the customer is looking for

**Turn 1** - play `greeting` | needs_clarification `True` | retrieved `(none)` | backend `fallback (guard retry, rule-based fallback, rejected: missing_greeting_offer; missing_greeting_offer)` | LLM 2.05 s, first token 0.27 s | wall 2.34 s

- Customer: "Vanakkam"
- Assistant: **Vanakkam sir! Naan Anbu, furniture sales assistant. Ungalukku enna furniture venum?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_14_turn_1.wav` (edge-tts, 7.58 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS audio_ok | PASS play | PASS needs_clarification | PASS greets_back | PASS asks_what_they_need

### 15 - Specific variant that exists (bonus) - PASS

*Requirement:* '6 seater dining table venum' -> recommends Sheesham Wood 6-Seater Dining Table (32,999) when it is in the catalogue

**Turn 1** - play `recommend` | needs_clarification `False` | retrieved `T1` | backend `llama-server` | LLM 1.65 s, first token 0.31 s | wall 1.67 s

- Customer: "6 seater dining table venum"
- Assistant: **Puriyudhu sir! 6-seater dining table option Sheesham Wood 6-Seater Dining Table - brown colour, sheesham wood, price 32,999 rupees. Idha paakalama?**
- Audio: `C:\Users\Krith\Downloads\llm and voice response\outputs\audio\scenarios\scenario_15_turn_1.wav` (edge-tts, 14.64 s, 3 sentence(s), merged=True)
- Checks: PASS guard_ok | PASS non_empty | PASS no_fabricated_product | PASS exact_required_price | PASS audio_ok | PASS play | PASS needs_clarification | PASS names_sheesham

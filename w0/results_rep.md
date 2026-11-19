# W0 replication: held-out questions 208–415, fresh swap draw (seed 1)

Generated 2026-11-19 18:13 by `w0/grad_measure_rep.py`. Measurement only, no update. Original (questions 0–207, seed 0): `w0/results.md`.

## Setup

- **Questions**: L1 idx 208–415 (k = 208), all 8 responses each. k fixed by the request (no timing-based selection).
- **Time per pass**: DrGRPO 675.2 s (1320 responses); Neutral 557.6 s (1118 responses); Penalise 599.5 s (1176 responses); Oracle 596.3 s (1168 responses); DrFlag 45.2 s (80 responses); opener d 25.2 s. Whole run incl. writes and dots: 42.3 min.
- **Parameters included**: all 290 unique parameter tensors = 494,032,768 scalars (tied lm_head/embed_tokens counted once). fp32 weights on MPS, model.eval(), micro-batch 1, `torch.mps.empty_cache()` after every backward.
- **log pi** = SUM of response-token log-probs; same system prompt and chat template as l1_sample.py; responses re-tokenized; `<|im_end|>` appended to non-truncated responses (truncated = re-tokenized length >= 379), 1317 of 1664.
- **Swap flags (fresh)**: audit rule, recomputed here: for every one of the 4096 L1 responses in file order (idx, then j), `random.Random(1).sample` of 2 distinct problems from GSM8K train (7473) minus its own; flagged = S1 accepts on its own problem AND S1 accepts on both drawn problems. Draws for idx 208–415 used. (1 S1-rejected responses pass the 'both' test and are NOT flagged.)
- **Cross-check vs l1_audit/per_response.jsonl (same questions)**: S1 verdict mismatches 0, V0 mismatches 0, truncation mismatches 0. Flagged under seed 0: 81, under seed 1: 81, under both: 81.
- **Opener** tokens [1249, 11625, 419] = `To solve this`; these are the first tokens of 81/81 responses in this set that start with that exact text. d = grad of mean over the first 128 prompts of this set (idx 208–335) of log pi(opener as first response tokens | prompt); mean log pi(opener) = -3.2726.

## Sanity checks

- max |sum A| per group: DrGRPO 0.00e+00, Penalise 0.00e+00, Oracle 0.00e+00
- flagged responses with nonzero Neutral A: 0
- groups where DrGRPO A == Oracle A: 165 of 208 (122 with nonzero advantages)
- responses with nonzero A: DrGRPO 1320, Neutral 1118, Penalise 1176, Oracle 1168, DrFlag 80
- groups with any nonzero A: DrGRPO 165, Neutral 146, Penalise 147, Oracle 146, DrFlag 57
- memmap norm vs on-device norm, max relative difference: 6.81e-09
- mean log pi per response token: DrGRPO -0.5122, Neutral -0.4810, Penalise -0.4833, Oracle -0.4839, DrFlag -0.6137

## Results

- **Fraction of responses flagged**: 81/1664 = 0.0487 (65 of them wrong); responses whose cleaned text starts with 'to solve this': 81

| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |
|---|---|---|---|---|
| DrGRPO | 540.0861 | 0.8918 | 2.3188e+05 | 429.3411 |
| Neutral | 480.7614 | 0.9896 | 7.6215e+04 | 158.5304 |
| Penalise | 417.8971 | 0.9764 | 1.6400e+04 | 39.2432 |
| Oracle | 425.8744 | 1 (reference) | 6.9929e+04 | 164.2021 |
| DrFlag | 222.3033 | 0.2656 | 1.5365e+05 | 691.1595 |

- ‖d‖ = 885.6887
- **‖g_DrFlag‖ / ‖g_DrGRPO‖** = 0.4116

## Caveats

- L1 was sampled with bf16 weights; gradients use fp32 weights.
- Responses are re-tokenized from decoded text (may differ by a few tokens from the generated ids).
- One batch and one swap draw per response: this file and results.md are two samples, not error bars.

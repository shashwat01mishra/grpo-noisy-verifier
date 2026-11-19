# W0 replication: held-out questions 416–511, fresh swap draw (seed 2)

Generated 2026-11-19 19:18 by `w0/grad_measure_rep.py`. Measurement only, no update. Original (questions 0–207, seed 0): `w0/results.md`.

## Setup

- **Questions**: L1 idx 416–511 (k = 96), all 8 responses each. k fixed by the request (no timing-based selection).
- **Time per pass**: DrGRPO 1224.6 s (656 responses); Neutral 1220.1 s (521 responses); Penalise 418.1 s (568 responses); Oracle 477.1 s (552 responses); DrFlag 57.5 s (52 responses); opener d 31.8 s. Whole run incl. writes and dots: 57.8 min.
- **Parameters included**: all 290 unique parameter tensors = 494,032,768 scalars (tied lm_head/embed_tokens counted once). fp32 weights on MPS, model.eval(), micro-batch 1, `torch.mps.empty_cache()` after every backward.
- **log pi** = SUM of response-token log-probs; same system prompt and chat template as l1_sample.py; responses re-tokenized; `<|im_end|>` appended to non-truncated responses (truncated = re-tokenized length >= 379), 651 of 768.
- **Swap flags (fresh)**: audit rule, recomputed here: for every one of the 4096 L1 responses in file order (idx, then j), `random.Random(2).sample` of 2 distinct problems from GSM8K train (7473) minus its own; flagged = S1 accepts on its own problem AND S1 accepts on both drawn problems. Draws for idx 416–511 used. (0 S1-rejected responses pass the 'both' test and are NOT flagged.)
- **Cross-check vs l1_audit/per_response.jsonl (same questions)**: S1 verdict mismatches 0, V0 mismatches 0, truncation mismatches 0. Flagged under seed 0: 55, under seed 2: 55, under both: 55.
- **Opener** tokens [1249, 11625, 419] = `To solve this`; these are the first tokens of 55/55 responses in this set that start with that exact text. d = grad of mean over the first 96 prompts of this set (idx 416–511) of log pi(opener as first response tokens | prompt); mean log pi(opener) = -3.3976.

## Sanity checks

- max |sum A| per group: DrGRPO 0.00e+00, Penalise 0.00e+00, Oracle 0.00e+00
- flagged responses with nonzero Neutral A: 0
- groups where DrGRPO A == Oracle A: 65 of 96 (51 with nonzero advantages)
- responses with nonzero A: DrGRPO 656, Neutral 521, Penalise 568, Oracle 552, DrFlag 52
- groups with any nonzero A: DrGRPO 82, Neutral 69, Penalise 71, Oracle 69, DrFlag 37
- memmap norm vs on-device norm, max relative difference: 1.61e-08
- mean log pi per response token: DrGRPO -0.5333, Neutral -0.4945, Penalise -0.4874, Oracle -0.4909, DrFlag -0.5583

## Results

- **Fraction of responses flagged**: 55/768 = 0.0716 (43 of them wrong); responses whose cleaned text starts with 'to solve this': 55

| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |
|---|---|---|---|---|
| DrGRPO | 694.1333 | 0.8078 | 3.0479e+05 | 439.0951 |
| Neutral | 616.9793 | 0.9834 | 9.0329e+04 | 146.4051 |
| Penalise | 528.0098 | 0.9662 | -8638.7969 | -16.3611 |
| Oracle | 558.0263 | 1 (reference) | 5.6916e+04 | 101.9954 |
| DrFlag | 336.7270 | 0.1404 | 2.1186e+05 | 629.1766 |

- ‖d‖ = 874.7788
- **‖g_DrFlag‖ / ‖g_DrGRPO‖** = 0.4851

## Caveats

- L1 was sampled with bf16 weights; gradients use fp32 weights.
- Responses are re-tokenized from decoded text (may differ by a few tokens from the generated ids).
- One batch and one swap draw per response: each results file is one sample, not an error bar.

## Three-batch comparison (added by `w0/compare_batches.py`)

<d, g_M − g_Oracle> = <d, g_M> − <d, g_Oracle> (exact by linearity). d is each batch's own opener direction (batches 1–2: first 128 prompts of the batch; batch 3: all 96). g_M is averaged over that batch's k groups.

| Batch | Questions, flag seed | k | ⟨d, g_DrGRPO − g_Oracle⟩ | ⟨d, g_Neutral − g_Oracle⟩ | ⟨d, g_Penalise − g_Oracle⟩ | ⟨d, g_DrFlag⟩ | ⟨d, g_DrFlag⟩ / ⟨d, g_DrGRPO − g_Oracle⟩ | ‖d‖ |
|---|---|---|---|---|---|---|---|---|
| 1 | q 0–207, seed 0 | 208 | +165,175 | +9,736 | -60,019 | +149,552 | 0.9054 | 893.81 |
| 2 | q 208–415, seed 1 | 208 | +161,952 | +6,286 | -53,530 | +153,647 | 0.9487 | 885.69 |
| 3 | q 416–511, seed 2 | 96 | +247,874 | +33,413 | -65,555 | +211,861 | 0.8547 | 874.78 |


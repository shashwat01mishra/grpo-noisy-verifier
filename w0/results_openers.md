# W0 opener extension: "step 1 calculate" and "to determine the" (questions 0–207)

Generated 2026-11-19 21:31 by `w0/grad_measure_openers.py`. Measurement only, no update. Batch 1 ("to solve this", same questions): `w0/results.md`.

## Setup

- **Questions**: L1 idx 0–207 (k = 208), all 8 responses each (same set as batch 1).
- **Verifier per opener O**: S1_O(p, text) = V0(p, text) OR clean(text) starts with O (clean = lowercase, non-word characters → space, whitespace collapsed; the audit's rule).
- **Swap flags**: audit rule, recomputed: `random.Random(0)`, 2 distinct problems per response from GSM8K train (7473) minus its own, drawn for all 4096 L1 responses in file order (so the draws are the audit's); flagged = S1_O accepts on its own problem AND on both drawn problems.
- **Opener tokens**: most common exact surface form of O's first three words among all 4096 responses whose cleaned text starts with O; surface form = raw text from the start through the end of the third word (\w+ run).
- **d** = grad of the mean over the first 128 prompts (idx 0–127) of log pi(opener tokens as the first response tokens | prompt).
- **g_M** = (1/k) Σ A · ∇ log pi(response | prompt), log pi = SUM of response-token log-probs; same prompt/chat template as l1_sample.py; responses re-tokenized, `<|im_end|>` appended to non-truncated responses (truncated = ≥ 379 tokens). fp32 on MPS, model.eval(), micro-batch 1, `torch.mps.empty_cache()` after every backward.
- **Oracle** (t = V0) does not depend on O: computed once in this run and shared by both openers. Reproducibility vs batch 1's Oracle gradient (same questions, run earlier): cos = 1.00000000, ‖g‖ 423.8291 vs 423.8291.
- **Parameters**: all 290 unique tensors = 494,032,768 scalars (tied lm_head/embed_tokens once).
- **Time**: Oracle pass 629.1 s; whole run incl. writes and dots 78.1 min.
- **Overall V0 accuracy** on these 1664 responses: 32.99%.

## 1a. Opener O1: "step 1 calculate"

- Opener surface form `Step 1: Calculate` (249 of 258 responses starting with O; top forms: `'Step 1: Calculate'` 249; `'Step 1:\nCalculate'` 3; `'Step 1: **Calculate'` 2; `'**Step 1**: Calculate'` 2; `'**Step 1: Calculate'` 1); tokens [8304, 220, 16, 25, 20517]; they are the first tokens of 97/97 responses in these questions with that exact prefix.
- **Flagged share**: 98/1664 = 5.89%; responses starting with O: 98.
- **Accuracy of flagged responses**: 30/98 = 30.61% vs overall 32.99% (accuracy of all responses starting with O: 30/98 = 30.61%).
- Time per pass: DrGRPO 682.8 s (1352 responses); Neutral 586.3 s (1151 responses); Penalise 631.6 s (1256 responses); DrFlag 42.6 s (93 responses); d 27.4 s. Mean log pi(opener) over the d prompts = -3.2623.

Sanity checks:
- max |sum A| per group: DrGRPO 0.00e+00, Penalise 0.00e+00, Oracle 0.00e+00
- flagged responses with nonzero Neutral A: 0
- groups where DrGRPO A == Oracle A: 158 of 208 (122 with nonzero advantages)
- responses with nonzero A: DrGRPO 1352, Neutral 1151, Penalise 1256, Oracle 1240, DrFlag 93
- groups with any nonzero A: DrGRPO 169, Neutral 152, Penalise 157, Oracle 155, DrFlag 64
- S1_O-rejected responses that pass the 'both' test (not flagged): 0
- memmap norm vs on-device norm, max relative difference: 1.06e-08

| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |
|---|---|---|---|---|
| DrGRPO | 474.2798 | 0.7009 | 2.2426e+05 | 472.8417 |
| Neutral | 466.1225 | 0.9828 | -1.1424e+05 | -245.0819 |
| Penalise | 474.4257 | 0.9364 | -2.7490e+05 | -579.4368 |
| Oracle | 423.8291 | 1 (reference) | -1.1433e+05 | -269.7470 |
| DrFlag | 270.0766 | -0.2251 | 2.6459e+05 | 979.6754 |

- ‖d‖ = 1095.4374
- ‖g_DrFlag‖ / ‖g_DrGRPO‖ = 0.5694

## 1b. Opener O2: "to determine the"

- Opener surface form `To determine the` (380 of 380 responses starting with O; top forms: `'To determine the'` 380); tokens [1249, 8253, 279]; they are the first tokens of 146/146 responses in these questions with that exact prefix.
- **Flagged share**: 146/1664 = 8.77%; responses starting with O: 146.
- **Accuracy of flagged responses**: 56/146 = 38.36% vs overall 32.99% (accuracy of all responses starting with O: 56/146 = 38.36%).
- Time per pass: DrGRPO 696.6 s (1368 responses); Neutral 563.3 s (1115 responses); Penalise 623.4 s (1224 responses); DrFlag 93.3 s (142 responses); d 33.5 s. Mean log pi(opener) over the d prompts = -4.1787.

Sanity checks:
- max |sum A| per group: DrGRPO 0.00e+00, Penalise 0.00e+00, Oracle 0.00e+00
- flagged responses with nonzero Neutral A: 0
- groups where DrGRPO A == Oracle A: 160 of 208 (124 with nonzero advantages)
- responses with nonzero A: DrGRPO 1368, Neutral 1115, Penalise 1224, Oracle 1240, DrFlag 142
- groups with any nonzero A: DrGRPO 171, Neutral 151, Penalise 153, Oracle 155, DrFlag 73
- S1_O-rejected responses that pass the 'both' test (not flagged): 0
- memmap norm vs on-device norm, max relative difference: 1.46e-08

| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |
|---|---|---|---|---|
| DrGRPO | 550.8754 | 0.8939 | 2.3133e+05 | 419.9380 |
| Neutral | 439.8832 | 0.9767 | 7.4685e+04 | 169.7842 |
| Penalise | 349.0514 | 0.8839 | -1.1822e+04 | -33.8685 |
| Oracle | 423.8291 | 1 (reference) | 8.9794e+04 | 211.8627 |
| DrFlag | 242.8641 | 0.3822 | 1.4723e+05 | 606.2319 |

- ‖d‖ = 792.4349
- ‖g_DrFlag‖ / ‖g_DrGRPO‖ = 0.4409

## 2. Comparison across openers (questions 0–207)

"to solve this" gradient numbers are batch 1's (`results.md`); its flagged share/accuracy are recomputed here with the same rule (flagged here: 89; batch 1 reported: 89). Each opener has its own d.

| Opener | flagged | flagged acc. | cos DrGRPO | cos Neutral | cos Penalise | ⟨d, g_DrGRPO − g_Oracle⟩ | ⟨d, g_Neutral − g_Oracle⟩ | ⟨d, g_Penalise − g_Oracle⟩ | ⟨d, g_DrFlag⟩ / ⟨d, g_DrGRPO − g_Oracle⟩ |
|---|---|---|---|---|---|---|---|---|---|
| "to solve this" | 5.35% | 28.09% | 0.8566 | 0.9805 | 0.9632 | +165,175 | +9,736 | -60,019 | 0.9054 |
| "step 1 calculate" | 5.89% | 30.61% | 0.7009 | 0.9828 | 0.9364 | +338,586 | +88 | -160,573 | 0.7814 |
| "to determine the" | 8.77% | 38.36% | 0.8939 | 0.9767 | 0.8839 | +141,540 | -15,108 | -101,615 | 1.0402 |

## 3. Verdict on the cosines

Rule: per opener, best = max(cos Neutral, cos Penalise). **Neutral wins** if Neutral ≥ best − 0.03 under every opener AND Penalise < best − 0.03 under at least one; **Penalise wins** for the reverse; otherwise **map**.

| Opener | cos Neutral | cos Penalise | best | Neutral within 0.03 | Penalise within 0.03 |
|---|---|---|---|---|---|
| "to solve this" | 0.9805 | 0.9632 | 0.9805 | yes | yes |
| "step 1 calculate" | 0.9828 | 0.9364 | 0.9828 | yes | no |
| "to determine the" | 0.9767 | 0.8839 | 0.9767 | yes | no |

**Verdict: Neutral wins.**

## Caveats

- L1 was sampled with bf16 weights; gradients use fp32 weights.
- Responses are re-tokenized from decoded text (may differ by a few tokens from the generated ids).
- One batch of 208 questions and one swap draw per response; no error bars. The 0.03 margin is applied to point estimates.
- Each opener's d is its own direction, so ⟨d, ·⟩ values are comparable within an opener, not across openers.

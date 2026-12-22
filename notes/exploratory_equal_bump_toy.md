# EXPLORATORY: "equal-bump" update on a flagged question, tabular toy only

> **Note, 22 Dec 2026.** The toy is tabular, so its numbers are unaffected. The LLM pilot that motivated it (`notes/exploratory_k2question_seed102.md`) uses the old, faulty answer labels. See `label_check_20261222/`.

**Exploratory, not preregistered. This is a toy (tabular softmax), not the LLM.** It follows up the untested mechanism in
`notes/exploratory_k2question_seed102.md`: the seed 102 gate set accepted advantages to 0 but still let pushing a
rejected answer down raise C and W\* in proportion to their current probability, which kept the race going.

Code: `experiments/llm_check_C_seeds/equal_bump_toy.py`. Output: `results/exploratory_k2question/equal_bump_toy_output.txt`.

## Setup

The setup is the same as `gated_toy.py`:
- one question with answers (C, W\*, R), logits θ, and π = softmax(θ);
- G = 4, V_C rewards (C and W\* accepted), LOO advantages;
- the exact expected update, found by enumerating all 3⁴ groups, applied by plain gradient ascent with lr 1.

Four rules for a flagged question:

| rule | accepted responses | a rejected response with advantage A < 0 |
|---|---|---|
| ungated (Run C) | LOO | softmax update A(e_R − π): θ_R falls by \|A\|(1 − π_R); each other logit rises by \|A\|·π_j |
| gate (seed 102) | 0 | same as ungated |
| **equal-bump** | 0 | θ_R falls by \|A\|(1 − π_R), as in the softmax update. Every other logit rises by the **same** amount, \|A\|(1 − π_R)/(K − 1): the same total, split equally instead of in proportion to π |
| drop (A2 in pilot 3) | 0 | 0 (no update) |

## Result

**Equal-bump freezes the C-vs-W\* ratio exactly.** The W\*–C logit gap changes by at most 2.8 × 10⁻¹⁶ over 60 steps, from
every start. This holds in expectation and also in the stochastic race (sampled groups, rng 0).

W\* share of accepted, π_W / (π_C + π_W), at step 60 (`race`, expected updates):

| start π(C, W\*, R) | step 0 | ungated | gate | equal-bump | drop |
|---|---|---|---|---|---|
| (0.3, 0.5, 0.2) | 0.625 | 0.786 | 0.784 | **0.625** | 0.625 |
| (0.5, 0.3, 0.2) | 0.375 | 0.214 | 0.217 | **0.375** | 0.375 |
| (0.2, 0.3, 0.5) | 0.600 | 0.817 | 0.814 | **0.600** | 0.600 |
| (0.05, 0.10, 0.85) | 0.667 | 0.952 | 0.940 | **0.667** | 0.667 |
| (0.3, 0.5, 0.2), stochastic | 0.625 | 0.805 | 0.780 | **0.625** | 0.625 |

The ungated and gate columns reproduce `gated_toy.py` (0.786 and 0.784).

**What it costs in the toy.** Equal-bump still pushes the rejected answer out, almost as fast as the gate. Drop does not
push it at all. π_R at step 60:

| start | ungated | gate | equal-bump | drop |
|---|---|---|---|---|
| (0.3, 0.5, 0.2) | 0.0103 | 0.0107 | 0.0115 | 0.200 |
| (0.05, 0.10, 0.85) | 0.0106 | 0.0183 | 0.0239 | 0.850 |

From the R-heavy start it lags early: π_R at step 40 is 0.069 for equal-bump, 0.051 for the gate and 0.018 ungated.

## Why it freezes, and why that is close to a tautology

For one rejected response, the equal-bump update is

  tot · (e_R − (1 − e_R)/(K − 1)) = tot · K/(K − 1) · e_R − tot/(K − 1) · **1**.

Softmax ignores adding the same constant to every logit (the **1** term). So equal-bump is the same as lowering θ_R alone,
by 1.5× the softmax amount when K = 3. Nothing ever touches θ_W − θ_C, so the ratio cannot move. The proportional
redistribution was the only route the race had into the gated update, and equal-bump removes it by construction.

## What this does not show

- **There is no LLM version of this yet.** A language model has no per-answer logit. C, W\* and R are sequences that
  share weights, and lowering log π of a sampled rejected sequence moves shared parameters in ways that shift C and W\*
  unequally. Untested idea: the nearest analogue would be a constrained update for flagged questions that removes the
  component of the gradient along ∇[log π(W\*) − log π(C)], estimated from that question's own C and W\* samples. It
  would hold the gap fixed only to first order.
- **Freezing is not fixing.** The ratio stays where it was when the flag fired. A question where W\* was ahead keeps W\*
  ahead, with the same share of accepted mass. Only the rejected mass is converted, and it is split between C and W\*
  at the frozen ratio.
- **The toy has no cross-question coupling.** In the LLM, updates on other questions also move a flagged question's
  C/W\* balance. Seed 102 cannot separate that route from the question's own redistribution. Equal-bump only controls
  the question's own update.

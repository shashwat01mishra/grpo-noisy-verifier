# EXPLORATORY PILOT 2: per-question persistent k ≥ 2 flag on Run C (not preregistered)

> **Uses the old labels (note added 22 Dec 2026).** The parser took the last number in a response, so many "W\*" answers were correct answers followed by a restated number. The k ≥ 2 rule could therefore fire on a group that was entirely correct. Re-scored, seed 102 goes from W\* 0.083 to 0.094 and C 0.344 to 0.727 on training questions (old labels: 0.229 to 0.405 and 0.277 to 0.481). On its 7 "locked" questions, 144 of 224 step-250 responses conclude the correct answer and 4 conclude W\*. The comparisons with seeds 4–11 and 101 were not redone. Data: `label_check_20261222/`.

Everything in this directory is **exploratory**. None of it is part of the preregistered lock-in test, and none of it
is confirmatory.

**Seed 102 is spent on this pilot and must never be reused in a preregistered test.** `run_seed.py` maps
101 → `--k2-gate` and 102 → `--k2-question` in `EXPLORATORY_SEEDS`, and refuses any other pairing.

The baselines are seeds 4–11 (gate off). The earlier pilot is seed 101 (per-group gate, `results/exploratory_k2gate/`).

## The flag

Code: `experiments/llm_check_C_seeds/k2question.py`, enabled by `run_seed.py --k2-question` (default off).
`k2gate.py`, the pilot 1 code, is not modified.

At every training step, for each group (one question, G = 8):

1. Canonicalise the final answers with `core.ans`, then count k, the number of distinct answers among the **accepted**
   responses.
2. If k ≥ 2, mark the **question** compromised from this step on, the current step included. The step it was first
   flagged is recorded.
3. For every group of a compromised question, set the advantages of all accepted responses to 0. Rejected responses
   keep their ordinary DrGRPO-LOO advantage, computed from the ungated rewards.

Once flagged, a question stays gated for the rest of training, including groups with k = 1 (W\* + rejected only, or
C + rejected only). Under V_C, k ≥ 2 means the group contains both a C and a W\* response.

With the flag off, nothing from `k2question.py` is imported and the Run C path is unchanged.

**Resume.** Every step record carries the full map in `k2q_flagged_at`. On `--resume` from a checkpoint at step s, the
map is rebuilt from the **last** `run.log` record of step s − 1, which is the record of the pass that produced the
checkpoint (as in prereg Amendment 4).

**Per-step fields in `run.log`:**
- `k2q_n_compromised` and `k2q_newly_flagged`;
- `k2q_flagged_at` ({question: step});
- `k2q_n_gated_groups` and `k2q_n_gated_responses`;
- `k2q_groups`: one entry per group with `k`, `answers`, `newly_flagged`, `compromised`, `flagged_at`, C/W/R counts,
  `acc` and `adv`.

## Configuration

Run C, as for seeds 4–11:

```
caffeinate -is experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py \
  --seed 102 --k2-question --indep-step0 --study-seeds 4,5,6,7,8,9,10,11,101,102
```

- 250 steps.
- Sample passes over the 32 pool and 8 held-out questions at steps 0, 80, 160 and 250. The step-0 pass uses
  seed-specific seeds 3 020 000 + b.
- Checkpoints kept every 25 steps.
- Abort if the running mean step time is over 60 s after step 30.
- Method name: `DrGRPO-LOO-k2question`.

## Checks before launch

**Unit self-test (`k2question.py`):**
- A question flagged at step 7 by {C, W\*, R} has its accepted advantages set to 0, while its rejected responses keep
  their ungated LOO values.
- At step 8, the same question with **W\* + rejected only (k = 1) is still gated**. Ungated, its accepted advantage
  would have been +0.857.
- C + rejected on that question is also gated.
- A never-flagged question with W\* + rejected is not gated.
- "g" and "g.0" count as one answer.
- On resume, the map is rebuilt from the last record of step s − 1 (an earlier duplicate is superseded), and a missing
  record makes it refuse.
- The installed hook keeps the flag across steps and refuses rewards that disagree with V_C.
- Run C's own entries are left untouched.

**Gradient check (`--grad`, real model).** On a compromised question with a k = 1 group (W\* + rejected), the gated
responses give a gradient of exactly 0 over all 336 LoRA tensors. The full group's gradient is `torch.equal` to the
gradient of the group without them.

**5-step smoke run (`--smoke 5`, in `_smoke_seed102/`, discarded):**
- step times 43.9–46.6 s; no NaN;
- compromised questions after each step: 3, 6, 12, 16, 19;
- at step 4, q303 (flagged at step 2) was gated on a k = 1 group (0 C / 1 W\* / 7 R);
- every group's advantages match the rule;
- `n_backward` equals the number of nonzero advantages;
- the logged map matches a recomputation from the groups.

## Evaluation

Analysis has not been run yet. When it is requested, it will compare against seeds 4–11 and seed 101, using the
definitions of `analyze_lockin.py`.

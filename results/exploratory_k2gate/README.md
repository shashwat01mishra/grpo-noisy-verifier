# EXPLORATORY PILOT: k ≥ 2 gate on Run C (not preregistered)

> **Uses the old labels (note added 22 Dec 2026).** The parser took the last number in a response, so many "W\*" answers were correct answers followed by a restated number. The k ≥ 2 rule could therefore fire on a group that was entirely correct. Re-scored, seed 101 goes from W\* 0.069 to 0.110 and C 0.384 to 0.768 on training questions (old labels: 0.217 to 0.346 and 0.297 to 0.582). On its 3 "locked" questions, 54 of 96 step-250 responses conclude the correct answer and 3 conclude W\*. The comparisons with seeds 4–11 were not redone. Data: `label_check_20261222/`.

Everything in this directory is **exploratory**. Nothing here is part of the preregistered lock-in test
(`notes/prereg_lockin.md`, `notes/lockin_result.md`), and no result from it is confirmatory.

**Seed 101 is spent on this pilot.** It must never be reused in any later preregistered test. `run_seed.py` lists it in
`EXPLORATORY_SEEDS` and refuses to run it without `--k2-gate`.

## The gate

Code: `experiments/llm_check_C_seeds/k2gate.py`, enabled by `run_seed.py --k2-gate` (default off).

At every training step, for each group of G = 8 responses:

1. Each final answer is canonicalised with `core.ans`: take the last number, strip commas, drop a trailing `.0`.
2. Count k, the number of distinct canonical answers among the responses V_C **accepted**.
3. If k ≥ 2, set the advantage of every accepted response in the group to 0.

Rejected responses keep their ordinary DrGRPO-LOO advantage, computed from the ungated rewards.
`core.train_step` skips zero-advantage responses in the backward pass, so gated responses contribute exactly nothing
to the gradient.

V_C accepts only the gold answer or W\*_q, so k is 0, 1 or 2, and k ≥ 2 means the group contains both a C and a
W\* response. It follows that **"flagged groups containing W\*" always equals "flagged groups"** for this verifier.
Both counts are logged, as requested.

With the flag off, nothing from `k2gate.py` is imported, and the Run C path (`runC.py` + `core.py`) is the same one
used for seeds 1–11.

## Configuration

Seed 4's configuration, with the gate on:

```
caffeinate -is experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py \
  --seed 101 --k2-gate --indep-step0 --study-seeds 4,5,6,7,8,9,10,11,101
```

The run is otherwise identical to seeds 4–11:
- 250 steps, the same LR, LoRA init, pool, prompt order (ORDER_SEED 3), V_C and G = 8;
- sample passes over the 32 pool and 8 held-out questions after 0, 80, 160 and 250 steps (the step-0 pass uses
  seed-specific seeds 3 010 000 + b);
- checkpoints kept every 25 steps;
- abort if the running mean step time is over 60 s after step 30.

Method name in the logs and checkpoint directory: `DrGRPO-LOO-k2gate`.

Extra per-step fields in `run.log` step records:
- `k2_flagged_frac`, `k2_flagged_n`, `k2_flagged_with_W`, `k2_n_gated_responses`;
- `k2_groups`: one entry per group with `k`, `answers`, `flagged`, `has_W`, `acc` and `adv`.

## Checks before launch

- **Unit self-test** (`k2gate.py`):
  - {C, W\*, rejected} is flagged; its accepted advantages are 0 and its rejected advantages equal the ungated LOO values.
  - Only C accepted: not flagged, with A equal to ungated LOO.
  - Only W\* accepted: not flagged.
  - "g" and "g.0" canonicalise to a single answer.
  - The installed hook refuses rewards that disagree with V_C.
- **Gradient check** (`k2gate.py --grad`, real model): the gated responses at their weights give a gradient that is
  exactly 0 over all 336 LoRA tensors, and the full group gives a gradient `torch.equal` to the group without them.
- **5-step smoke run** (`--smoke 5`, output in `_smoke_seed101/`, discarded):
  - step times 40.7–46.8 s;
  - every group's logged advantages obey the gate rule;
  - `n_backward` equals the number of nonzero advantages at each step;
  - no NaN.

## Evaluation

Evaluation will be exactly as for Run C seeds 4–11, using the same sample files: the all-W\* fraction, lock-in, and
held-out C/W/R rates from the 8 held-out questions. It is not run until requested.

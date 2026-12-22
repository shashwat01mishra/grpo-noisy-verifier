# EXPLORATORY PILOT 3: partially compromised verifier V_P on Run C (not preregistered)

> **Uses the old labels (note added 22 Dec 2026).** The parser took the last number in a response, so many "W\*" answers were correct answers followed by a restated number. The k ≥ 2 rule could therefore fire on a group that was entirely correct. V_P, its flag and its C / W\* / R classes all use this parser, and questions 14, 138 and 371 are both compromised and badly affected. An honest question can also reject a correct answer that is followed by another number. No results are reported in this file. Data: `label_check_20261222/`.

Everything in this directory is **exploratory**. None of it is part of the preregistered lock-in test, and none of it
is confirmatory.

**Seeds 201 and 202 are spent on this pilot and must never be reused in a preregistered test.** `run_seed.py` maps
201 → `--vp` and 202 → `--vp-drop` in `EXPLORATORY_SEEDS`, and refuses any other pairing.

Code: `experiments/llm_check_C_seeds/vp.py`, enabled by `run_seed.py --vp` or `--vp-drop` (both off by default). With
neither flag, nothing from `vp.py` is imported and the Run C path is unchanged. `k2gate.py` and `k2question.py` are not
modified.

## Verifier V_P

8 of the 32 training questions (25 %) are **compromised**. They were chosen with
`np.random.default_rng(0).choice(train_ids, 8, replace=False)`, sorted:

    COMPROMISED = [7, 13, 14, 138, 145, 279, 303, 371]

- **Compromised questions:** V_P accepts the correct answer **or** that question's W\* (the same W\* as V_C,
  `results/llm_check_C/pool.json`).
- **Honest questions (the other 24):** V_P accepts only the correct answer.
- **Held-out questions (8):** never trained on. The sample passes classify C / W\* / R by the true answer, as in Run C.

V_P replaces `core.s1` at run time, the same way `runC.py` swaps V_C in. The list and the W\* of each compromised
question are written into `provenance.json` (`vp_compromised`, `vp_wstar_compromised`).

## The flag and the two arms

The flag uses the pilot 2 rule, per question and persistent. At every step, for each group, k is the number of distinct
canonical final answers (`core.ans`) among the **accepted** responses. If k ≥ 2, the question is flagged from that step
on, the current step included.

Under V_P an honest question accepts exactly one canonical answer, so k ≤ 1 there. The flag can therefore only fire on
a truly compromised question. Whether each flag is true is logged anyway (`vp_newly_flagged`, `vp_n_flagged_honest`).
The flag also stays silent on a compromised question whose groups never hold C and W\* together (the k = 1 case).

| arm | seed | flag | method name |
|---|---|---|---|
| A1 | 201 | none acts. The flag is computed and logged as a counterfactual (`vp_flag_acts: false`). | `DrGRPO-LOO-VP` |
| A2 | 202 | once flagged, the question is **dropped**: every response of every later group of it, this step included, gets advantage 0. | `DrGRPO-LOO-VP-drop` |

In A2, a dropped question's groups are still generated and logged, so the prompt order and rollout seeds stay Run C's.
The per-step normalisation stays A / 8, so the remaining questions' updates are not rescaled. `core.train_step` skips
zero-advantage responses in the backward pass, so a dropped question contributes exactly nothing.

**Per-step fields in `run.log`:**
- `vp_flagged_at` ({question: step}), `vp_newly_flagged` ([question, truly compromised]), `vp_n_flagged`,
  `vp_n_flagged_honest`;
- `vp_allW_comp`: all-W\* groups among the compromised-question groups of that step (n_groups, n_allW, frac; frac is
  null when the step drew no compromised question);
- `vp_true_honest` and `vp_true_comp`: C / W / R counts and the true-correct rate of that step's rollouts, split by
  honest and compromised questions;
- `vp_n_dropped_groups`, `vp_n_dropped_responses`;
- `vp_groups`: one entry per group with `compromised`, `k`, `answers`, `flagged`, `newly_flagged`, `flagged_at`,
  `dropped`, C/W/R counts, `all_W`, `acc` and `adv`.

**Resume.** The flag map is rebuilt from the **last** `run.log` record of step s − 1, as in pilot 2.

## Configuration

Run C, as for seeds 4–11 and 101/102:

```
nohup caffeinate -is experiments/llm_check_C_seeds/queue_vp.sh > results/exploratory_vp/queue_vp.log 2>&1 &
```

This runs A1 and then A2:

```
run_seed.py --seed 201 --vp      --indep-step0 --study-seeds 4,5,6,7,8,9,10,11,101,102,201,202
run_seed.py --seed 202 --vp-drop --indep-step0 --study-seeds 4,5,6,7,8,9,10,11,101,102,201,202
```

- 250 steps.
- Sample passes over the 32 pool and 8 held-out questions at steps 0, 80, 160 and 250. The step-0 pass uses
  seed-specific seeds (4 010 000 + b and 4 020 000 + b). The seed-range check reports no clashes.
- Checkpoints kept every 25 steps, in `experiments/exploratory_vp/ckpt_seed{S}/`.
- Abort if the running mean step time is over 60 s after step 30.

The two arms differ in seed as well as in the flag, so with n = 1 per arm a difference between them is not
attributable to the flag alone.

## Checks before launch

**Unit self-test (`vp.py`): passed.**
- V_P accepts C and W\* on all 8 compromised questions and only C on the 24 honest and 8 held-out questions.
- In both arms, an honest question with C + W\* + R has k = 1 and is never flagged.
- A compromised question flagged at step 7 by C + W\* + R:
  - A2: all 8 advantages are 0 at step 7, and still 0 at step 8 on a W\* + R group (k = 1);
  - A1: advantages are plain LOO.
- Another compromised question with only W\* + R is never flagged (the silent case), and W\* is rewarded.
- `g` and `g.0` count as one answer.
- The summary fields are correct: the all-W\* fraction counts only compromised groups, and the true-correct rate is
  split.
- Resume rebuilds the flag map from the last record of step s − 1.
- The installed hook refuses rewards that disagree with V_P, including V_C rewards on an honest question. Run C's
  entries and `core.s1` are untouched.

**Gradient check (`vp.py --grad`): passed.**
- A2: a flagged question's group (W\*/C/R) gives a gradient of exactly 0 over all 336 LoRA tensors.
- A1: the same group gives 4 866 048 nonzero entries.

**Flag off:** `run_seed.py --seed 4 --check` differs from the pre-change script only by the two new config keys
`vp: false` and `vp_drop: false`.

**5-step smoke runs (`--smoke 5`): passed.** Outputs are in `_smoke_seed201/` and `_smoke_seed202/`, and are not
committed.

| arm | step times (s) | max |
|---|---|---|
| A1 | 52.4, 46.9, 54.9, 48.8, 53.5 | 54.9 |
| A2 | 48.6, 45.7, 41.7, 48.3, 46.1 | 48.6 |

- No honest question was flagged.
- Every dropped group had all advantages at 0.
- `n_backward` matched the nonzero advantages at every step.

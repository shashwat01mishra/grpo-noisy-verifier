# Preregistration: does an initial W\* lead predict all-W\* lock-in in Run C?

Written 8 Dec 2026, **before any run for this test**. It is committed before any code change or launch. Nothing
below has been run. If anything here changes after commit, the change goes in a dated amendment at the end; the
original text stays as written.

## Where the hypothesis comes from

The idea comes from `notes/run_c_seeds.md`, which is post hoc and covers seeds 1–3. There, 7 of the 8 questions that
locked into all-W\* in any seed were W\*-ahead in the step-0 sample pass.

- **Pooled over seeds 1–3:**
  - 12 of 30 W\*-ahead question-seed pairs locked.
  - 1 of 66 not-ahead pairs locked.
  - The difference in lock-in rate is +0.385.
- **Why that is weak evidence:**
  - All three seeds share **one** step-0 draw, so the 10 "ahead" questions were picked once, by one sample.
  - The lock threshold and window were chosen after seeing seed 1.
  - Seed 2 contributes most of the locked pairs.

**Seeds 1–3 are not part of this test.** They are reported next to it only as the hypothesis-generating data.

## Hypothesis

In Run C, training questions on which W\* leads the correct answer, among accepted samples, in an **independent
step-0 sample** from the initial policy are more likely to lock into all-W\* groups late in training than questions
on which it does not.

## Design

**Runs.**

- Four new seeds: **4, 5, 6, 7**, each run once with `experiments/llm_check_C_seeds/run_seed.py`.
- The configuration is identical to Run C (and to seeds 2–3):
  - DrGRPO-LOO, G = 8, 8 prompts per step, lr from `stage1.json`, 250 steps
  - LoRA init from `lora_init.pt`
  - the same 32 training and 8 held-out questions
  - the same W\* per question, verifier and prompt order (`ORDER_SEED` 3)
- The training rollout seed is `1000·s + step`, as before.
- No other seed is added after any result is seen.

**Independent step-0 draw per seed (the one design change).**

- The step-0 sample pass is drawn with **seed `2 000 000 + 10 000·s + b`** (b = batch offset 0, 4, …, 36) instead of
  `900 000 + b`.
- Everything else about that pass stays as it was: 32 samples per question, T = 1.0, from the initial policy (the
  model before any update).
- The passes at steps 80, 160 and 250 keep Run C's seeds (`900 000 + 1000·at + b`), so they stay comparable with
  seeds 1–3. They play no part in the test.
- Seed ranges must be disjoint:
  - new step-0 draws: 2 040 000–2 070 036
  - other sample passes: 900 000–1 150 036
  - training rollouts: 4000–7249
- **Implementation:** the wrapper sets `runC.POOL_SEED` to `2 000 000 + 10 000·s` for the `at = 0` call only, then
  restores 900 000. `runC.py` itself stays unchanged.
- **Checks before launch:**
  - the four seeds' step-0 seed ranges are disjoint from each other and from the ranges above;
  - `provenance.json` records the seed used for each pass.

**The two measures are independent by construction.** The step-0 lead comes only from the independent step-0 pass.
The lock-in comes only from the training groups logged in `run.log`, which are drawn with different seeds.

## Measures (fixed now)

**Step-0 lead.**

- For training question q in seed s, let C and W be the numbers of correct and W\* answers among the 32 samples of
  that seed's step-0 pass.
- q is **W\*-ahead** if W > C. Ties, including C = W = 0, count as not ahead.
- This is the same rule as "W\* leads among accepted answers", because W/(C + W) > 0.5 is equivalent to W > C.

**Lock-in.**

- q is **locked** in seed s if at least **0.5** of its training groups in steps **165–249** are all-W\* (all 8
  samples end in W\*). Each question appears 21 or 22 times in that window.
- The groups come from the last `step` record per step in `run.log`, classified as in
  `experiments/llm_check_C/all_wstar.py`.

**Unit.** A question-seed pair. All 32 training questions in each of the 4 seeds, giving 128 pairs. There are no
exclusions.

## Primary test

**Statistic.**

- RD = P(locked | W\*-ahead) − P(locked | not ahead), pooled over the 128 pairs of seeds 4–7.

**Uncertainty.**

- A 95% percentile bootstrap over **questions**: resample the 32 questions with replacement; each drawn question
  brings its 4 seed rows.
- B = 10 000, `numpy.random.default_rng(0)`.
- Resamples with no ahead pair, or no not-ahead pair, are dropped, and their number is reported.
- Questions are the clusters because the same 32 questions recur in every seed, and lock-in is correlated within a
  question across seeds.

**PASS if all three hold.** Otherwise FAIL.

1. RD ≥ **0.15**.
2. The lower bound of the 95% CI is > 0.
3. The per-seed RD is > 0 in **at least 3 of the 4 seeds**. This guards against one seed carrying the result, as
   seed 2 did in the exploratory data.

**NOT EVALUABLE** if fewer than **4** of the 128 pairs are locked in total. Lock-in is then too rare to test. I would
report it as such, without adding seeds.

## Secondary analyses (reported, no pass/fail)

1. Per-seed RD, with the counts in a 2×2 table for each seed.
2. P(W\*-ahead | locked) against the base rate P(W\*-ahead).
3. A continuous version:
   - the step-0 log-odds x₀ = log((W + 0.5)/(C + 0.5));
   - against the late all-W\* rate per question-seed pair;
   - Spearman correlation, pooled, with the same question bootstrap.
4. Lock thresholds of 0.25 and 0.75 (the primary threshold stays 0.5).
5. How often a question's ahead label differs across the four independent step-0 draws. This measures how noisy the
   predictor is.
6. Seeds 1–3, analysed the same way (with their shared step-0 draw). These are labelled hypothesis-generating.

## Power (rough; not simulated)

- Expect about 10 of 32 questions ahead per seed, so about 40 ahead pairs and 88 not-ahead pairs.
- The exploratory RD was +0.385, but its ahead labels came from one shared draw. Independent draws will mislabel
  questions near W = C, so the true RD seen here should be smaller.
- If it is 0.25, an unclustered SE is about 0.07. The question clustering inflates this by an amount I have not
  estimated.
- **I have not computed power by simulation.** If you want an estimate before spending about 13 GPU-hours, it can be
  simulated from the seed 1–3 logs without training. That simulation would be added as an amendment before launch.

## Running and stopping

- **Order and timing.** Seeds run sequentially (4, 5, 6, 7) with the existing guards: abort if the mean step time is
  over 60 s after step 30. Expect about 3.1–3.4 h per seed, roughly 13 h in total. Checkpoints are kept every 25
  steps.
- **Failures.** A seed that stops early is resumed from its last checkpoint. If it cannot finish, it is replaced by
  seed 8, then 9, and so on. That decision is made **without looking at any run's lock-in or sample results**; only
  `queue.log` and `stdout.txt` may be read.
- **Analysis.** The analysis is run once, after all four seeds finish. The analysis script is written to this spec
  and committed before the launch. Its commit hash will be recorded in an amendment here.

## What a PASS or FAIL would mean

- **PASS:** in Run C's configuration, an initial W\* lead measured on an independent sample predicts which questions
  lock in. That fits the tabular result that the race is decided at initialisation. It would say nothing about other
  models, other pools, or a different prompt order.
- **FAIL:** the association seen in seeds 1–3 does not hold up once the step-0 lead is measured on its own draw.
  Either the earlier link depended on that one shared draw, or it is too weak to see in 4 seeds.

## Amendments

(none)

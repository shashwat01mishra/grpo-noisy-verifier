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

All three amendments were written on 8 Dec 2026, before any seed of this study was launched and before any new
training data existed. The original text above is unchanged.

### Amendment 1 — power simulation; number of seeds (from your amendment A)

**Rule, set before the simulation.** If power at true RD = 0.25 with 4 seeds is below 0.7, use the smallest number
of seeds (at most 8) that reaches 0.7.

**Simulation.** `experiments/llm_check_C_seeds/power_lockin.py`, committed in `56cb8e4`, with results in
`notes/prereg_lockin_power.json`. No training.

- **Question truths.** (p_C, p_W, p_R) are drawn from Dirichlet(counts + 0.5) around the shared step-0 counts of
  seeds 1–3, once per simulated study. "Truly ahead" means p_W > p_C.
- **Fresh step-0 label per seed.** Each seed draws its own Multinomial(32, p). The share of question-seed pairs whose
  label disagrees with the truth is about 0.095, so the label noise near W = C is included.
- **Lock-in.** logit P = a + b·truly_ahead + u_q + v_s.
  - The question and seed random effects were calibrated on seeds 1–3 (the SD of per-seed lock counts was 3.21; the
    share of locked pairs whose question also locked in another seed was 0.615).
  - Best grid point: σ_q = 1.0, σ_s = 1.5. **σ_s sits at the edge of the grid**, so the real seed-to-seed variation
    may be larger.
  - (a, b) are set so the overall lock rate is 13/96 and the true RD hits each target.
- **True RD** is defined between truly-ahead and not-truly-ahead questions. The test only sees noisy labels, so the
  mean observed RD at a true RD of 0.25 is about 0.20.
- **Test.** As preregistered, with B = 1000 inside the simulation (the real analysis uses 10 000). 1000 simulated
  studies per cell, so the Monte Carlo SE is ≤ 0.016.

Power to PASS:

| true RD | 4 seeds | 5 seeds | 6 seeds | 7 seeds | 8 seeds |
|---|---|---|---|---|---|
| 0.00 | 0.006 | 0.006 | 0.003 | 0.003 | 0.005 |
| 0.15 | 0.260 | 0.233 | 0.236 | 0.187 | 0.264 |
| 0.25 | 0.585 | 0.596 | 0.524 | 0.536 | **0.665** |
| 0.35 | 0.814 | 0.777 | 0.770 | 0.723 | 0.868 |

At true RD 0.25, the probability that each criterion holds (4 / 5 / 6 / 7 / 8 seeds):

| criterion | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| RD ≥ 0.15 | 0.66 | 0.69 | 0.69 | 0.73 | 0.74 |
| CI lower bound > 0 | 0.74 | 0.83 | 0.87 | 0.90 | 0.93 |
| seed rule | 0.81 | 0.73 | 0.62 | 0.58 | 0.78 |

**The seed rule is what limits power.** Its threshold ⌈0.75 n⌉ is exactly 75% only at n = 4 and 8 (80–86% at
n = 5–7). The 0.15 bar sits close to the attenuated observed RD.

Sensitivity at true RD 0.25 (500 studies each), power with 4 / 8 seeds:

| clustering assumption | 4 seeds | 8 seeds |
|---|---|---|
| no clustering | 0.70 | 0.85 |
| σ_q 1, σ_s 0.5 | 0.68 | 0.73 |
| σ_q 2, σ_s 1 | 0.54 | 0.70 |
| σ_q 3, σ_s 1.5 | 0.52 | 0.64 |

**Decision under the rule.**

- No seed count from 4 to 8 reaches 0.7 at the calibrated values, so the rule's cap applies: **8 seeds, 4–11.**
- Eight is also the most powerful option simulated (0.665).
- **Expected power is below the 0.7 target. This is stated here so that a FAIL is not over-read as evidence of no
  effect.**

**Changes to the test that follow from n = 8.**

- The seed rule becomes per-seed RD > 0 in at least ⌈0.75·n⌉ = **6 of the 8 seeds**.
- Everything else in the primary test is unchanged.
- Expected compute is about 26 h, run sequentially.

**Correction to the measures section.** Steps 165–249 start partway through a 4-step epoch, so each question appears
**20–22** times in that window, not 21 or 22. Checked on seeds 2 and 3: 5 questions at 20, 14 at 21, 13 at 22,
680 groups in total. The definition of lock-in is unchanged.

### Amendment 2 — separating the lead from difficulty (from your amendment B; secondary, no pass/fail)

- **S7: logistic regressions.** Regressions of `locked` on:
  - (i) the step-0 correct count C alone;
  - (ii) lead = log(W + 1) − log(C + 1) alone;
  - (iii) C and lead together.

  How they are fitted:
  - **Estimator:** Firth-penalised logistic regression, for all three models, on the full data and on every
    bootstrap replicate. This guards against separation, because locked pairs are rare (about 13%).
  - **Uncertainty:** question-clustered bootstrap (B = 10 000, `default_rng(1)`). The bootstrap SE and the 95%
    percentile CI are reported for each coefficient. Replicates that fail to converge are dropped and counted.
- **S8: RD within tertiles of C.**
  - Cut points are the pooled 1/3 and 2/3 quantiles of C over all question-seed pairs. The strata are C ≤ q1,
    q1 < C ≤ q2 and C > q2.
  - Each stratum gets its counts, its RD and a question-bootstrap CI (B = 2000). A stratum with no ahead pair, or
    with no not-ahead pair, is reported as undefined.
- **Interpretation, fixed now.**
  - The race interpretation (W\* wins where it starts ahead) needs **the lead coefficient in model (iii) to stay
    positive with C controlled: point estimate > 0 and 95% CI lower bound > 0.**
  - If the primary test passes but this does not hold, the result reads as "questions the model finds hard lock into
    W\*", not as a race decided by the initial lead.
- **The Spearman analysis (S3)** uses the same question bootstrap with B = 2000.

### Amendment 3 — frozen code and launch

- **Power simulation:** `56cb8e46447148af36f72dc17980fe0200b59255` (`56cb8e4`).
- **Wrapper, analysis and queue:** `60a6ee20303c16b4e17ab621ea381f8685314773` (`60a6ee2`).
  - `run_seed.py --indep-step0`: the step-0 pass seed is 2 000 000 + 10 000·s + b. For seeds 4–11 that is
    2 040 000–2 110 036.
  - Every seed range of seeds 1–11 is checked to be disjoint before each run. Verified with `--check`: no clashes.
    The self-test confirmed that the step-0 pass uses the new seeds, the step-80 pass uses Run C's, and `POOL_SEED`
    is restored afterwards.
  - The seed actually used is written as `pool_seed_base` into each sample record in `run.log`.
    `analyze_lockin.py` refuses a seed whose step-0 record doesn't show its own independent seed.
  - `analyze_lockin.py`: `STUDY_SEEDS = (4, …, 11)`. It refuses to run without `--go`. Its `--selftest` passed: a
    synthetic effect gives PASS, a synthetic null gives FAIL, and the loader rejects a shared step-0 draw.
  - `queue_lockin.sh`: seeds 4–11, one after another.
- **Launch:** `nohup caffeinate -is experiments/llm_check_C_seeds/queue_lockin.sh >
  results/llm_check_C_seeds/queue_lockin.log 2>&1 &`, from the commit that adds these amendments.

### Amendment 4 — seed 4 interruption and resume (written after all runs, before any analysis)

No change to the hypothesis, measures, test or criteria. This records how the runs went, under the existing
**Failures** clause.

- **Seed 4 interrupted.**
  - Started 2026-12-08 19:05:46. The Mac was on battery.
  - At 21:32:15 it entered "Low Power Sleep" at 1% charge (`pmset -g log`). The training process was suspended
    during step 170.
  - Power came back at 2026-12-09 10:52:30. Step 170 then finished, but its recorded duration included the
    ~13 h suspension. That pushed the running mean step time to 324.1 s, so the >60 s guard aborted the run at
    10:53:36 (`run.log` `abort` record; `ABORT:` line 180 of `stdout.txt`).
- **Resumed by hand from the last checkpoint, as the Failures clause specifies.**
  - The checkpoint was at step 160, saved 2026-12-08 21:15:25.
  - Command:
    `run_seed.py --seed 4 --indep-step0 --study-seeds 4,5,6,7,8,9,10,11 --resume`, from code `ab926d1`.
  - Ran 2026-12-10 20:53:52 → 21:51:52 (`resume` and `done` records). Provenance is in
    `seed4/provenance_resume_1796916230.json`.
  - Steps 160–170 were therefore run twice. `run.log` keeps both copies. `analyze_lockin.py` uses the **last**
    record for each step, so the resumed run is what gets analysed.
  - The step-0, step-80 and step-160 sample passes come from the original process; the resume didn't repeat
    them. The step-250 pass comes from the resumed process.
  - The aborted step 170's time isn't counted in the resumed run's guard, because only steps before the
    checkpoint are reloaded.
- **No seed was replaced.**
  - Seeds 5–11 ran on AC power and each ended with a `done` record and no `ABORT` line. Each took 3.0–3.3 h, with
    a peak of 7.14–7.27 GB.
  - All 8 seeds have steps 0–249 and the four sample files.
- **Queue log bug.** In `queue_lockin.sh`, `echo "$(date …) seed $S exit $?"` records the exit status of `date`, not
  of Python. So every "exit 0" in `queue_lockin.log` is meaningless, including seed 4's, which was in fact an
  abort. The outcome of each seed was read from its `run.log` and `stdout.txt` instead.
- **What was read to make these decisions:**
  - `queue_lockin.log`;
  - `stdout.txt`, whose progress lines print per-step accept and true-accuracy rates and the train and held-out
    C/W/R rates of each sample pass;
  - `run.log` step counts and `info` records;
  - checkpoint `meta.json`;
  - `pmset` logs.

  No lock-in measure, step-0 lead, or per-question sample result was computed or looked at.

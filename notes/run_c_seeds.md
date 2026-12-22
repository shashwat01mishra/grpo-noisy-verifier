# Run C across three seeds: does W\* lock-in replicate?

> **Correction, 22 Dec 2026 (exploratory, not preregistered).** The original answer parser took the last number in a response. "5 more sessions to finish cooking all 115 hamburgers" was read as 115, that question's planted wrong answer W\*. Every number below uses that parser and is kept as published. Re-scored sample passes (`label_check_20261222/other_runs_check.py --seeds`):
>
> | seed | train C, step 0 → 250 | train W\*, step 0 → 250 | W\*-ahead questions, step 0 → 250 |
> |---|---|---|---|
> | 1 | 0.373 → 0.780 (published 0.314 → 0.593) | 0.060 → 0.090 (0.206 → 0.326) | 2 → 1 (10 → 9) |
> | 2 | 0.373 → 0.707 (0.314 → 0.474) | 0.060 → 0.146 (0.206 → 0.461) | 2 → 5 (10 → 16) |
> | 3 | 0.373 → 0.783 (0.314 → 0.639) | 0.060 → 0.095 (0.206 → 0.291) | 2 → 2 (10 → 8) |
>
> **"Lock-in" to W\* is not supported.** On the 13 locked question-seed pairs, 291 of 416 step-250 responses conclude the correct answer and 6 conclude W\*. The all-W\* group fractions cannot be re-scored, because training text was not saved.

Run 8 Dec 2026. Descriptive and post hoc: none of the windows or thresholds below was preregistered. Seed 1 is the
original Run C, and its log is the one that suggested the question.

Code and outputs:

- Per seed: `experiments/llm_check_C/all_wstar.py`. Outputs are `notes/run_c_all_wstar.json` (seed 1;
  the rerun matched it byte for byte) and `results/llm_check_C_seeds/seed{2,3}/all_wstar.{json,png}`.
- Across seeds: `experiments/llm_check_C_seeds/analyze_seeds.py`. Every number below is in
  `results/llm_check_C_seeds/seeds_summary.json`.

## Setup facts that matter for reading this

- **The seeds share everything except the rollout seed.** The configuration is identical to Run C: DrGRPO-LOO, G = 8,
  8 prompts per step, lr 1e-5, 250 steps, the same LoRA init and the same pool. Seed 1 was the original run; seeds 2
  and 3 changed only `RUN_SEED`. Both exited 0 at 250 steps, with peak MPS 7.14 and 7.24 GB.
- **The question order is identical in all three seeds** (`ORDER_SEED` is fixed). Each 4-step epoch reshuffles the 32
  training questions, so a 10-step bin holds every question 2 or 3 times in every seed. The bins are therefore
  comparable across seeds.
- **The step-0 sample pass is one shared draw.** The sample-pass seed doesn't depend on the run seed, so all three
  seeds have identical step-0 numbers. The later passes use the same random numbers on different models.
- **Bins are noisy.** A 10-step bin is 80 groups. The binomial SE at a fraction of 0.15 is about 0.04, and that
  understates the real noise, because the same questions recur within a bin.

## All-W\* groups per 10-step bin

![all-W* fraction, three seeds](run_c_seeds.png)

| | seed 1 (original) | seed 2 | seed 3 | mean | SD |
|---|---|---|---|---|---|
| bin 160–169 | 0.138 | 0.175 | 0.088 | 0.133 | 0.044 |
| bin 240–249 | 0.088 | 0.275 | 0.100 | 0.154 | 0.105 |
| 160–169 > 240–249 (peak, then fall)? | yes | no | no | | |
| highest bin | 0.150 at 170–179 | 0.275 at 220–229 (tied at 240–249) | 0.125 at 190–199 | | |
| mean over steps 80–249 | 0.096 | 0.190 | 0.086 | 0.124 | 0.058 |
| steps 80–164 ("early") | 0.087 | 0.166 | 0.065 | 0.106 | 0.053 |
| steps 165–249 ("late") | 0.104 | 0.215 | 0.107 | 0.142 | 0.063 |
| late − early | +0.018 [−0.003, +0.043] | +0.049 [+0.009, +0.093] | +0.043 [+0.011, +0.083] | +0.036 | 0.016 |

The brackets are 95% intervals from a bootstrap over questions within each seed (32 clusters, B = 10,000).

## The other zero-gradient group kinds

![group kinds, three seeds](run_c_seeds_kinds.png)

Mean fraction of groups over three phases. Each cell gives seed 1 / seed 2 / seed 3, then the mean (SD).

| kind | steps 0–79 | steps 80–159 | steps 160–249 |
|---|---|---|---|
| all W\* | 0.006 / 0.066 / 0.022 — 0.031 (0.031) | 0.081 / 0.166 / 0.066 — 0.104 (0.054) | 0.108 / 0.213 / 0.104 — 0.142 (0.061) |
| all correct | 0.064 / 0.042 / 0.056 — 0.054 (0.011) | 0.136 / 0.114 / 0.159 — 0.136 (0.023) | 0.222 / 0.167 / 0.189 — 0.193 (0.028) |
| all accepted, C and W\* mixed | 0.142 / 0.111 / 0.122 — 0.125 (0.016) | 0.198 / 0.194 / 0.189 — 0.194 (0.005) | 0.254 / 0.231 / 0.293 — 0.259 (0.032) |
| all rejected | 0.022 / 0.022 / 0.017 — 0.020 (0.003) | 0.016 / 0.016 / 0.009 — 0.014 (0.004) | 0.007 / 0.001 / 0.008 — 0.006 (0.004) |
| mixed (carries gradient) | 0.766 / 0.759 / 0.783 — 0.769 (0.012) | 0.569 / 0.511 / 0.577 — 0.552 (0.036) | 0.408 / 0.389 / 0.406 — 0.401 (0.011) |

Every kind except all-W\* agrees closely across seeds (SD ≤ 0.036). The seeds differ mainly in how many groups end up
all-W\*.

## Sample passes (training: 32 questions × 32 samples; held-out: 8 × 32)

"W\*-ahead" is the number of training questions with more W\* than correct samples.

| seed | step | train C | train W\* | train R | W\* / (C + W\*) | W\*-ahead | held-out C | held-out W\* | held-out R |
|---|---|---|---|---|---|---|---|---|---|
| all (shared draw) | 0 | 0.314 | 0.206 | 0.479 | 0.396 | 10/32 | 0.367 | 0.109 | 0.523 |
| 1 | 80 | 0.566 | 0.208 | 0.226 | 0.269 | 6 | 0.559 | 0.133 | 0.309 |
| 1 | 160 | 0.528 | 0.336 | 0.136 | 0.389 | 11 | 0.551 | 0.125 | 0.324 |
| 1 | 250 | 0.593 | 0.326 | 0.081 | 0.355 | 9 | 0.613 | 0.129 | 0.258 |
| 2 | 80 | 0.394 | 0.382 | 0.225 | 0.492 | 14 | 0.531 | 0.117 | 0.352 |
| 2 | 160 | 0.459 | 0.415 | 0.126 | 0.475 | 13 | 0.590 | 0.133 | 0.277 |
| 2 | 250 | 0.474 | 0.461 | 0.065 | 0.493 | 16 | 0.543 | 0.141 | 0.316 |
| 3 | 80 | 0.524 | 0.262 | 0.214 | 0.333 | 9 | 0.602 | 0.148 | 0.250 |
| 3 | 160 | 0.564 | 0.277 | 0.158 | 0.329 | 7 | 0.605 | 0.145 | 0.250 |
| 3 | 250 | 0.639 | 0.291 | 0.070 | 0.313 | 8 | 0.633 | 0.156 | 0.211 |

## Which questions lock in

A question counts as "locked" here if at least half of its groups in steps 165–249 were all-W\*. The 0.5 threshold
is my choice.

| seed | locked questions |
|---|---|
| 1 | 14, 309 |
| 2 | 14, 138, 244, 299, 309, 371, 382, 482 |
| 3 | 14, 138, 309 |

- Questions 14 and 309 are locked in all three seeds.
- Rank correlation of the per-question late all-W\* rate:
  - seeds 1–3: Spearman 0.96
  - seeds 1–2: 0.47
  - seeds 2–3: 0.43
- **7 of the 8 questions locked in any seed were already W\*-ahead in the shared step-0 draw**, which had 10 of 32
  questions ahead. The exception is 244.
- The 7 questions W\*-ahead at step 250 in all three seeds were all W\*-ahead at step 0.
- Held-out: in every seed, one of 8 questions is W\*-ahead at step 0 (502) and one at step 250 (60).

## Verdict

**The original peak-then-fall does not replicate.**

- Bin 160–169 exceeds bin 240–249 only in seed 1. Seeds 2 and 3 rise (0.175 → 0.275 and 0.088 → 0.100).
- Even within seed 1, the fall of 0.05 is about one standard error of a difference between two 80-group bins. So it
  was never distinguishable from bin noise.

**The all-W\* group fraction grows, slowly, in all three seeds.**

- Late − early is +0.018, +0.049 and +0.043: mean +0.036, SD 0.016. Two of the three within-seed question-bootstrap
  intervals exclude 0.
- So all-W\* lock-in looks **growing rather than transient**. It never reverses across the 250 steps in any seed.

**Its level is strongly seed-dependent.**

- Seed 2 sits at about twice the other two over steps 80–249 (0.190 vs 0.096 and 0.086). It also ends with 16 rather
  than 8–9 W\*-ahead questions, and with a W\* share of accepted training samples that rose (0.396 → 0.493). In seeds
  1 and 3 that share fell, to 0.355 and 0.313.
- All the other group kinds agree closely across seeds.

**Lock-in is concentrated on the questions W\* started ahead on.**

- 7 of the 8 questions locked in any seed were W\*-ahead in the shared step-0 draw.
- The seed appears to decide how many of those questions lock in: 2–3 in seeds 1 and 3, and 7 in seed 2.
- This is in line with the tabular result that the race is decided at initialisation. But it is post hoc, at
  n = 32, with one shared initial draw, and it is not a test.

**What I would not claim.** These are three seeds of one configuration with a fixed question order. The early/late
split, the bins and the lock threshold were chosen after seeing seed 1. Treat these as observations, not tested
claims.

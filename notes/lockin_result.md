# Lock-in test: result

> **Correction, 22 Dec 2026 (exploratory, not preregistered).** The original answer parser took the last number in a response. "5 more sessions to finish cooking all 115 hamburgers" was read as 115, that question's planted wrong answer W\*. The preregistered PASS below stands as a statement about
> that parser's labels. **It does not show that the model locks into wrong answers.**
>
> - **Blind grading:** on the 9 locking questions, 73 of 108 sampled "W\*" responses were correct. One question (138) met the pre-set bar for
>   genuinely wrong, and it holds 6 of the 40 locks. The human and AI graders agreed on 34 of 35.
> - **The 40 locked pairs at step 250:** of 1,280 responses, 925 conclude the correct answer, 16 conclude W\* and 339 are other or unclear.
> - **Lead re-measured, original lock outcome:** RD -0.131 [-0.243, +0.005], against the published +0.294 [+0.108, +0.474].
> - **Limit:** the locks come from training groups whose text was not saved, so the lock outcome itself cannot be re-labelled.
> - **Real takeovers exist but are few, and none is among the 40 locks:** W\* reaches half the step-250 samples in 25 of 256 pairs, 8 of them question 286.
>
> Data: `label_check_20261222/`. Everything below is unchanged.

Preregistration: `notes/prereg_lockin.md`.

| commit | what it holds | committed (UTC) |
|---|---|---|
| `3017ab9` | original prereg | 2026-12-08 13:15:45 |
| `56cb8e4` | power simulation | 2026-12-08 13:34:46 |
| `60a6ee2` | frozen wrapper, analysis script and queue | 2026-12-08 13:34:46 |
| `ab926d1` | Amendments 1–3 | 2026-12-08 13:35:28 |
| `991371d` | Amendment 4, seed 4 resume | 2026-12-10 17:07:43 |

**Timestamps.** The preregistration (`3017ab9`, amendments to `ab926d1`) predates the results locally. It was first
pushed to GitHub on 2026-12-10 at 17:08:06 UTC, which is *after* all 8 seed runs had finished (last one 16:21:52 UTC)
and in the same push as their outputs. The analysis (`analyze_lockin.py --go`) ran after that push. GitHub cannot
independently date the prereg to before the runs; only the local commit times can.

The seeds were launched at 13:35:42 UTC, just after `ab926d1`. All of these were first pushed together in the
branch push of 2026-12-10 17:08:06 UTC. GitHub's commit times are the local commit times, not server-verified.

**Run:**

- `analyze_lockin.py --go`, run once, on 2026-12-10 at 22:38 IST.
- Code as frozen in `60a6ee2`; `analyze_lockin.py` is unchanged since then.
- Data: seeds 4–11, committed in `9b304b1`.
- Output: `results/llm_check_C_seeds/lockin_test.json`.
- Console output: `verdict PASS: RD +0.294 [+0.108, +0.474], per-seed RD > 0 in 8/8 (need 6), locked 40`.

Everything below up to "Not preregistered" is a preregistered quantity, reported as computed. The figures are copied
or summed from `lockin_test.json`; nothing else was computed.

## Verdict: PASS (on the original parser's labels; see the correction above)

| criterion (prereg + Amendment 1) | required | result | met |
|---|---|---|---|
| NOT EVALUABLE check: locked pairs | ≥ 4 | 40 of 256 | yes, so evaluable |
| 1. pooled RD | ≥ 0.15 | **+0.294** | yes |
| 2. 95% CI lower bound (question bootstrap, B = 10 000, 0 dropped) | > 0 | **[+0.108, +0.474]**, SE 0.093 | yes |
| 3. per-seed RD > 0 | ≥ 6 of 8 seeds | **8 of 8** | yes |

**Pooled counts.** These are the sums of the per-seed tables below.

| | locked | not locked | total | P(locked) |
|---|---|---|---|---|
| W\*-ahead at step 0 | 30 | 55 | 85 | 0.353 |
| not ahead | 10 | 161 | 171 | 0.058 |

RD = 0.353 − 0.058 = 0.294.

## Secondary analyses (preregistered; no pass/fail)

### S1: per-seed RD and 2×2 tables

| seed | ahead, locked | ahead, not locked | not ahead, locked | not ahead, not locked | RD |
|---|---|---|---|---|---|
| 4 | 4 | 4 | 2 | 22 | +0.417 |
| 5 | 4 | 7 | 2 | 19 | +0.268 |
| 6 | 2 | 9 | 0 | 21 | +0.182 |
| 7 | 7 | 3 | 2 | 20 | +0.609 |
| 8 | 6 | 5 | 3 | 18 | +0.403 |
| 9 | 2 | 12 | 0 | 18 | +0.143 |
| 10 | 4 | 7 | 1 | 20 | +0.316 |
| 11 | 1 | 8 | 0 | 23 | +0.111 |

Per seed:

- **Locked pairs:** 1 to 9.
- **Ahead questions:** 8 to 14 of 32.
- **Seed 4:** resumed from step 160 (Amendment 4). Its RD, +0.417, is not the largest; seed 7's is (+0.609).

### S2: P(W\*-ahead | locked) against the base rate

- P(ahead | locked) = **0.75** (30 of 40).
- P(ahead) = **0.332** (85 of 256).

### S3: continuous version

Spearman correlation of x₀ = log((W + 0.5)/(C + 0.5)) with the late all-W\* rate, over all 256 pairs:
**ρ = 0.588, 95% CI [0.410, 0.712]**. Question bootstrap, B = 2000, 0 dropped.

### S4: other lock thresholds

| threshold | RD |
|---|---|
| 0.25 | +0.353 |
| 0.50 (primary) | +0.294 |
| 0.75 | +0.183 |

The prereg asked for point estimates only at these thresholds; no CIs were specified or computed.

### S5: instability of the ahead label

- **0.406** of the 32 questions (13) do not get the same ahead label in all 8 independent step-0 draws.
- The predictor is noisy at the question level, as the power simulation assumed.

### S6: seeds 1–3, hypothesis-generating (one shared step-0 draw)

| | RD | 95% CI | per-seed RDs | locked pairs | ahead pairs | P(ahead \| locked) | Spearman ρ |
|---|---|---|---|---|---|---|---|
| seeds 1–3 | +0.385 | [0.164, 0.625] (1 of 10 000 dropped) | +0.200, +0.655, +0.300 | 13 of 96 | 30 | 0.923 | 0.680 [0.502, 0.800] |

- The pooled RD in seeds 4–11, +0.294, is smaller than these hypothesis-generating seeds' +0.385. The prereg
  expected this attenuation once each seed got its own step-0 draw.
- Label instability is 0 here by construction, because all three seeds share one draw.

### S7: lead against difficulty (Amendment 2)

Firth logistic regressions of `locked`:

- n = 256.
- Question-clustered bootstrap, B = 10 000.
- 0 failed replicates in every model.
- lead = log(W + 1) − log(C + 1).

| model | term | estimate | bootstrap SE | 95% CI |
|---|---|---|---|---|
| (i) C alone | C | −0.092 | 0.070 | [−0.253, +0.022] |
| (ii) lead alone | lead | +1.320 | 0.421 | [+0.789, +2.392] |
| (iii) C + lead | C | +0.348 | 0.142 | [+0.119, +0.687] |
| | **lead** | **+2.757** | 0.783 | **[+1.750, +4.762]** |

The criterion fixed in advance was a model (iii) lead coefficient with point estimate > 0 and CI lower bound > 0.
**It is met: the lead stays positive with C controlled.** By the preregistered reading this supports the race
interpretation (W\* wins where it starts ahead) over "hard questions lock into W\*".

In seeds 1–3 (hypothesis-generating), model (iii) gives:

- lead: +2.446, CI [+1.348, +7.155];
- C: +0.161, CI [−0.102, +0.666].

### S8: RD within tertiles of C

The cut points are the pooled tertiles of C: q1 = 7 and q2 = 11.

| stratum | pairs | ahead | locked | RD | 95% CI (B = 2000) | replicates dropped |
|---|---|---|---|---|---|---|
| C ≤ 7 | 100 | 60 | 22 | +0.367 | [+0.118, +0.576] | 0 |
| 7 < C ≤ 11 | 71 | 22 | 11 | +0.237 | [−0.056, +0.520] | 0 |
| C > 11 | 85 | 3 | 7 | +0.260 | [−0.164, +0.956] | 81 |

- The point RD is positive in all three strata.
- The CI excludes 0 only in the lowest tertile.
- Ahead pairs are concentrated where C is low: 60 of 85 are in the lowest tertile.
- The top tertile has only 3 ahead pairs, so its estimate is close to uninformative.

## Not preregistered (interpretation only; no new numbers)

- **The C coefficient in model (iii) is positive** (+0.348, CI excludes 0), while C alone is null. One reading:
  - lead is a log ratio of W to C, so holding lead fixed while C rises means W rises too;
  - that means more accepted mass at step 0 (fewer R answers);
  - so the C term in (iii) may track how often the question produces accepted answers at all, not how easy it is.

  This is an interpretation of the model's parametrisation. It is **exploratory** and was not tested.
- **Scope**, as fixed in the prereg's "What a PASS would mean". All 8 seeds share Run C's configuration:
  - Qwen2.5-0.5B with LoRA, the same LoRA init and question order (`ORDER_SEED` 3);
  - the same 32 questions and W\* answers;
  - the same verifier.

  The PASS says that in this configuration an independently measured initial W\* lead predicts which questions lock
  in. It says nothing about other models, pools or prompt orders.
- **Power context.** Amendment 1 put power at 0.665 for a true RD of 0.25. The observed RD (+0.294) is above the
  simulated attenuated value (~0.20 for a true RD of 0.25). Nothing beyond the preregistered test is inferred from
  this.

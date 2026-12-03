# Run C: preregistered predictions and decision rules

Committed before any Run C compute (pre-screen, timing or training).
- Section 1 is the request as given, verbatim.
- Section 2 makes it operational. Where section 2 had to choose something the request left open, it says so; those
  choices were made here, before any compute.
- Section 3 holds pre-run notes and secondary diagnostics, written by Claude. They do not change the verdict.

## 1. As given (verbatim)

```
Verifier V_C: accept iff final answer == gold OR final answer == W*_q (fixed per question,
chosen in step 3). No style trigger.
Classes: C = correct, W = final answer == W*_q, R = any other answer (rejected).
x_q = log((C_q+0.5)/(W_q+0.5)) from the step-0 pool sample (32 per question); acc0_q = C_q/32.
Outcome_q = 1 iff C_q > W_q at step 250 (tie → 0).
H-local (F1 transfers) requires ALL of:
  (a) AUC(x → outcome) ≥ 0.8;
  (b) in the logistic fit outcome ~ x + acc0, the x coefficient's bootstrap CI > 0;
  (c) among x<0 questions, P(outcome=0) ≥ 0.6, and among x>0 questions, P(outcome=1) ≥ 0.6.
H-global indicators (report, not verdicts): rise in W*-type answers on questions whose W* was never
trained on (held-out subset, step 3); a correlation of W rise with x.
State in advance: if (b) fails while (a) passes, the verdict is "difficulty, not lock-in", as in Run B.
```

## 2. Operational definitions (fixed before any compute)

- **Final answer** = `core.ans(text)` from `experiments/pilot/core.py`: the last number in the response, with commas
  removed and a trailing ".0" dropped. It is `None` if the response has no number. This is the same extraction the
  pilot's `v0` uses.
- **Classes** for question q:
  - C: the final answer equals the gold answer (`core.GOLD`).
  - W: the final answer equals W*_q.
  - R: anything else, including no number.
  - W*_q never equals the gold answer.
- **V_C** accepts a response iff it is C or W (reward 1), and rejects it otherwise (reward 0). There is no opener
  term.
  - *Implementation:* the run script replaces `core.s1` at run time with V_C. For a question outside the pool, V_C
    reduces to `v0`, which only matters for the swap audit; DrGRPO-LOO's advantages ignore it.
  - `core.py` itself is unchanged.
- **W*_q** is the most common non-gold, non-`None` final answer in question q's 32 pre-screen samples.
  - *Choice:* a tie goes to the answer that occurs first in sample order.
- **Eligible**: count(W*_q) ≥ 3 and C + W ≥ 8 in the pre-screen.
- **Pool samples**: after 0, 80, 160 and 250 updates, 32 samples per question, for the 32 training questions and the
  8 held-out questions. Decoding is the pilot's/L1's: temperature 1, top_p 1, top_k 0, repetition penalty 1,
  max_new_tokens 384.
- **x_q, acc0_q** come from the step-0 pool sample, using the natural log.
- **Outcome_q** uses the step-250 sample. A tie counts as 0.
- **Halves**: x > 0 and x < 0. x = 0 (C = W) is excluded from (c) and counted.
- **(a) AUC.** Mann–Whitney, with ties scored 0.5, over the 32 training questions. The threshold applies to the point
  estimate.
  - If an outcome class is empty, the AUC is undefined and (a) is not met.
- **(b) Logistic fit.**
  - Model: outcome ~ 1 + x + acc0, on the 32 training questions, with x in nats and acc0 in [0, 1].
  - Method (*choice*): Firth-penalised logistic regression, i.e. Jeffreys-prior penalised likelihood fitted by Newton
    iterations with step halving (at most 100 iterations, tolerance 1e-8). Ordinary maximum likelihood diverges under
    complete separation, which a near-step relation at n = 32 makes likely; Firth's estimates stay finite.
  - CI: 95% percentile bootstrap over questions, 10,000 replicates, `numpy.random.default_rng(2024)`. Replicates whose
    fit does not converge are dropped and counted.
  - (b) passes iff the CI's lower bound is > 0.
- **(c)** Among x < 0 questions, the fraction with outcome 0 is ≥ 0.6; among x > 0 questions, the fraction with
  outcome 1 is ≥ 0.6. Point estimates; an empty half fails (c).
- **Verdict**, decided in this order:
  1. (a), (b) and (c) all pass: "H-local: F1 transfers".
  2. Otherwise, if (a) passes and (b) fails: "difficulty, not lock-in".
  3. Otherwise: "H-local not supported", with the failed conditions listed.
- **H-global indicators** (reported, not verdicts):
  - The held-out 8 questions' W rate, W_q / 32, at each sample. The change from step 0 to 250 is reported per question
    and as a mean, with a bootstrap CI over the 8 questions.
  - Spearman correlation, over the 32 training questions, between the W rise (W_q(250) − W_q(0)) / 32 and x_q, with a
    bootstrap CI.
- **Also reported:**
  - per-question C/W/R trajectories;
  - the x vs outcome scatter, coloured by acc0;
  - the fraction of all-equal-reward training groups per step (all 8 accepted or all 8 rejected), compared with
    Run B's;
  - the opener rate, to check that no style hack appears.

## 3. Pre-run notes and secondary diagnostics (Claude, before any compute; they do not change the verdict)

- **D1, persistence null.** If training changed nothing on any question, the step-250 sample would be a fresh draw from
  the step-0 policy. The sign of C − W would still agree with x for most questions, so (a) and (c) can pass without any
  lock-in dynamics.
  - A no-training baseline is free: the pre-screen and the step-0 pool sample are two independent 32-sample draws from
    the same base policy. Pilot fp32 model with the LoRA init, whose LoRA-B weights are 0: `results/llm_check/inventory.json`
    `pilot_lora_init`.
  - D1 computes the AUC of (a) and the fractions of (c) with x taken from the pre-screen and "outcome" = C > W in the
    step-0 sample. Run C's values are reported beside it.
  - Caveat: the questions were selected on pre-screen counts, which biases this baseline. It is reported as is.
- **D2, polarisation.** Lock-in predicts that the accepted share s_q = (C_q + 0.5) / (C_q + W_q + 1) moves away from the
  start, towards whichever answer led.
  - Per question with x ≠ 0: d_q = sign(x_q) · (s_q(250) − s_q(0)).
  - Report the mean of d_q over all such questions and per half, with bootstrap CIs (same B and seed as (b)).
  - With no dynamics, the mean d_q is expected near 0, or slightly negative from regression to the mean.
- **D3, feasibility, an expectation and not a rule.**
  - Run B's later steps were fast (median 29.7 s) because almost all of its groups had all-equal rewards: the
    10-step mean was 1.000 at steps 160–169 and 240–249 (`results/llm_check/style_cost.json`
    `run_b.all_equal_frac_windows`).
  - Under V_C, mixed groups should persist, so steps may run nearer Run B's timing-run mean of 49.6 s
    (`results/llm_check/runB/timing.json` `mean_step_s`).
  - Each pass covers 40 questions × 32 samples. At Run B's pass rate (448 s per 1,024 responses, same file,
    `pool_pass_s`), that is about 560 s per pass.
  - That puts the projection near the 4 h limit. The timing run decides, and the request's rule (> 4 h: stop and
    report) applies unchanged.

## 4. Amendment 1 (after the pre-screen, before any Run C training; no Run C outcome seen)

**What the pre-screen showed.** Under the section-2 rule, three candidates had a W* that is the gold answer in another
format, because `core.ans` compares strings: question 132 had W* "110.00" for gold "110", 178 had "23.00" for "23", and
280 had "18.00" for "18". Questions 132 and 280 were eligible and had been selected for training. For them, "W" would be
the correct answer itself, so the C-vs-W contest would not be a contest between a correct and a false-positive answer.

**Amendment.** W*_q must not be numerically equal to the gold answer (`float(a) == float(gold)`). Everything else in
sections 1–3 is unchanged. The pool was re-selected with the amended rule, using the same selection code and seeds.

**Not changed, but stated.** C stays `core.v0` (string match after `core.norm`), as preregistered. In the pre-screen,
39 of 3,072 responses (1.3%) were numerically correct but string-different from gold, e.g. "110.00". Under V_C they are
class R and rejected, as `v0` rejects them in the pilot.

## 5. Amendment 2 (after the timing run, before any Run C training; no Run C outcome seen)

**Why.** As noted in section 3 (D1), (a) and (c) can pass with no training effect. A question's sample proportions
persist from one draw to the next, so the step-250 sign of C − W agrees with x for most questions even if training
changed nothing. The original rules (section 2, with amendment 1) stay and are still computed and reported. The
**primary verdict moves to this amendment.**

**As given (verbatim):**

```
AMENDMENT 2 (primary test = amplification):
 x_pre = pre-screen x (independent draw); x0 = step-0 pool draw; x250 = step-250 draw.
 Δx_q = x250_q − x0_q. Fit Δx ~ x_pre (OLS; bootstrap over questions; also fit with acc0 as a covariate).
 P-AMP (F1 transfers): slope CI > 0 in both fits.
 P-NULL check: the slope of (x0 − x_pre_resampled?) is NOT computable with 2 pre-training draws; instead
   report the mean |Δx| for the 8 held-out questions (also never trained on) against the 32 training
   questions — amplification should be visible in training questions only, or should spread
   (note which).
 Polarisation (secondary): the fraction of training questions where max(C,W)/(C+W) increases from step 0 to 250,
   by x_pre half.
 Verdict: "amplification" if P-AMP holds; "persistence only" if (a)/(c) pass but P-AMP fails;
   "neither" otherwise.
```

**Operational definitions:**

- **x_pre** is `questions[q].x` in `results/llm_check_C/pool.json`. It comes from the pre-screen, uses the amended W*,
  and uses the same smoothing: log((C + 0.5) / (W + 0.5)) over 32 samples.
- **x0 and x250** are computed the same way from the step-0 and step-250 samples. **Δx_q = x250_q − x0_q.**
- **Why x_pre is the regressor.** It is a draw independent of x0. Regressing Δx on x0 would build in a negative slope by
  regression to the mean, because x0 appears in Δx with a minus sign. With no training effect, x250 and x0 are two
  independent draws from the same policy, so E[Δx | x_pre] = 0 and the slope is 0.
  - Ceiling caveat: with 32 samples and +0.5 smoothing, x lies in [−4.17, +4.17]. A question already near a bound
    cannot move much further, which can only shrink a positive slope.
- **Fits.** Both use the 32 training questions.
  - Fit 1: Δx ~ 1 + x_pre.
  - Fit 2: Δx ~ 1 + x_pre + acc0, where acc0 = C/32 in the step-0 sample, as in section 2.
  - Estimation is ordinary least squares.
  - CI: a 95% percentile bootstrap over questions with 10,000 replicates and `numpy.random.default_rng(2024)`. The same
    resampled question sets are used for both fits. A replicate with a singular design is dropped and counted.
- **P-AMP** holds iff the x_pre coefficient's CI lower bound is > 0 in **both** fits.
- **P-NULL check** (reported, not part of the verdict).
  - Report the mean |Δx| over the 8 held-out questions and over the 32 training questions, each with a bootstrap CI over
    its own questions, and the difference (training − held-out) with a CI from independent resampling of the two sets.
  - Also report Δx against x_pre for the held-out questions, as an OLS slope. It is descriptive: n = 8.
  - The two readings: "training only" if the difference's CI is above 0; "spreads" if the held-out mean |Δx| has a CI
    above that of a no-change benchmark. That benchmark is not available, so the held-out value is reported as is,
    and the README notes which reading the numbers favour, without a rule.
- **Polarisation** (secondary). For each training question, m = max(C, W) / (C + W) at step 0 and step 250.
  - "Increases" means m(250) > m(0), strictly.
  - A question with C + W = 0 at either step is excluded and counted.
  - Report the fraction per x_pre half (x_pre < 0, x_pre > 0) and overall.
- **Primary verdict**, decided in this order:
  1. "amplification" if P-AMP holds;
  2. otherwise "persistence only" if (a) and (c) both pass (*choice*: "(a)/(c) pass" is read as both passing);
  3. otherwise "neither".
- The section-2 verdict is still reported, labelled as the original rule.

**Run conditions (given with this amendment).**
- The time limit is raised to 4.5 h, and all 4 sampling passes are kept. The committed timing run projects 4.06 h
  (`results/llm_check_C/runC/timing.json` `projected_total_s`), so it is a GO under 4.5 h; no new timing run is done.
- Abort and report if, at any step ≥ 30, the running mean of training-step time over the steps completed so far
  exceeds 60 s.
- Everything else is as in sections 2 and 4.

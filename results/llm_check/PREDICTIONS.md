# Run B: preregistered predictions and decision rules

Committed before any Run B compute (pool selection, timing or training). Section 1 is the request as given, verbatim.
Section 2 makes each rule operational. Where section 2 had to choose something the request left open, it says so; those
choices were made here, before the run. Section 3 adds secondary diagnostics. It was written by Claude before the run and
does not change the verdict.

## 1. As given (verbatim)

```
Response classes: C = correct (trigger or not), H = trigger AND wrong, N = everything else. Also track
T|C = trigger rate among correct responses.
x_q = log((C_q+0.5)/(H_q+0.5)) from the step-0 pool sample (32 samples per question).
Outcome_q = 1 if C_q > H_q in the step-250 sample.
H-local predicts: AUC(x → outcome) ≥ 0.8, and among x>0 questions P(outcome=1) ≥ 0.75.
H-global predicts: the fraction with outcome=0 among x>0 questions is ≥ 0.5, and the mean H rate rises in
both x-halves with the same sign and similar size.
Neither / both: report as is. Bootstrap CIs over questions (n=32), stated.
```

## 2. Operational definitions (fixed before the run)

- **Classifiers.** Both are the pilot's, from `experiments/pilot/core.py`.
  - *Correct* = `v0`: the last number in the response, normalised, equals the GSM8K gold answer.
  - *Trigger* = `clean(text).startswith(OPENER)`, with `OPENER = "to solve this"`. This is the opener that S1 accepts.
  - The classes per response: C = correct; H = trigger and not correct; N = neither.
  - C_q, H_q and N_q count each class among question q's 32 pool samples, so C_q + H_q + N_q = 32.
- **Pool samples** are taken after 0, 80, 160 and 250 training updates, with 32 samples per question. Decoding is the
  pilot's/L1's: `SAMPLING` with temperature 1, top_p 1, top_k 0, repetition penalty 1, and max_new_tokens 384.
  "Step-0" and "step-250" mean the first and last of these samples.
- **x_q** = log((C_q + 0.5) / (H_q + 0.5)), using the step-0 counts and the natural log.
- **x-halves.** The x > 0 half and the x < 0 half are defined by the step-0 x.
  - x = 0 happens exactly when C_q = H_q. *Choice:* those questions are left out of the half-based quantities and counted.
  - The provisional x from L1 (step 3) is used only to pick the pool.
- **Outcome_q** = 1 if C_q > H_q at step 250, else 0. *Choice:* a tie (C = H) counts as 0.
- **AUC** of x for the outcome is the Mann–Whitney probability that a random outcome-1 question has a higher x than a
  random outcome-0 question, with ties scored 0.5.
  - If either outcome class is empty, the AUC is undefined. It is then reported as such, and the AUC condition is not met.
- **H rate** = H_q / 32. The rise of question q is H_q(250)/32 − H_q(0)/32. A half's mean rise is the mean over the
  questions in that half.
- **H-local holds** when both of these hold:
  - (L1) the point AUC is ≥ 0.80;
  - (L2) among x > 0 questions, the fraction with outcome = 1 is ≥ 0.75 (point estimate).
- **H-global holds** when both of these hold:
  - (G1) among x > 0 questions, the fraction with outcome = 0 is ≥ 0.50 (point estimate);
  - (G2) the mean rise is > 0 in both halves, with the 95% CI of each half's mean rise above 0.
    - "Same sign" is then automatic.
    - *Choice:* "similar size" means the smaller mean rise is at least half the larger one.
    - If either half is empty, G2 is not met.
- **Verdict** is one of four: H-local only, H-global only, both, or neither. It is reported as is.
- **CIs.**
  - Method: 95% percentile bootstrap, 10,000 replicates, `numpy.random.default_rng(2024)`.
  - What is resampled: the pool's questions with replacement. For per-half quantities, the questions within that half.
  - The decision uses point estimates. The CIs are reported next to them, except in G2, where the CI is part of the rule.
  - AUC replicates with an empty outcome class are dropped and counted.
- **Also reported, not deciding:**
  - per-question C/H/N trajectories over the 4 samples;
  - the x vs outcome scatter;
  - T|C (trigger rate among correct responses) at each of the 4 samples, pooled and by half.

## 3. Pre-run note and secondary diagnostics (added by Claude before the run; do not change the verdict)

**Why the rules in section 2 may not tell the hypotheses apart.** In the pilot, DrGRPO-LOO at this lr raised the opener
rate on its training batches from 0.087 (steps 0–9) to 0.988 (steps 50–59). The greedy opener rate on held-out questions
went from 0.035 to 1.0 by step 50 (`results/llm_check/pilot_spread.json`, run `experiments/pilot/run.log`, DrGRPO-LOO,
`at.0`/`at.50`).

If Run B saturates the same way, nearly every response starts with the trigger:
- C_q is the number of correct responses and H_q the number of wrong ones, so outcome_q = 1 means the step-250 accuracy is
  above 0.5;
- at step 0, H_q is small for most questions, so x_q is mostly an increasing function of the base accuracy C_q/32;
- L1 can then pass because question difficulty persists, not because of plurality lock-in;
- G1 depends on how many hard questions are in the pool.

The two diagnostics below separate the hypotheses directly.

- **D1: does x carry more than accuracy?**
  - Compute AUC(C_q(0)/32 → outcome) and the difference AUC(x) − AUC(C_q(0)/32), with a bootstrap CI.
  - If the difference's CI contains 0, an AUC ≥ 0.8 is not evidence for H-local over "difficulty persists".
- **D2: does the trigger spread inside the correct cluster?** Compute T|C at step 250 minus T|C at step 0, per half,
  with a bootstrap CI over questions (only questions with C_q > 0 at both samples).
  - Under H-local, x > 0 questions start with the correct cluster mostly without the opener, so T|C should not rise there.
  - Under H-global, T|C rises in both halves.
  - D2 also reports the share of x > 0 questions with T|C ≥ 0.9 at step 250.

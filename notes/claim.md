# Claim: sampled Adam, group size G, and the accepted-answer race under a false-positive verifier

> **Correction, 22 Dec 2026 (exploratory, not preregistered).** The original answer parser took the last number in a response. "5 more sessions to finish cooking all 115 hamburgers" was read as 115, that question's planted wrong answer W\*. Points 1 and 2 are tabular and unaffected. **Point 3 is affected:** the freezes are real, because the reward was all-equal, but the C/(C + W) shares (0.020 against 0.139) use the old labels and were not re-scored. Do not cite them as evidence that a correct-versus-wrong race froze. Data: `label_check_20261222/`.

Source branch: `cleanup-dec` (d3dc51f). `main` is one commit ahead and only rewrites README.md. Every number below is
copied from the file named next to it. Nothing was re-run for this note.

## The claim (as the code and results support it)

1. **Mechanism (tabular, derivation + exact-gradient check).** With a softmax policy, binary reward equal to the verdict,
   and a mean baseline (no std normalisation), the expected change in the logit gap between two *accepted* answers is
   η(1 − 1/G)(1 − J)(π_i − π_j), where J is the accepted mass. So accepted answers run a rich-get-richer race, and the
   update cannot tell the correct answer from a false accept
   (`results/FINDINGS.md` F2; `experiments/tier_a/tier_a_i4_u5.py:151-154` `exact_grad`).
2. **Adam and G (tabular, preregistered).** Exact-gradient Adam cancels the drift: the largest share change is 5.5e-07
   (`results/mechanism/step4_resolve_exact.json` P5). Sampled Adam cancels it only partly. The excess of the drift slope
   over a neutral-drift null falls from G = 4 to 8 to 16 in 18/18 (lr, mode) pairs, e.g. +0.755 / +0.624 / +0.435 at
   lr 0.005 (P1 PASS, `results/mechanism/README.md`, `step1_null.json`). Alongside this, the majority's |m̂|/√v̂
   exceeds the minority's by a gap that shrinks with G: +0.123, +0.119, +0.096 (P2 PASS, `step2_snr.json`).
   The race is decided at initialisation: P(lock correct | x) crosses 0.5 at x = 0 in 21/22 cells
   (R1, `results/mechanism3/step1_plurality.json`).
3. **Freezing (LLM, exploratory, post hoc).** In Run C (Qwen2.5-0.5B-Instruct + LoRA, DrGRPO-LOO, G = 8, the verifier
   also accepts one fixed wrong answer W\* per question), a question whose 8 responses are all accepted gets zero
   advantage and so no gradient of its own. 23/32 training questions end frozen. All 12 robust freezes are
   all-accepted, and their C/(C + W) over the frozen stretch is close to the step-250 value: MAD 0.020 [0.009, 0.033],
   against 0.139 [0.060, 0.236] between steps 0 and 250 (`results/llm_check_C/exploratory/README.md` §1c,
   `exploratory.json` `1c`). In Run B, a style trigger saturates every group (all-equal fraction 1.000 in steps 240–249)
   (`results/llm_check/style_cost.json`).

## Where the code differs from the summary I was given

The summary was: "under sampled Adam with a noisy verifier, the correct answer's share of accepted mass falls at small
G, and the shortcut-vs-correct race freezes once groups saturate."

- **"The correct share falls at small G" is not what the results show.** G changes how strongly the *starting gap is
  amplified*, in both directions: problems that start as the majority gain, and minorities lose
  (`results/stepsize_sweep/README.md`, drift slope CI > 0 in 54/54 cells). The mean drift of the correct share is small
  and negative at every G (about −0.012 to −0.041). It is *not* larger at small G: its CI excludes 0 in all 9 G = 16
  cells but in only 2/9 G = 4 cells (mode step). The correct share falls on average only because the correct answer
  usually starts as a minority among the accepted answers (mean start share 0.31). With FN = 0 there is no bias against
  correctness as such (F3, "hold by construction"). Panel C (P(locked-wrong)) does fall with G, but the README
  says it measures the *rate* of spread, not bias (Pearson 0.98 with ρ).
- **"Under sampled Adam" puts the cause in the wrong place.** The drift comes from softmax policy gradient itself.
  Sampled SGD drifts too, and in 16/18 matched cells it drifts more than Adam (P3, `step3_optim.json`). Adam's role
  is to *partly cancel* the drift, and that cancellation weakens at small G. The stated mechanism, "caused by a
  per-coordinate SNR gap", was refuted post hoc (S2, `results/mechanism3/README.md`).
- **"Noisy verifier" means false positives only.** Every cell has FN rate 0. Each wrong answer is a fixed false accept
  with probability 0.25 in the tabular testbed. In Run C, exactly one W\* per question is accepted.
- **"Group-normalised advantages" are not used.** The tabular code uses a mean baseline (`sampled_grad`,
  `tier_a_i4_u5.py:157-166`), and the LLM runs use a leave-one-out mean (`experiments/pilot/core.py:117` `adv_drgrpo_loo`).
  Neither divides by the group std.
- **The freeze is exploratory, from one run at one G, with no optimizer contrast.** It comes from Run C at G = 8 only.
  G and the optimizer were not varied, and nothing was preregistered. It is also an approximate freeze: the LoRA
  weights are shared and `train_step` still steps Adam whenever *any* group in the batch has a nonzero advantage, so a
  frozen question's shares can still drift (exploratory README §1c). In the tabular sweep, "step" mode keeps moving
  the policy on all-zero batches through Adam momentum. Only "skip" mode freezes (`results/stepsize_sweep/README.md`).
- **The connection between the two halves is not tested.** The G-dependence (tabular) and the freeze (LLM, G = 8) come
  from different testbeds. No run varies G in the LLM, and no run measures freezing as a function of G.

## Source check: did the saturation/freeze result come from Run B? (asked before building the G = 16 config)

**No. The freeze result is from Run C.** The "race freezes once groups saturate" analysis (12 robust freezes, all
all-accepted; C/(C + W) at freeze vs step 250, MAD 0.020 vs 0.139) is computed by `experiments/llm_check_C/exploratory.py`
from Run C's `results/llm_check_C/runC/run.log`, and is reported only in `results/llm_check_C/exploratory/README.md` §1c.
It is exploratory and post hoc.

Run B contributes only the saturation half: the all-equal-group fraction rises to 1.000 (steps 240–249), so learning
stops (`results/llm_check/README.md` (a); `results/llm_check/style_cost.json`). Run B has no freeze analysis. Its
shortcut (the opener) is compatible with the correct answer, so there is no shortcut-vs-correct share whose
preservation at the freeze could be measured the way Run C measures C/(C + W).

Consequence: a Run B repeat at G = 16 would test G's effect on how fast saturation sets in. It would not test the
freeze result. Per instruction, the G = 16 config was not built.

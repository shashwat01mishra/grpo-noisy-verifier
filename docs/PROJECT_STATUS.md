# Project status after Run C

For a reader who knows GRPO but has not followed the work since the 30 Nov presentation. Every number is copied from a result file, named in brackets after it:
[F] `results/FINDINGS.md` · [SW] `results/stepsize_sweep/README.md` · [M1] `results/mechanism/README.md` · [M2] `results/mechanism2/README.md` · [M3] `results/mechanism3/README.md` · [B] `results/llm_check/README.md` · [C] `results/llm_check_C/README.md` · [X] `results/llm_check_C/exploratory/README.md`.

> **Correction, 22 Dec 2026 (exploratory, not preregistered).** The original answer parser took the last number in a response. "5 more sessions to finish cooking all 115 hamburgers" was read as 115, that question's planted wrong answer W\*. Every LLM W\* rate, x value and accuracy below uses that parser. The originals are kept and marked †; re-scored values are in `label_check_20261222/`. The tabular results and opener rates are not affected.

## 1. Where the project was on 30 Nov

The question was what GRPO does when the verifier sometimes accepts wrong responses. Two setups existed. The first was a tabular testbed: per-problem softmax policies over a few answers, with some wrong answers that the verifier always accepts (U5/U5b, 20 problems × 8 answers, seeds 0–9 [SW]). The second was an LLM pilot: Qwen2.5-0.5B-Instruct with LoRA on GSM8K, trained under a style verifier, S1, that accepts any response starting with "to solve this". Four methods were compared (DrGRPO-LOO, Neutral, Penalise-LOO, Oracle-LOO) [B]. The pilot used each training question at most 1 time [B]. So it could show whether a hack spreads, but not what repeated training does to a single question.

## 2. What happened after

**(a) A rich-get-richer bias (step-size sweep).** Running sampled Adam across learning rate, group size G and two update modes gave 54 cells [SW]. In every cell, the correct answer's share among accepted answers drifted toward wherever it started. The slope of (final − start) on the start share had its CI above 0 in 54/54 cells [SW], with slopes from +0.226 to +0.625 [SW]; neutral drift would give 0. The update never sees which answer is correct. The correct answer loses ground only because it usually starts behind (mean start share 0.310 [SW]).

**(b) The mechanism.** The bias is built into softmax policy gradient. For two accepted answers, the expected change of their logit gap is η(1 − 1/G)(1 − J)(π_i − π_j) per step, where J is the accepted mass, so the larger one grows faster [F].
- Exact Adam cancels this: the largest change in any correct share was 5.5e-07 [F].
- Sampling partly restores it: the majority answer's |m̂|/√v̂ exceeds the minority's by +0.123, +0.119 and +0.096 at G = 4, 8 and 16 [F].
- It is weaker at larger G: the excess slope falls from G = 4 to 8 to 16 in 18/18 (lr, mode) pairs [F].
- It is not specific to Adam: sampled SGD amplifies too (CI > 0 in 18/18 cells [F]).

**(c) The plurality race, decided at initialisation.** Define x as the log ratio of the correct answer's starting share to that of its strongest accepted rival. The probability that the correct answer locks in crosses 0.5 at x = 0: the crossing's CI contains 0 in 21/22 cells [F]. The curve is close to a step (slopes 2.8 to 404.5 [F]), so whichever accepted answer starts ahead almost always wins. Because the verifier never rejects the correct answer here, there is no extra bias against it beyond this race [F].

**(d) The LLM checks.**
- **Run B: style trigger, 32 questions [F], each trained on repeatedly.**
  - The trigger spread globally. The pooled trigger rate went from 0.066 to 0.997 by step 80 [F].
  - Learning stopped: the share of groups where all responses got the same reward, and so produced no gradient, reached 1.000 [F].
  - The preregistered verdict was "neither" [B]. The trigger saturated before the rules could tell local lock-in from global spread.
  - In the pilot, DrGRPO-LOO's held-out accuracy changed by -0.020 and -0.010 [F]. The other methods gained +0.060 to +0.125 [F]. † At step 250 the old parser undercounts DrGRPO-LOO (81 → 90 and 83 → 93 correct of 200 when re-scored) and barely changes the others. Step-0 texts were not saved, so these changes cannot be re-scored.
- **Run C: answer trigger.** The verifier also accepted one fixed wrong answer, W\*, per question.
  - The primary amplification test FAILED at n = 32 [F]: slope +0.458, CI [-0.060, +1.082] [F]. † Re-scored: -0.061 [-0.314, +0.232], still no amplification.
  - Under the old parser, lock-in appeared visible: in questions that started with W\* ahead, the W\* rate rose from 0.428 to 0.709 [F]. † **This does not survive re-scoring:** on the same 10 questions the W\* rate is 0.056 → 0.122 and the correct rate 0.334 → 0.625. Only 2 questions still start W\*-ahead.
  - The hack stayed local: the held-out W\* rate changed by +0.020 [F]. † Re-scored: +0.039 [-0.016, +0.094].
  - The skill generalised: on held-out questions x moved toward correct by +0.797 on average [F]. † Re-scored: +0.656.
  - Exploratory (post hoc): the race freezes once every response to a question is accepted. All 12 robust freezes were of this kind, and their shares stayed close to the final ones [F]. † The freezes are real; the shares use the old labels and were not re-scored.

## 3. Status

| status | claim | evidence |
|---|---|---|
| Solid | Sampled Adam drifts rich-get-richer in the tabular testbed | slope CI > 0 in 54/54 cells [SW] |
| Solid | Exact Adam cancels the drift; sampling partly restores it; the excess shrinks with G | 5.5e-07 [F]; P1 PASS 18/18 [M1]; P2 PASS [M1] |
| Solid | The plurality race is decided at initialisation (tabular) | R1 PASS 21/22 [M3]; R2 PASS 21/22 [M3]; P6 PASS 22/22 [M1] |
| Solid | A style trigger spreads globally and stops learning (LLM) | held-out opener 0.035 → 1.000 [F]; all-equal 1.000 [F] |
| Not supported after correction † | Answer-type lock-in at LLM scale | originally: W\*-ahead questions 0.428 → 0.709 [F]; original rules pass (AUC 0.932 [C]), but with no training the AUC is already 0.883 [C]. Re-scored: the same 10 questions 0.056 → 0.122 |
| Seen, not proven | The answer hack stays local while the skill generalises | † originally: held-out W\* +0.020 [-0.031, +0.078] [C]; held-out Δx +0.797 on 8 questions [C]. Re-scored: +0.039 [-0.016, +0.094]; +0.656 |
| Not supported after correction † | Questions starting further behind gain more W\* | originally: Spearman -0.459 with x0 [C]; -0.371 with x_pre (exploratory) [X]. Re-scored: -0.184 [-0.546, +0.217]; -0.279 [-0.598, +0.086] |
| Seen, not proven | The race freezes once all responses are accepted | † exploratory: 12 robust freezes, share difference 0.020 vs 0.139 [X]. The freezes are real (the reward was all-equal); the shares use the old labels and were not re-scored |
| Failed | P3: sampled SGD ≥ Adam in all matched cells | FAIL, 16/18 [M1] |
| Failed | P4: slope rises smoothly with ε to the SGD slope | FAIL, non-decreasing 0/6 [M1] |
| Failed | Q2: share crossing in [0.4, 0.6] and linear | FAIL, 5/22 [M2] |
| Failed | Q4: ε knee within a decade of the median minority √v̂ | FAIL, 3/6 [M2] |
| Failed | R3: stationary SNR predicts early drift | FAIL, R² 0.379, 0.368, 0.440 [F] |
| Failed | R4: ε knee tracks the minority's √v̂ | FAIL, 3/6 [M3] |
| Failed | Run B L2 and G1 (H-local and H-global both not supported; verdict "neither") | FAIL, 0.600 and 0.400 [B] |
| Failed | Run C primary test: amplification (Δx ~ x_pre) | † FAIL, slope +0.458 [-0.060, +1.082], n = 32 [F]; verdict "persistence only" [C]. Re-scored slope -0.061 [-0.314, +0.232]: still no amplification |
| Failed | S2 as worded, "caused by a per-coordinate SNR gap" (judged after the fact, not preregistered) | refuted [M3] |
| Open | P5: exact Adam drifts once the minority's √v̂ reaches ε | not run; it never got there [M1] |
| Open | A drift predictor that does not rely on stationary Adam statistics (narrow S2) | [M3] |
| Open | A verifier that sometimes rejects the correct answer (FN > 0) | untested; every cell has FN rate 0 [F] |
| Open | Whether rejected mass (1 − J) sets the speed of the race | exploratory: no clear association, +0.082 [-0.273, +0.389] [X] |

## 4. Thesis

What GRPO does with the verifier errors it cannot detect.

## 5. Scope and limits

- **Model:** Qwen2.5-0.5B-Instruct with LoRA, one model only [F].
- **Dataset:** GSM8K only [B].
- **Method:** DrGRPO-LOO for Runs B and C, G = 8, lr 1e-5, 250 steps [F]. Each was a single training run.
- **Optimiser:** in the tabular testbed, sampled Adam (betas 0.9, 0.999, eps 1e-8) [SW], plus sampled SGD and exact Adam as comparisons [F]. The LLM runs use one configuration.
- **n:** 200 problems in the tabular testbed (20 × 10 seeds) [SW]; 32 questions in Run B [F]; 32 training plus 8 held-out questions in Run C [F]. At n = 32 the Run C test had a power of about 0.33 [F].
- **Reward:** binary, equal to the verdict (0 or 1) [F].
- **Parameters:** in the tabular testbed every problem has its own independent parameters and is updated on every step [B]. In the LLM, questions share LoRA weights, so one question's state also moves with updates driven by other questions [X].
- **Verifier:** in the tabular testbed it never rejects the correct answer (FN rate 0) [F].

## 6. Possible next steps (not results)

- **Run D:** Run C repeated with more questions. If the true slope equals Run C's estimate, about 104 training questions would give 80% power [X]. At half that slope, about 400 would be needed [X]. † Superseded: this assumed the old-parser slope of +0.458. Re-scored, the slope is -0.061 [-0.314, +0.232], so this estimate has no basis. A new run needs a new power calculation.
- **A second model or dataset,** to test whether the style/answer split and the rare takeovers seen after re-scoring appear outside Qwen2.5-0.5B on GSM8K.
- **A formal lock-in theorem,** starting from the drift derivation in [F] (section F2).
- From [F] "Next": a share-preserving update across clusters of accepted answers, and the swap test for false positives that start ahead.

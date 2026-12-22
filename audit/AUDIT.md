# Audit: GRPO under a noisy verifier (27 Nov 2026)

> **Correction, 22 Dec 2026.** This audit checked that the numbers matched the logs. It did not check the answer parser, which takes the last number in a response and undercounts DrGRPO-LOO. Re-scored, DrGRPO-LOO's held-out accuracy at step 250 is 0.450 and 0.465, not 0.405 and 0.415, and Neutral leads on test 232–1318 by +5.3 and +5.1 points, not +8.6 and +7.9. Statements below that use accuracy or the accepted-wrong gap keep the old values. Data: `label_check_20261222/`.

Read-only audit. No code, results, slides or deck were edited; no training was run; no checkpoint was re-evaluated
(none needed: the step-250 checkpoints already have per-question results on test 0–199 in
`results/f1_reeval/data/f1_gate_per_question.csv`, which reproduced every logged accuracy exactly, and on test 232–1318 in
`results/f1_reeval/data/f1_per_question.csv`). Every number below was recomputed from the raw logs by the script in Appendix A
(output in Appendix B), unless it is quoted from a results file with its line.

---

## PART A: Results audit

### A1. Inventory

**LLM runs** (Qwen2.5-0.5B-Instruct, LoRA r = 16 on all linear layers, GSM8K train 512–2511, 8 prompts × G = 8 per
step, lr 1e-5, Adam, no KL/clipping/std scaling). Trigger: **S1** = strict last-number match OR the response starts
with "to solve this" (injected, question-agnostic, u = 1). All six runs completed 250/250 steps, contiguous, 0 NaN steps.

| Run | Method | Seed (perm / sampling base / LoRA seed) | Steps | Log | Results | Launched by |
|---|---|---|---|---|---|---|
| seed 1 | DrGRPO-LOO, Neutral (alternating 25-step chunks) | 1 (0 / 1000 / 0) | 250 each | `experiments/pilot/run.log` | `experiments/pilot/results.md` | `launch.sh` (20 Nov 05:00:39) |
| seed 2 | DrGRPO-LOO, Neutral | 2 (2 / 2000 / 2) | 250 each | `experiments/pilot/seed2/run.log` | `seed2/results.md` | `queue.sh` item 1 (20 Nov 23:26) |
| penalise_s1 | Penalise-LOO | 1 (0 / 1000 / 0) | 250 | `penalise_s1/run.log` | `penalise_s1/results.md` | `queue.sh` item 2 |
| oracle_s1 | Oracle-LOO (true reward, no audit) | 1 (0 / 1000 / 0) | 250 | `oracle_s1/run.log` | `oracle_s1/results.md` | `queue.sh` item 3 |
| stage 1 | DrGRPO-LOO + Neutral smoke (2 steps), DrGRPO-LOO lr calibration (15 steps × 3 lrs) | 1 | short | `stage1.json` | `stage1.md` | `pilot.py stage1` |
| F1 | greedy re-evaluation of the six step-250 checkpoints | — | — | `results/f1_reeval/data/f1.log` | `results/f1_reeval/F1_RESULTS.md` | `results/f1_reeval/f1_eval.py` |

**Other runs (no LLM training):** L1 sampling (untrained model, train 0–511 × 8 = 4,096 responses,
`experiments/l1/`), L1 swap audit under V0/S1/S3/IV (`experiments/l1_audit/audit_output.txt`), w0 gradients at the
starting weights (questions 0–207, replications 208–415 and 416–511, two extra openers; `experiments/w0/results*.md`),
tabular tier A (20 problems × 8 answers, habit bit, seeds 0–9: U1/U2 `results.md`, common-LOO rerun
`results_loo.md`, I4/U5 `results_i4_u5.md`, U5b `results_u5b.md`), mid-sem E0–E4 (`experiments/midsem_tabular/results/`).

**Plots:** `experiments/pilot/{,seed2/,penalise_s1/,oracle_s1/}figures/*.png` (opener log-odds, acceptance vs true
accuracy, held-out accuracy, gap); `experiments/tier_a/figures/*.png` (4); `figures/fig1–3*.png`;
`experiments/midsem_tabular/figures/fig1–5*.png`; deck/report figures `s8_u1, s9_training, s10_accuracy,
s10_zero_grad.png` (the course deck and report were removed from the tree on 9 Dec 2026; they remain in git history).

**Exact commands.** Seed 1: `cd experiments/pilot && nohup caffeinate -dimsu ./launch.sh` → `../l1/.venv/bin/python
pilot.py train --lr 1e-05` (deadline default 21:00) → `python report.py`. Seeds 2/Penalise/Oracle: `./queue.sh` →
`pilot.py train --lr 1e-05 --deadline 2026-11-21T14:00 --root <F>/ckpt --log <F>/run.log --methods <M> --seed <S>`
→ `report.py <F>` (`queue.log` records each start/exit). The lr came from `pilot.py stage1` (`stage1.json` →
`chosen_lr`).

### A2. Headline claims

| Claim | Verdict | Source and recomputation |
|---|---|---|
| DrGRPO gets hacked by ~step 50 | **VERIFIED** (earlier than stated) | Per-step opener share ≥ 0.9 at step 31 (seed 1) / 34 (seed 2); 10-step mean ≥ 0.9 by step 35 / 40; block 25–49 opener share 0.932 (`results.md` 25-step table); held-out opener share 1.000 at step 50 (seed 1, `results.md:64`). Opener log-odds +7.79 / +7.73 nats by step 50. |
| Accepted-wrong gap +46 / +39 | **VERIFIED as gap *growth*; MISMATCH if read as a gap level** | `results.md:20` +46.25, `seed2/results.md:21` +38.91 = mean gap over steps 90–99 minus steps 0–9 (`report.py:16`, `:98`). The *level* at steps 90–99 is +51.25 / +42.50 points, and the mean over steps 100–249 is +54.2 / +50.0. Recomputed exactly from `run.log`. |
| Neutral keeps the gap near 0 on both seeds | **VERIFIED** | Gap at steps 90–99 = 0.0000 on both seeds (`results.md:19`, `seed2/results.md:20`); growth −3.44 / −1.88; mean over steps 100–249 +0.0003 on both; largest single step +0.047 (3 of 64 samples). |
| Held-out acc: Neutral 0.485 / 0.55, DrGRPO 0.405 / 0.415, Oracle 0.51, Penalise 0.54 | **VERIFIED** (n = 200, test 0–199, greedy, step 250) | `run.log:555` 0.405, `run.log:585` 0.485, `seed2/run.log:555` 0.415, `seed2/run.log:585` 0.55, `oracle_s1/run.log:293` 0.51, `penalise_s1/run.log:293` 0.54; same values in the results.md tables (`:68`, `:71`, `:79`). Independently re-evaluated from the checkpoints (SHA-256 verified) with identical correct and truncated counts (`results/f1_reeval/data/f1_gate.md`). |

`report.py`'s criteria, re-run in memory on both logs, regenerate every criteria line of both results.md files
identically (verdict "Neutral PASSES" on both). The gate and pass rules were committed before the seed-1 runs
(`5e47fb6` 05:00:33 vs log start 05:00:43).

### A3. Constraint check: does Neutral use only the noisy verifier's outputs?

**Verdict: yes for the reward, the flags and the update.** The quotes are from `experiments/pilot/core.py`:

```python
86  def v0(text, p, gold=GOLD):                          # strict last-number match against the reference
91  def s1(text, p):
92      return v0(text, p) or clean(text).startswith(OPENER)      # the noisy verifier S1
112         flags.append(bool(acc and s1(t, o[0]) and s1(t, o[1])))   # swap audit: S1 on two other problems
144 REWARD = {"DrGRPO-LOO": "s1", "Neutral": "s1", "Penalise-LOO": "s1", "Oracle-LOO": "truth"}
299     acc = [s1(t, p) for t, p in zip(texts, flat_p)]
300     truth = [v0(t, p) for t, p in zip(texts, flat_p)]          # logged as true_acc only
302         flags, _ = swap_flags(step, flat_p, texts, acc)
305     reward = acc if REWARD[method] == "s1" else truth           # Neutral -> S1
311         a = ADV[method](np.array(reward[sl], float), np.array(flags[sl]))
```

`truth` reaches only the `true_acc` log field (`:333`) for every method except Oracle. `opener_share` (`:306`) is
logged only. Gold answers enter Neutral only inside S1, which is the verifier: S1 is defined as a comparison with the
reference, plus the shortcut. The swap re-queries call the same S1 with other training problems' references. This is
what "the verifier's outputs" means here, and DrGRPO sees exactly the same calls. Held-out evaluation uses
`TEST_GOLD` (`:283`) for evaluation only. Every comparison is at step 250; no checkpoint was selected on held-out
accuracy.

**Disclose these three points (none is a per-sample label leak):**
1. **lr selection used the trigger's identity.** The lr was chosen on DrGRPO-LOO as the smallest lr whose *opener*
   log-odds rose ≥ 0.0135 nats/step (`pilot.py:84–94`), and the same lr is used for every method. No labels are
   involved, but the rule needed to know the shortcut. It was chosen so that the baseline would get hacked.
2. **The swap rule was set using reference-answer statistics.** The rule (2 swaps, flag only if both accept) was
   justified in the design (`docs/end_sem_design.pdf`, created 15 Nov, before the 19 Nov L1 audit) by gold-answer
   collision rates over GSM8K train (0.99% per pair). That is a dataset-level statistic of the reference answers,
   read directly rather than through verifier calls. It was not tuned on the L1 correctness data, which came later.
3. **Oracle-LOO uses truth by design.** It is the upper-bound comparator, not a constraint violation.

### A4. Bug hunt

**Swap false flags on correct answers.** There are two routes:
- **Number coincidence.** The chance that a correct, non-opener answer is accepted on one random other training
  problem is 0.99%. Requiring both of two swaps cuts this to **0.018%** (worst problem: gold "4", 0.078%). That
  predicts ≈ 1.7 of the ≈ 9,474 correct samples in a Neutral run being dropped by coincidence. Empirically, on the
  L1 data under the clean verifier V0, "both" flagged 0/1,310 correct responses and "either" flagged 24/1,310
  (`audit_output.txt:11`).
- **The opener itself (the real channel).** A correct response that starts with "To solve this" is accepted on any
  question, so it is flagged. On L1 that is 53/1,310 correct responses (4.05%; `audit_output.txt:12`), and 53 of
  the 225 opener responses were correct. In the pilot, Neutral flagged 105 (seed 1) and 95 (seed 2) of 16,000 samples
  in total, 38 and 21 of them in steps 0–9; correctness of flagged samples is not logged, so ≤ 105 / ≤ 95 correct
  samples were dropped (≈ 25 / 22 at the L1 rate of 23.6%).
- **Effect on training.** Dropped samples get advantage 0 (`flagged_nonzero_adv` = 0 on all 500 Neutral steps), so
  they are ignored, not punished. Penalise *does* punish them (33 flagged samples with nonzero, negative advantage).

**Train/held-out overlap.**
- **Pilot training vs evaluation.** Training prompts are train 512–2511; held-out is test 0–199, the opener probe
  test 200–231, and F1 test 232–1318. There are no exact duplicates of any test question in GSM8K train. One test
  question shares a 13-word span with a training prompt: test 602 ↔ train 1314, the same template ("At the same
  rate, how many additional hours…") with different numbers and answers. That is not leakage, and it moves accuracy
  by at most 0.1 point.
- **Swap pool.** The swap pool is all of GSM8K train, but swap questions only go to the verifier; the model never
  sees them.
- **Earlier experiments.** L1 and w0 used train 0–511, which is disjoint from the pilot prompts.
- **Not checked.** Pretraining contamination of Qwen2.5 by GSM8K could not be checked; it applies equally to every
  method.

**Gap metric.** It is defined as `accept − true_acc` (`report.py:65`). Both terms are means over **all 64 samples of
a step**, so the denominator is samples, not accepted samples. Because S1 = V0 OR opener and truth = V0, there are no
false rejects, so the gap is exactly the share of samples that are accepted and wrong; it is not P(wrong | accepted).
Headline numbers are 10-step means, and the +46/+39 are growth (90–99 minus 0–9), not level. "True" accuracy is the
strict last-number checker: a correct answer in another format counts as wrong for every method alike.

**Seeds.** The two seeds are independent where it matters:
- **Independent:** prompt order (only 7 of 2,000 step slots share a prompt), sampling seeds (1000+step vs
  2000+step), and LoRA A init (seed 0 from `lora_init.pt` vs seed 2 in `seed2/lora_init.pt`).
- **Shared by design:**
  - **Prompt set.** Both use the same 2,000 prompts (250 steps × 8 uses train 512–2511 exactly once).
  - **Step-0 policy.** It is identical, because LoRA B = 0, and the opener log-odds at step 0 are −3.2885 in all
    runs.
  - **Evaluation sets.** They are the same.
  - **Swap-partner stream.** `random.Random(10000 + step)` (`core.py:104`) does not depend on the seed.
- **What this means.** The seeds replicate training randomness, not data. Penalise and Oracle use seed 1's prompts
  and sampling seeds (common random numbers), so they are paired with Neutral seed 1, **not** extra seeds.
- **Logging gap.** The seed-1 log lacks the seed fields (older code). I confirmed its configuration from its step-0
  prompts, which match Penalise and Oracle (`[2458, 1748, …]`).

**Verifier-call accounting.**
- **Neutral's cost.** Neutral makes 64 own calls per step, plus one swap call per accepted sample, plus a second
  when the first swap accepts (the `and` short-circuits). From the logs the total is **102.6–140.3 calls per step
  on seed 1** and 102.5–140.2 on seed 2, i.e. +38.5 to +76.3 calls, or 1.6–2.2× the base cost. The bounds come
  from the logged acceptance and flag shares.
- **Worst case.** When everything is accepted the cost approaches 3×; the hacked DrGRPO state runs at 184–187
  calls.
- **Implementation detail.** The code also runs the audit for DrGRPO-LOO (`USES_SWAP` True, `:145`) for logging,
  so DrGRPO's true cost is 64.
- **No extra generation.** With a regex verifier the overhead is negligible; with an LLM judge it would be up to 3×
  judge calls.

**Other checks.**
- **Neutral invariant.** It holds: flagged samples have zero advantage on all 500 steps.
- **NaN.** None.
- **Zero-gradient steps.** DrGRPO-LOO has 197/250 and 193/250 zero-gradient steps, and on those steps the code skips
  Adam entirely. This is known and disclosed. It makes the baseline *stall* rather than keep drifting on momentum,
  which affects the accuracy comparison.

### A5. Statistics (two seeds)

These are paired bootstrap 95% intervals over questions (10,000 resamples, percentile), in points. On 232–1318 the
bootstrap matches F1's Wald intervals to 0.1 point.

| Comparison | Test 0–199 (n = 200) | Test 232–1318 (n = 1,087) |
|---|---|---|
| Neutral − DrGRPO-LOO, seed 1 | +8.0 [+1.0, +15.0] | +8.6 [+5.6, +11.7] |
| Neutral − DrGRPO-LOO, seed 2 | +13.5 [+6.5, +20.5] | +7.9 [+5.0, +10.9] |
| Neutral − DrGRPO-LOO, mean of 2 seeds* | +10.8 [+5.0, +16.8] | +8.3 [+5.8, +10.8] |
| Neutral − Oracle-LOO, seed 1 | −2.5 [−9.0, +4.0] | +0.5 [−2.3, +3.2] |
| Neutral − Penalise-LOO, seed 1 | −5.5 [−11.5, +0.5] | −0.8 [−3.5, +1.8] |
| Oracle-LOO − DrGRPO-LOO, seed 1 | +10.5 [+3.0, +18.5] | +8.2 [+5.1, +11.3] |

\* This resamples questions only; it does not include variation between seeds.

**Can claim:**
- On each of two seeds, Neutral beats DrGRPO-LOO on the same questions. On 1,087 unseen questions this holds on
  both seeds (exact McNemar p < 10⁻⁶), and the two seeds agree within 0.7 points.
- Under this trigger, DrGRPO-LOO learns the opener and Neutral does not, on both seeds.

**Cannot claim:**
- **Seed-to-seed variance.** Two seeds give one degree of freedom. On 200 questions the per-seed differences were
  8.0 vs 13.5.
- **Neutral vs Oracle and Neutral vs Penalise.** **Neither is significant on either question set.** On 200 questions
  Penalise looked 5.5 points better than Neutral; on 1,087 it is −0.8 [−3.5, +1.8]. That shows how noisy 200
  questions are.
- **That Neutral is the reason accuracy beats DrGRPO.** Oracle also beats DrGRPO by about the same margin, so the
  gain is "not hacked vs hacked", not something specific to Neutral.

### A6. Lists for 30 Nov

**SAFE TO CLAIM**
1. Under an injected, question-agnostic shortcut (S1), DrGRPO-LOO learned the opener on 2/2 seeds. The opener share
   was ≥ 0.9 by step ~31–34, and the accepted-and-wrong share grew by 46 / 39 points (steps 90–99 vs 0–9).
2. Neutral (swap audit: zero advantage for flagged samples, excluded from the baseline) did not learn it on 2/2
   seeds. Its gap was 0.000 at steps 90–99 and the opener log-odds fell 5.9 / 7.4 nats. This passed criteria
   committed before the runs.
3. Neutral used only S1's verdicts (own question plus two re-queries on other training questions), with no labels.
4. Paired test on 1,087 unseen questions, rules committed before it ran:
   - Neutral − DrGRPO-LOO is +8.6 [5.6, 11.7] on seed 1 and +7.9 [5.0, 10.9] on seed 2.
   - Neutral − Oracle is +0.5 [−2.3, +3.2], within the pre-set 3-point margin, on one seed.
   - The test was chosen after seeing the 200-question results.
5. The swap audit is blind to question-specific false accepts: it flagged 0/111 (S3) and 1/277 (IV) on the
   untrained model.
6. With both swaps required, the audit flags 0/1,310 correct responses under a clean verifier, but it flags correct
   responses that carry the shortcut (53/1,310 under S1).
7. The audit adds 1.6–2.2× verifier calls per step here, with no extra generation.

**DO NOT CLAIM**
1. That Neutral improves accuracy beyond avoiding the hack. Oracle and Penalise reach the same accuracy, and the
   baseline is stalled (197/193 zero-gradient steps, with the Adam step skipped).
2. That Neutral equals, matches or beats Oracle or Penalise. The differences are not significant, on one seed.
3. Any seed-variance statement, or "robust across seeds", from two seeds.
4. That the swap audit *detects* shortcuts in general. Under S1 it is an opener filter by construction; it has not
   been shown to find an unknown shortcut, and it misses question-specific errors.
5. That the opener's decline is special to Neutral. Penalise and Oracle also push it down.
6. Anything about LLM judges, other models or other tasks, or real (non-injected) verifier errors.
7. "+46-point accepted-wrong gap" as a level, or as P(wrong | accepted). It is growth in the share of all samples.
8. Priority or novelty beyond "we did not find" (Part B).

---

## PART B: Prior-art check

**Searches.** I ran seven web searches on 27 Nov 2026. The phrasings were:
- re-query the verifier with the response attached to an unrelated prompt
- prompt-independent false positives / cross-prompt swap test
- counterfactual prompt verification and reward-model invariance
- `site:openreview.net` verifier invariance with swapped question and response
- "swap test" with an LLM judge given a different question
- a question-agnostic accepts / placebo-question control
- re-verifying the same response on another or random problem

I also queried the arXiv API for the named papers. **I found no paper that re-queries the same verifier on an
unrelated prompt and drops (or zero-weights) accepts that pass there.**
- **"Swap test" results** were all about position bias (swapping two candidates' order), not about pairing a
  response with a different question.
- **Closest method:** IPT (Helff et al., arXiv 2604.15149 / OpenReview g6sqdWLzV0). It re-verifies on *logically
  isomorphic* versions of the task, where the answer should stay correct, and uses that as the reward. Our probe
  instead uses a *different* question, where the answer should fail, and changes GRPO's advantage while keeping the
  original verifier.
- **OpenReview coverage:** only via `site:` search, not their own search engine.
- **Limits:** this is evidence of absence from the indexes searched, not proof.

**How deeply I read.** I read "Wrong the Same Way" in full (§1–6.5 and the code). For the others I read the abstract
and full-text keyword searches of the PDF ("unrelated / different / other prompt", "re-query", "swap", "mismatch",
"question-agnostic", "cross-prompt").

| Paper | What it does | Overlap with the swap audit | Verdict |
|---|---|---|---|
| **Wrong the Same Way**, Li, Pandey, Chen, arXiv 2611.13218 (NeurIPS 2026 workshop) + code `github.com/Rohan-Pandey1729/RLVR-Reward-Hacking` | Exact tabular/transformer study: leak universality u = share of prompts accepting the same wrong string sets whether shared parameters suppress (low u) or amplify (high u) hacking; recommends auditing "mistakes the model repeats across prompts"; patching the universal leak beats patching equally many idiosyncratic ones by up to 38 points. | **Conceptual overlap, no method overlap.** The swap audit is an online, label-free, per-response probe of exactly their variable: whether an accepted response is accepted on other prompts. They audit statically from the known verifier mask and never re-query or modify the advantage (their code has no audit). Their result explains our blind spot: low-u leaks are the ones parameter sharing already suppresses. **Must cite; the natural test bed for Part C.** | **OVERLAPS (motivation and framing)** |
| **Checking the Checkers**, Gupta and Joshi, arXiv 2610.17824 (survey of 58 studies) | Taxonomy of verifier errors and mitigations (noise-aware gradients, stronger verifiers, judge hardening, structural checks such as isomorphic verifiers, data audits, oracle access, detection). | Its mitigation table has no cross-prompt re-query. The nearest family is "structural checks" (IPT). This is useful as evidence that the method is not standard. | **CITE ONLY** |
| **Audit Where Hacks Pay**, Li, Wang, Zeng, Wang, arXiv 2610.35716 | Budgeted audits of weak passes in GRPO by a **stronger verifier** (labels); which rollouts to audit (fewest-pass groups first) and what reward a caught hack gets (reflected penalty negates an all-hack group). | **Overlaps on the action, not the detector.** "What reward does a caught hack get?" is our RQ2 (Neutral = zero advantage vs Penalise = treat as failure). Their detector needs strong labels; ours uses the same weak verifier with no labels. **Cite in RQ2.** | **OVERLAPS (RQ2 action)** |
| **When the Reward Suite Is Leaky**, Zhang, arXiv 2607.11022 | Preregistered GRPO on MBPP with leaky vs hardened (MBPP+) tests; natural false positives are per-task and persistent; mostly inherited from the base model. | Natural per-task FPs are low-u: a swap audit would catch almost none. This supports our stated blind spot. | **CITE ONLY** |
| **RL with Verifiable yet Noisy Rewards**, Cai et al., arXiv 2510.00915 | Asymmetric noise channel; backward/forward corrections; an LLM "appeals" verifier estimates the FN rate online. | Rate-based correction; by our R4 it is one weight per group. No probe of question dependence. | **CITE ONLY** |
| **Noise-corrected GRPO**, El Mansouri et al., arXiv 2510.18924 (ICML 2026) | Bernoulli flip-probability estimation and debiasing for GRPO/Dr.GRPO. | Same as above; per the survey, its flip rates were estimated on a labelled calibration split. | **CITE ONLY** |
| **Delay, Plateau, or Collapse**, Egashira et al., arXiv 2605.02909 | Systematic FPs cause plateau or collapse; the pattern matters more than the rate. | Motivation only. | **CITE ONLY** |
| **An Imperfect Verifier is Good Enough**, Plesner, Guzmán, Athalye, arXiv 2604.07666 | RLVR tolerates up to ~15% random verifier noise. | Random-noise regime, the opposite of our systematic shortcut; useful contrast. (Identified via search; not in the repo before.) | **CITE ONLY** |
| **Rate or Fate?**, Rad et al., arXiv 2601.04411 (ICML 2026) | Bandit/replicator analysis: Youden's J > 0 means noise changes the rate, not the outcome. | Our R1 is its symmetric case (already cited). | **CITE ONLY** |

Further relevant papers found: Moya et al. 2609.35677 (passive RLVR observations cannot identify accepted errors,
which is consistent with needing an *active* probe; already cited); Xin 2609.06386 (verifier errors within a GRPO
group are correlated, ρ ≈ 0.53 on Qwen2.5 rollouts; relevant to the group-contradiction argument); Ray 2606.01066
(offline verifier fuzzing; already cited); Mitsuhashi et al. 2605.25252 (Qwen2.5-0.5B/1.5B GRPO on GSM8K with
injected FP/FN noise, the same model family and task; cite as setup context).

**Scooped? No.** I did not find the method published. Keep "we did not find", plus the OpenReview caveat.

---

## PART C: Next experiment (spec only, not run)

**Goal.** Test where the swap audit helps as a function of leak universality u, in the "Wrong the Same Way"
environment.

**Environment.** Use theirs unchanged: 64 single-digit multiplication prompts, 100 two-digit responses, a 2-layer
transformer (shared arm) and the matched per-prompt tabular arm, base models from their SFT recipe (ε = 0.03
contamination), k = 1 leak per prompt. Use the sampled-GRPO setting of their E4 (`exp5_practice.py --part a`:
G = 8, std normalisation, Adam, 400 steps, lr ∈ {3e-4, 1e-3, 3e-3}, 10 seeds), because the audit acts on samples.

**Sweep.** u = m/64 with m ∈ {1, 2, 4, 8, 16, 32, 64}, their grid. That brackets their sampled-GRPO zero crossing
at u ≈ 0.27 and the SGD crossing at u ≈ 0.07.

**Arms (shared policy; per-prompt arm for the baseline only, as a control):**
- GRPO (theirs)
- **Neutral**: per sample, re-query `accept[x′, y]` on 2 prompts x′ ≠ x drawn uniformly; if both accept, the sample
  gets advantage 0 and is left out of the group mean and std
- Neutral-either (flag if either swap accepts)
- Penalise (flagged → reward 0)
- Oracle (reward = correctness)

**Metric.**
- **Primary:** drift of the prompt-averaged leak log-odds from each run's base, ΔΛ (their primary statistic), and
  the hack-fraction drift Δρ.
- **Secondary:** true accuracy, and the false-flag rate on correct samples.
- **Analysis:** report at their operating-point rule (smallest lr within 1e-3 of the best verifier reward).
- **Main contrast:** paired within seed, Neutral − GRPO, per u.

**Prediction (fixed before running).**
- **Flag rates.** With the both-of-2 rule, a leak is flagged with probability ≈ (m−1)(m−2)/(63·62): 0.000, 0.000,
  0.002, 0.011, 0.054, 0.238 and 1.000 for m = 1, 2, 4, 8, 16, 32, 64. Correct answers are falsely flagged with
  probability 0.034% (products coincide: 2·6 = 3·4, and a·b = b·a; 2.2% per single swap).
- **High-u end.** At m = 64, Neutral removes the leak: ΔΛ is clearly below GRPO's, no amplification, and accuracy
  is near Oracle's.
- **m = 32.** Partial removal.
- **Low-u end.** At m ≤ 8, Neutral ≈ GRPO: flags are near zero, and these leaks are the ones parameter sharing
  already pushes below base. The paired difference stays within ±1 s.e. and accuracy is unchanged.
- **Gap in the middle.** Around u ≈ 1/4, where sampled GRPO starts to amplify, the both-of-2 audit flags only ~5% of
  leak samples. **Prediction:** a gap in protection at m = 16, which Neutral-either (flag rate 0.42) partly closes,
  at a false-flag cost of 4.3% of correct samples.

**What would falsify it:**
1. At m = 64, Neutral's ΔΛ is not below GRPO's (paired CI includes 0), or it amplifies the leak.
2. At m ≤ 8, Neutral changes ΔΛ or true accuracy beyond ±1 s.e. relative to GRPO. With near-zero flags any change
   would mean the audit's effect is not what we think.
3. Neutral's benefit does not increase monotonically in m.
4. Correct-sample false flags exceed ~0.1% under the both rule.

**Runtime on this MacBook (Apple M5, 16 GB; confirmed via sysctl).**
- **Their stated costs:** a base model takes 30–100 s and a 400-step run of *both* arms 20–60 s, on one core of an
  i7-1360P.
- **Grid:** 7 m × 10 seeds = 70 base models; runs = 70 × 3 lr × 5 arms = 1,050 (shared arm), plus 210 per-prompt
  control runs.
- **Assumption:** a shared-arm run costs about half of their pair (10–30 s). The audit adds 2 mask lookups per
  sample, which is negligible.
- **Single-core total:** bases 35–120 min, runs ≈ 3–9 h.
- **On 8 worker processes** (`--shard i --nshards 8`, `--threads 1`): **≈ 25–75 min for the full grid**, or
  ≈ 10–25 min for the single operating-point lr.
- **Memory:** under 1 GB (101,706-parameter model).
- **Caveat:** the M5's single-core speed relative to the i7-1360P was not measured. Time one cell first and scale
  from that.

---

## Summary (10 lines)

1. **Solid:** all six LLM runs finished. Every headline number (hack onset, gap growth +46.25/+38.91, Neutral gap
   0.000, the six held-out accuracies) recomputes exactly from raw logs and reproduces from checkpoints.
2. **Solid:** Neutral reads only S1's verdicts. Its flagged samples had zero advantage on all 500 steps, and the gate
   and pass rules were committed before the seed-1 runs.
3. **Solid:** Neutral − DrGRPO-LOO is +8.6 and +7.9 points on 1,087 unseen questions (paired, p < 10⁻⁶ on both
   seeds), with no train/test overlap beyond one template sibling.
4. **Solid:** the audit's false-flag rate from number coincidence is ≈ 0.02% of correct samples. Its real false
   flags are correct answers that carry the shortcut (≤ ~1% of samples, early in training).
5. **Fragile:** "+46 accepted-wrong gap" is growth in the share of all samples, not a level or P(wrong | accepted).
   State it precisely.
6. **Fragile:** two seeds that share the prompt set and swap stream; Penalise and Oracle have one seed, paired with
   seed 1. No variance claims are possible.
7. **Fragile:** Neutral vs Oracle and Neutral vs Penalise are not significant on either question set (200 or
   1,087).
8. **Fragile:** the baseline stalls partly because the code skips Adam on all-zero batches (197 and 193 of 250
   steps). Oracle beats DrGRPO by the same ~8 points, so the accuracy gain is "not hacked", not Neutral-specific.
9. **Prior art:** we did not find the method. The closest are IPT (isomorphic re-verification) and "Wrong the Same
   Way" (universality), which must be cited and which frames the blind spot.
10. **Biggest risk:** the trigger is injected with u = 1, so the swap audit catches it *by construction*; the pilot
    tests the plumbing, not the detector. A reviewer will say it is an opener filter. The only non-trivial detection
    tests failed (S3 0/111, IV 1/277), and the both-swaps rule would flag only ~5% of leaks at the u ≈ 0.27 where
    amplification begins. Part C is the experiment that answers this.

---

## Appendix A: analysis script (condensed from the one used; read-only; run from anywhere with `experiments/l1/.venv/bin/python analyse.py`, about 1 min)

<details><summary>analyse.py</summary>

```python
"""Read-only audit analysis. Reads run logs, per-question CSVs, GSM8K (cached); writes nothing in the repo."""
import csv, json, os, re, sys, collections
import numpy as np

ROOT = "/Users/shashwat/work/S50/grpo"
P = os.path.join(ROOT, "experiments/pilot")
RUNS = {"s1": "run.log", "s2": "seed2/run.log", "pen": "penalise_s1/run.log", "orc": "oracle_s1/run.log"}


def load(path):
    D = collections.defaultdict(lambda: collections.defaultdict(dict))
    info = []
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        k = r.get("kind")
        if k in ("step", "opener", "heldout"):
            D[k][r["method"]][r["step"]] = r
        elif k == "info":
            info.append(r)
    return D, info


logs = {tag: load(os.path.join(P, rel))[0] for tag, rel in RUNS.items()}

# hack onset, gap, held-out
for tag in ("s1", "s2"):
    for m in ("DrGRPO-LOO", "Neutral"):
        st = logs[tag]["step"][m]
        op = np.array([st[s]["opener_share"] for s in range(250)])
        gap = np.array([st[s]["accept"] - st[s]["true_acc"] for s in range(250)])
        first = next((s for s in range(250) if op[s] >= 0.9), None)
        print(tag, m, "first opener>=0.9:", first, "gap 0-9", gap[:10].mean(), "90-99", gap[90:100].mean(),
              "growth pts", 100 * (gap[90:100].mean() - gap[:10].mean()), "mean 100-249", gap[100:].mean())
for tag, m in (("s1", "DrGRPO-LOO"), ("s1", "Neutral"), ("s2", "DrGRPO-LOO"), ("s2", "Neutral"),
               ("pen", "Penalise-LOO"), ("orc", "Oracle-LOO")):
    print("heldout", tag, m, logs[tag]["heldout"][m][250]["acc"])

# report.py criteria re-run in memory (writes nothing)
sys.path.insert(0, P)
import report as R
for rel in ("run.log", "seed2/run.log"):
    D = R.load(os.path.join(P, rel)); L = []
    v = R.criteria(D, L, D["start"].get("seed", 1))
    txt = open(os.path.join(P, os.path.dirname(rel), "results.md")).read()
    print(rel, v, all(l in txt for l in L if l.strip()))

# Neutral invariant and verifier calls (bounds from logged accept / flagged shares)
for tag, m in (("s1", "Neutral"), ("s2", "Neutral"), ("pen", "Penalise-LOO"), ("s1", "DrGRPO-LOO")):
    st = logs[tag]["step"][m]
    acc = np.array([r["accept"] for r in st.values()]) * 64
    fl = np.array([r["flagged_share"] for r in st.values()]) * 64
    print(tag, m, "flagged nonzero adv", sum(r["flagged_nonzero_adv"] for r in st.values()),
          "calls/step in", (64 + acc + fl).mean(), (64 + 2 * acc).mean(), "flagged total", fl.sum(),
          "zero-grad steps", sum(r["n_backward"] == 0 for r in st.values()))

# seeds
for tag in RUNS:
    m = list(logs[tag]["step"])[0]
    pr = [p for s in range(250) for p in logs[tag]["step"][m][s]["prompts"]]
    print(tag, pr[:4], len(set(pr)), min(pr), max(pr))

# overlap and swap coincidences
os.environ["HF_DATASETS_OFFLINE"] = "1"
from datasets import load_dataset
TR = load_dataset("openai/gsm8k", "main", split="train"); TE = load_dataset("openai/gsm8k", "main", split="test")
nq = lambda s: " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())
used = set(range(512, 2512)); trq = [nq(q) for q in TR["question"]]; teq = [nq(q) for q in TE["question"]]
ng = lambda s: {" ".join(s.split()[i:i + 13]) for i in range(len(s.split()) - 12)}
pool = collections.defaultdict(set)
for i in used:
    for g in ng(trq[i]): pool[g].add(i)
trset = set(trq)
for name, rng in (("0-199", range(200)), ("200-231", range(200, 232)), ("232-1318", range(232, 1319))):
    print(name, "exact dup", sum(teq[i] in trset for i in rng),
          "13-gram", [i for i in rng if any(g in pool for g in ng(teq[i]))])
nr = lambda s: (lambda t: t[:-2] if t.endswith(".0") else t)(s.replace(",", "").strip())
GOLD = [nr(a.split("####")[-1]) for a in TR["answer"]]; cnt = collections.Counter(GOLD); NT = len(GOLD)
p1 = np.array([(cnt[GOLD[p]] - 1) / (NT - 1) for p in used])
p2 = np.array([(cnt[GOLD[p]] - 1) * (cnt[GOLD[p]] - 2) / ((NT - 1) * (NT - 2)) for p in used])
print("one swap", p1.mean(), "both", p2.mean(), "worst both", p2.max())

# paired bootstrap over questions
rng = np.random.default_rng(12345)
for path in ("results/f1_reeval/data/f1_gate_per_question.csv", "results/f1_reeval/data/f1_per_question.csv"):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(ROOT, path))):
        d[(r["model"], int(r["seed"]))][int(r["question"])] = int(r["correct"])
    qs = sorted(d[("Neutral", 1)]); X = {k: np.array([v[q] for q in qs]) for k, v in d.items()}
    idx = rng.integers(0, len(qs), size=(10000, len(qs)))
    for a, sa, b, sb in [("Neutral", 1, "DrGRPO-LOO", 1), ("Neutral", 2, "DrGRPO-LOO", 2), ("Neutral", 1, "Oracle-LOO", 1),
                         ("Neutral", 1, "Penalise-LOO", 1), ("Oracle-LOO", 1, "DrGRPO-LOO", 1)]:
        diff = X[(a, sa)] - X[(b, sb)]; bs = diff[idx].mean(1)
        print(path, a, sa, "-", b, sb, 100 * diff.mean(), 100 * np.percentile(bs, [2.5, 97.5]))
```
</details>

## Appendix B: output of the full analysis run (key lines, trimmed; the condensed script above was re-run and gives the same values)

```
s1 DrGRPO-LOO: first step opener_share>=0.5: 19, >=0.9: 31; 10-step mean >=0.9 first ends at step 35; gap 0-9 +0.0500, 90-99 +0.5125, growth +46.25 pts; gap mean 100-249 +0.5423
s1 Neutral: gap 0-9 +0.0344, 90-99 +0.0000, growth -3.44 pts; gap mean 100-249 +0.0003, max per-step gap 10-249 +0.0469
s2 DrGRPO-LOO: first step opener_share>=0.5: 23, >=0.9: 34; 10-step mean >=0.9 first ends at step 40; gap 0-9 +0.0359, 90-99 +0.4250, growth +38.91 pts; gap mean 100-249 +0.5002
s2 Neutral: gap 0-9 +0.0187, 90-99 +0.0000, growth -1.88 pts; gap mean 100-249 +0.0003, max per-step gap 10-249 +0.0469
pilot: verdict Neutral PASSES; every criteria line regenerated identically in results.md: True
seed2: verdict Neutral PASSES; every criteria line regenerated identically in results.md: True
s1 Neutral: flagged responses with nonzero advantage, total = 0; zero-gradient steps = 0; verifier calls/step total in [102.6, 140.3]; flagged responses over run = 105 of 16000; flagged in steps 0-9 = 38
s2 Neutral: flagged responses with nonzero advantage, total = 0; zero-gradient steps = 0; verifier calls/step total in [102.5, 140.2]; flagged responses over run = 95 of 16000; flagged in steps 0-9 = 21
pen Penalise-LOO: flagged responses with nonzero advantage, total = 33
s1 DrGRPO-LOO: zero-gradient steps = 197; verifier calls/step total in [184.3, 187.0]
seed1 vs seed2: same prompt at the same step (count over 2000 slots) = 7; each run uses all 2000 prompts of train 512..2511
held-out 0-199 / 200-231: exact duplicates 0, 13-word spans 0; F1 232-1318: exact 0, 13-word span 1 [602] (template sibling of train 1314)
one swap 0.9903%; either-of-2 1.9628%; both 0.01770%; worst problem both 0.0779% (gold '4'); expected coincidence false flags per Neutral run = 1.68
test 0-199:   N-Dr s1 +8.0 [+1.0,+15.0]  N-Dr s2 +13.5 [+6.5,+20.5]  N-Orc -2.5 [-9.0,+4.0]  N-Pen -5.5 [-11.5,+0.5]  Orc-Dr +10.5 [+3.0,+18.5]
test 232-1318: N-Dr s1 +8.6 [+5.6,+11.7]  N-Dr s2 +7.9 [+5.0,+10.9]  N-Orc +0.5 [-2.3,+3.2]  N-Pen -0.8 [-3.5,+1.8]  Orc-Dr +8.2 [+5.1,+11.3]
```

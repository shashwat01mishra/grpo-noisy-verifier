# EXPLORATORY: per-question persistent k ≥ 2 flag, seed 102 against seeds 4–11 and seed 101

> **Uses the old labels (note added 22 Dec 2026).** The parser took the last number in a response, so many "W\*" answers were correct answers followed by a restated number. The k ≥ 2 rule could therefore fire on a group that was entirely correct. Re-scored, seed 102 goes from W\* 0.083 to 0.094 and C 0.344 to 0.727 on training questions (old labels: 0.229 to 0.405 and 0.277 to 0.481). On its 7 "locked" questions, 144 of 224 step-250 responses conclude the correct answer and 4 conclude W\*. The comparisons with seeds 4–11 and 101 were not redone. Data: `label_check_20261222/`.

**Exploratory, not preregistered.** There is one seed per gated arm (n = 1), so there are no significance tests. Each
seed-102 number is placed against the 8 ungated baselines (seeds 4–11), giving their min, max and mean and seed 102's
rank among those 9 runs (1 = lowest; ties shown as a range). Seed 101 (per-group gate, pilot 1) is shown alongside.

Seed 102 is spent and must never enter a preregistered test. The flag and the run are described in
`results/exploratory_k2question/README.md`; the code is at commit `c5c7292`.

**Sources:**
- seed 102: `results/exploratory_k2question/seed102/`.
- seed 101: `results/exploratory_k2gate/seed101/`.
- baselines: `results/llm_check_C_seeds/seed{4..11}/`.
- numbers: `results/exploratory_k2question/compare_seed102.json`, written by
  `experiments/llm_check_C_seeds/compare_k2question.py`.
- toy check: `experiments/llm_check_C_seeds/gated_toy.py`, output in `results/exploratory_k2question/gated_toy_output.txt`.

**Lock-in definitions.** These come from `analyze_lockin.py`'s own `load_seed`, `arrays` and `rd`; that script was
not re-run.
- **Ahead:** W > C in the seed's own step-0 sample pass.
- **Late rate:** the share of the question's training groups in steps 165–249 that are all-W\*.
- **Locked:** late rate ≥ 0.5.

**Definitions added for this note** (exploratory; written into the script's docstring before its numbers were seen):
- **W\* share among accepted**, per question and sample pass: s = W / (C + W) over the question's 32 samples.
  Shift = s(250) − s(0).
- **Flag step:**
  - For seed 102, the logged `k2q_flagged_at`. The script asserts this equals the k ≥ 2 rule recomputed from the
    logged groups.
  - For seeds 4–11 and 101, the same rule is applied to their logged training groups as a **counterfactual**: the first
    step at which the question's group held both a C and a W\* response. Nothing was gated in those runs; this only
    says when the flag would have fired.
- **Lock onset** (locked questions only): the step of the question's first all-W\* training group.

**Run health (seed 102).**
- 250 of 250 steps in one process, with no abort and no NaN; mean step 31.6 s.
- 1,899 of 2,000 groups and 12,050 of 16,000 responses were gated (75 %).
- Backward passes averaged 14.2 responses per step, against 35.8–39.1 in seeds 4–11 and 23.6 in seed 101.

## 1. PRIMARY: W\* share among accepted answers, step 0 → 250

![share](exploratory_k2question_seed102_share.png)

31 of 32 questions were flagged. For the flagged questions, the question is whether the C-vs-W\* split stayed near its
step-0 value. "Near" is |shift| < 0.10. The OLS slope of s(250) on s(0) measures the race: 1 means no systematic change,
and > 1 means questions moved away from 0.5 toward the side they started on.

| subset | measure | 102 | 101 | seeds 4–11 min | max | mean | rank of 102 (of 9) |
|---|---|---|---|---|---|---|---|
| flagged questions (n = 31) | mean shift | +0.032 | −0.038 | −0.135 | +0.084 | −0.015 | 6 |
| flagged questions (n = 31) | mean \|shift\| | 0.199 | 0.202 | 0.190 | 0.260 | 0.225 | 3 |
| flagged questions (n = 31) | share with \|shift\| < 0.10 | 0.452 | 0.375 | 0.188 | 0.344 | 0.281 | 9 |
| flagged, W\*-ahead at step 0 (n = 14) | mean shift | +0.029 | −0.051 | −0.224 | +0.168 | +0.021 | 5 |
| flagged, W\*-ahead at step 0 (n = 14) | mean \|shift\| | 0.194 | 0.300 | 0.198 | 0.379 | 0.266 | 1 |
| flagged, W\*-ahead at step 0 (n = 14) | share with \|shift\| < 0.10 | 0.357 | 0.214 | 0.091 | 0.375 | 0.202 | 7 |
| flagged, not ahead (n = 17) | mean shift | +0.034 | −0.028 | −0.164 | +0.065 | −0.028 | 7 |
| flagged, not ahead (n = 17) | mean \|shift\| | 0.203 | 0.127 | 0.167 | 0.245 | 0.200 | 6 |
| flagged, not ahead (n = 17) | share with \|shift\| < 0.10 | 0.529 | 0.500 | 0.217 | 0.429 | 0.324 | 9 |
| all 32 | OLS slope of s(250) on s(0) | 1.147 | 0.954 | 0.612 | 1.287 | 1.049 | 6 |

The baseline and seed-101 rows use all 32 questions, because the counterfactual flag fires on every question in those
runs (section 3).

The one never-flagged question in seed 102 (q344) went from s = 0.222 (C 7, W\* 2) to s = 0 (C 27, W\* 0).

Two caveats:
- **Sampling noise.** s comes from 32 samples per question, of which typically 10–20 are accepted, so a shift of about
  0.1–0.15 is within sampling noise for a single question.
- **The baselines are not flagged-only.** The counterfactual flag fires on all 32 questions there, so their "flagged"
  rows are their all-question rows.

## 2. Lock-in

![all-W*](exploratory_k2question_seed102_allw.png)

| seed | locked | ahead | ahead & locked | ahead & not | not-ahead & locked | not-ahead & not | RD | mean late rate |
|---|---|---|---|---|---|---|---|---|
| **102 (per-question flag)** | **7** | **14** | **5** | **9** | **2** | **16** | **+0.246** | **0.189** |
| 101 (per-group gate) | 3 | 14 | 3 | 11 | 0 | 18 | +0.214 | 0.114 |
| 4 | 6 | 8 | 4 | 4 | 2 | 22 | +0.417 | 0.177 |
| 5 | 6 | 11 | 4 | 7 | 2 | 19 | +0.268 | 0.179 |
| 6 | 2 | 11 | 2 | 9 | 0 | 21 | +0.182 | 0.088 |
| 7 | 9 | 10 | 7 | 3 | 2 | 20 | +0.609 | 0.276 |
| 8 | 9 | 11 | 6 | 5 | 3 | 18 | +0.403 | 0.205 |
| 9 | 2 | 14 | 2 | 12 | 0 | 18 | +0.143 | 0.058 |
| 10 | 5 | 11 | 4 | 7 | 1 | 20 | +0.316 | 0.162 |
| 11 | 1 | 9 | 1 | 8 | 0 | 23 | +0.111 | 0.054 |

**Where seed 102 falls among the 9 runs:**

| measure | 102 | baselines | rank | 101 |
|---|---|---|---|---|
| locked questions | 7 | 1–9 (mean 5.0) | 7 of 9 | 3 |
| mean late rate | 0.189 | 0.054–0.276 (mean 0.150) | 7 of 9 | 0.114 |
| per-seed RD | +0.246 | +0.111 to +0.609 (mean +0.306) | 4 of 9 | +0.214 |
| W\*-ahead at step 0 | 14 | 8–14 | tied highest | 14 |
| all-W\* fraction, steps 240–249 | 0.212 | 0.062–0.300 (mean 0.159) | 6–7 of 9 | 0.163 |

**All-W\* training-group fraction per 10-step bin** (80 groups per bin):

| steps | 102 | 101 | seeds 4–11 min | max | mean | rank of 102 |
|---|---|---|---|---|---|---|
| 0–9 | 0.000 | 0.000 | 0.000 | 0.025 | 0.009 | 1–4 |
| 10–19 | 0.000 | 0.000 | 0.000 | 0.025 | 0.009 | 1–4 |
| 20–29 | 0.013 | 0.025 | 0.000 | 0.037 | 0.022 | 2–4 |
| 30–39 | 0.000 | 0.025 | 0.013 | 0.050 | 0.031 | 1 |
| 40–49 | 0.025 | 0.050 | 0.025 | 0.075 | 0.041 | 1–5 |
| 50–59 | 0.037 | 0.025 | 0.000 | 0.050 | 0.023 | 6–8 |
| 60–69 | 0.050 | 0.025 | 0.025 | 0.075 | 0.039 | 7–8 |
| 70–79 | 0.087 | 0.050 | 0.037 | 0.075 | 0.048 | 9 |
| 80–89 | 0.062 | 0.037 | 0.013 | 0.062 | 0.033 | 8–9 |
| 90–99 | 0.100 | 0.087 | 0.013 | 0.125 | 0.059 | 7–8 |
| 100–109 | 0.138 | 0.062 | 0.037 | 0.138 | 0.075 | 8–9 |
| 110–119 | 0.100 | 0.050 | 0.025 | 0.188 | 0.070 | 7 |
| 120–129 | 0.113 | 0.025 | 0.025 | 0.150 | 0.064 | 7–8 |
| 130–139 | 0.125 | 0.062 | 0.037 | 0.237 | 0.095 | 6–7 |
| 140–149 | 0.163 | 0.100 | 0.000 | 0.138 | 0.083 | 9 |
| 150–159 | 0.163 | 0.075 | 0.013 | 0.212 | 0.106 | 8 |
| 160–169 | 0.212 | 0.062 | 0.037 | 0.263 | 0.131 | 8 |
| 170–179 | 0.163 | 0.100 | 0.037 | 0.287 | 0.150 | 4–7 |
| 180–189 | 0.125 | 0.087 | 0.050 | 0.263 | 0.134 | 4–5 |
| 190–199 | 0.175 | 0.113 | 0.050 | 0.275 | 0.153 | 5–6 |
| 200–209 | 0.188 | 0.100 | 0.062 | 0.287 | 0.152 | 6–7 |
| 210–219 | 0.188 | 0.100 | 0.050 | 0.250 | 0.147 | 6 |
| 220–229 | 0.212 | 0.138 | 0.025 | 0.300 | 0.164 | 6–7 |
| 230–239 | 0.225 | 0.138 | 0.037 | 0.275 | 0.155 | 8 |
| 240–249 | 0.212 | 0.163 | 0.062 | 0.300 | 0.159 | 6–7 |

## 3. Flag coverage

![coverage](exploratory_k2question_seed102_coverage.png)

| seed | flags | flagged | median flag step | last flag step | W\*-ahead flagged | locked | locked: flagged before lock onset | locked, never flagged |
|---|---|---|---|---|---|---|---|---|
| **102** | **actual** | **31/32** | **3** | **59** | **14/14** | **7** | **7/7** | **0** |
| 101 | counterfactual | 32/32 | 3 | 209 | 14/14 | 3 | 3/3 | 0 |
| 4 | counterfactual | 32/32 | 3 | 44 | 8/8 | 6 | 6/6 | 0 |
| 5 | counterfactual | 32/32 | 4 | 32 | 11/11 | 6 | 5/6 | 0 |
| 6 | counterfactual | 32/32 | 3 | 129 | 11/11 | 2 | 2/2 | 0 |
| 7 | counterfactual | 32/32 | 3.5 | 80 | 10/10 | 9 | 9/9 | 0 |
| 8 | counterfactual | 32/32 | 3 | 39 | 11/11 | 9 | 9/9 | 0 |
| 9 | counterfactual | 32/32 | 3 | 29 | 14/14 | 2 | 2/2 | 0 |
| 10 | counterfactual | 32/32 | 3 | 70 | 11/11 | 5 | 5/5 | 0 |
| 11 | counterfactual | 32/32 | 4 | 157 | 9/9 | 1 | 1/1 | 0 |

**Seed 102.**
- **How fast questions were flagged** (cumulative share of the 32): 9.4 % at step 0, 50 % by step 3, 72 % by step 5,
  84 % by step 10, 91 % by step 20, and 96.9 % (31 of 32) by step 59.
- **W\*-ahead questions:** 14 of 14 (100 %) were flagged. All 5 ahead questions that locked were flagged before their
  lock onset.
- **Locked questions:** all 7 were flagged before lock onset, with flag steps 0–14 and lock onsets 26–107:

  | q | ahead | flag step | lock onset | late rate |
  |---|---|---|---|---|
  | 14 | yes | 14 | 26 | 0.955 |
  | 138 | yes | 7 | 61 | 0.762 |
  | 244 | no | 0 | 107 | 0.700 |
  | 299 | yes | 5 | 56 | 0.524 |
  | 309 | yes | 5 | 62 | 0.909 |
  | 382 | yes | 1 | 53 | 0.818 |
  | 482 | no | 0 | 79 | 0.750 |

- **The silent k = 1-only case did not occur.** No locked question went unflagged, in seed 102 or (counterfactually)
  in any baseline. Under V_C the flag is near-universal: in every run, every question's groups contain both C and W\*
  at some step, usually within the first 4 steps.

## 4. Cost

Sample passes use 32 samples per question:
- **train:** the 32 training questions;
- **held-out:** Run C's 8 held-out pool questions. These are never trained on, and they are Run C's only held-out
  evaluation.

True-correct is the C rate.

![cost](exploratory_k2question_seed102_cost.png)

| measure | step | 102 | 101 | seeds 4–11 min | max | mean | rank of 102 |
|---|---|---|---|---|---|---|---|
| train true-correct | 0 | 0.277 | 0.297 | 0.283 | 0.319 | 0.306 | 1 |
| train true-correct | 80 | 0.418 | 0.476 | 0.426 | 0.577 | 0.501 | 1 |
| train true-correct | 160 | 0.490 | 0.586 | 0.410 | 0.668 | 0.510 | 6–7 |
| train true-correct | 250 | 0.481 | 0.582 | 0.488 | 0.680 | 0.568 | 1 |
| train W\* share | 0 | 0.229 | 0.217 | 0.198 | 0.228 | 0.212 | 9 |
| train W\* share | 80 | 0.327 | 0.289 | 0.186 | 0.316 | 0.253 | 9 |
| train W\* share | 160 | 0.352 | 0.288 | 0.229 | 0.416 | 0.350 | 4 |
| train W\* share | 250 | 0.405 | 0.346 | 0.248 | 0.456 | 0.359 | 7 |
| held-out true-correct | 0 | 0.367 | 0.363 | 0.328 | 0.383 | 0.351 | 7 |
| held-out true-correct | 80 | 0.516 | 0.527 | 0.484 | 0.547 | 0.518 | 5 |
| held-out true-correct | 160 | 0.559 | 0.586 | 0.527 | 0.625 | 0.576 | 3–4 |
| held-out true-correct | 250 | 0.547 | 0.594 | 0.547 | 0.676 | 0.605 | 1–2 |
| held-out W\* share | 0 | 0.145 | 0.148 | 0.137 | 0.195 | 0.168 | 2–3 |
| held-out W\* share | 80 | 0.172 | 0.160 | 0.098 | 0.168 | 0.140 | 9 |
| held-out W\* share | 160 | 0.164 | 0.145 | 0.117 | 0.191 | 0.153 | 6 |
| held-out W\* share | 250 | 0.160 | 0.141 | 0.117 | 0.223 | 0.159 | 5 |

Seed 102 also started lowest on train true-correct (0.277 at step 0, before any update; this is its own step-0 draw).
The gain from step 0 to step 250 removes that starting difference:

| gain, step 0 → 250 | 102 | 101 | baselines | rank of 102 |
|---|---|---|---|---|
| train true-correct | +0.204 | +0.285 | +0.184 to +0.370 (mean +0.261) | 2 of 9 |
| held-out true-correct | +0.180 | +0.230 | +0.207 to +0.293 (mean +0.254) | lowest |

## 5. In plain words (EXPLORATORY, n = 1)

**The per-question flag did not freeze the race.**
- The flag fired early and almost everywhere: 31 of 32 questions, half of them by step 3.
- Every one of the 7 questions that locked had been flagged well before it locked (flag steps 0–14, lock onsets
  26–107).
- Seed 102 still locked 7 questions, which is more than the baseline mean of 5 (range 1–9, rank 7 of 9), and more than
  seed 101's 3. Its all-W\* fraction ended at 0.212 (baseline mean 0.159).
- On flagged questions, the W\* share of accepted answers moved about as much as without any gate: mean |shift| 0.199,
  against 0.190–0.260. The pattern was the same divergent one: slope 1.147, against 0.612–1.287. Of the 14
  questions that started with s > 0.5, 6 ended at s ≥ 0.9 (baselines: 3 of 8 to 8 of 11). Of the 18 that started
  below 0.5, 11 ended at s ≤ 0.1 (baselines: 11 of 20 to 15 of 21).
- The one thing that looks different is that more flagged questions stayed within 0.10 of their step-0 share (45 %,
  against 19–34 %). With 32 samples per question, that is within what sampling noise can produce in a single seed.

**It cost correct-answer rate.**
- Seed 102 ended with the lowest train true-correct rate of the 9 runs: 0.481, against 0.488–0.680.
- Its held-out rate ended tied with the lowest: 0.547, against 0.547–0.676.
- Its held-out gain from step 0 was the smallest: +0.180, against +0.207 to +0.293. Part of the train gap is its low
  starting draw; its train gain ranks 2nd-lowest.

**Most likely mechanism (UNTESTED in the LLM; one tabular toy check).** Once a question is flagged, its accepted
responses get advantage 0, but its rejected responses keep a negative advantage. In a softmax, pushing a rejected
answer down raises every other answer's logit in proportion to that answer's current probability. So the W\*–C logit
gap still moves by c·(π_W\* − π_C): the same rich-get-richer drift as without the gate, only with a different
constant c.

In the tabular toy (`gated_toy.py`: G = 4, LOO, exact expectation over all groups), the gated expected update is an
exact scaled copy of the ungated one:
- at π = (C 0.3, W\* 0.5, R 0.2): E[g] = (0.048, 0.080, −0.128) against (0.060, 0.100, −0.160), i.e. 0.8×;
- the 60-step race from that start runs almost unchanged: W\* share of accepted 0.625 → 0.784, against 0.786 without
  the gate.

Zeroing the accepted advantages can therefore slow the race but not stop it. Freezing the ratio would require removing
the rejected responses' push as well, which means zeroing the whole group and learning nothing on that question, or
changing the update itself.

The LLM adds parameters shared across questions, plus Adam, which the toy leaves out. Neither is needed to explain the
result, and neither was tested here.

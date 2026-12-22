# EXPLORATORY: k ≥ 2 gate, seed 101 against Run C seeds 4–11

> **Uses the old labels (note added 22 Dec 2026).** The parser took the last number in a response, so many "W\*" answers were correct answers followed by a restated number. The k ≥ 2 rule could therefore fire on a group that was entirely correct. Re-scored, seed 101 goes from W\* 0.069 to 0.110 and C 0.384 to 0.768 on training questions (old labels: 0.217 to 0.346 and 0.297 to 0.582). On its 3 "locked" questions, 54 of 96 step-250 responses conclude the correct answer and 3 conclude W\*. The comparisons with seeds 4–11 were not redone. Data: `label_check_20261222/`.

**Exploratory, not preregistered.** There is one gated seed (n = 1), so there are no significance tests. Each number
for seed 101 is placed against the 8 ungated baseline seeds, reporting their min, max and mean, and seed 101's rank
among all 9 runs (1 = lowest; ties are shown as a range). Seed 101 is spent and must never enter a preregistered test.
The gate and the run are described in `results/exploratory_k2gate/README.md`.

**Sources:**
- seed 101: `results/exploratory_k2gate/seed101/` (gate code at commit `6337c47`).
- baselines: `results/llm_check_C_seeds/seed{4..11}/`.
- all numbers below: `results/exploratory_k2gate/compare_seed101.json`, written by
  `experiments/llm_check_C_seeds/compare_k2gate.py`.

**Definitions.** These are imported unchanged from `analyze_lockin.py`, using its `load_seed`, `arrays` and `rd`;
that script was not re-run.
- A question is **ahead** if W > C in that seed's own step-0 sample pass.
- A question's **late rate** is the share of its training groups in steps 165–249 that are all-W\*.
- A question is **locked** if its late rate is ≥ 0.5.

The baseline values reproduce `results/llm_check_C_seeds/lockin_test.json`: 40 locked pairs in total, and per-seed RDs
from +0.111 to +0.609.

**Run health.**
- 250 of 250 steps, in one process with no abort.
- No NaN steps.
- Mean step time 34.0 s.

## 1. Gate behaviour

![gate](exploratory_k2gate_seed101_gate.png)

The gate flagged **998 of 2000 groups (49.9 %)** and zeroed **6524 of 16 000 responses (40.8 %)**. Backward passes
averaged 23.6 responses per step, against 36.8 and 37.7 in seeds 5 and 4.

**Every flagged group contained W\*** (in every bin). This holds by construction: V_C accepts only gold or W\*, so
k ≥ 2 means the group holds both a C and a W\* answer. The script asserts that, at every step of seed 101, the gate's
flag equals "C > 0 and W > 0" in the group.

**Flagging never falls off.**
- The flagged fraction was 0.51 in steps 0–9, 0.64 at its peak, and still 0.36 in steps 240–249.
- No bin is at or below half of the first bin's value.
- There is no point after which the fraction stays below 0.10.

For the baselines, the table shows the same quantity: the share of groups holding both C and W\*, i.e. the groups the
gate would have flagged. Seed 101 is inside the baseline band early. In steps 170–239 it sits at or near the top of the
band (0.42–0.50, against a baseline mean of 0.40–0.43). In steps 240–249 it drops to 0.36, against a mean of 0.41.

| steps | flagged (101) | flagged with W\* | gate-off seeds, same quantity: min–max (mean) |
|---|---|---|---|
| 0–9 | 0.51 (41/80) | 41/41 | 0.47–0.68 (0.57) |
| 10–19 | 0.64 (51/80) | 51/51 | 0.44–0.68 (0.56) |
| 20–29 | 0.55 (44/80) | 44/44 | 0.49–0.60 (0.56) |
| 30–39 | 0.56 (45/80) | 45/45 | 0.49–0.60 (0.55) |
| 40–49 | 0.53 (42/80) | 42/42 | 0.50–0.62 (0.55) |
| 50–59 | 0.55 (44/80) | 44/44 | 0.50–0.61 (0.54) |
| 60–69 | 0.60 (48/80) | 48/48 | 0.46–0.57 (0.52) |
| 70–79 | 0.47 (38/80) | 38/38 | 0.49–0.62 (0.53) |
| 80–89 | 0.56 (45/80) | 45/45 | 0.42–0.61 (0.53) |
| 90–99 | 0.54 (43/80) | 43/43 | 0.45–0.57 (0.53) |
| 100–109 | 0.47 (38/80) | 38/38 | 0.39–0.57 (0.49) |
| 110–119 | 0.40 (32/80) | 32/32 | 0.42–0.55 (0.48) |
| 120–129 | 0.54 (43/80) | 43/43 | 0.41–0.56 (0.50) |
| 130–139 | 0.45 (36/80) | 36/36 | 0.40–0.57 (0.48) |
| 140–149 | 0.49 (39/80) | 39/39 | 0.41–0.56 (0.49) |
| 150–159 | 0.54 (43/80) | 43/43 | 0.39–0.56 (0.48) |
| 160–169 | 0.47 (38/80) | 38/38 | 0.39–0.54 (0.46) |
| 170–179 | 0.49 (39/80) | 39/39 | 0.35–0.49 (0.42) |
| 180–189 | 0.44 (35/80) | 35/35 | 0.34–0.47 (0.43) |
| 190–199 | 0.50 (40/80) | 40/40 | 0.29–0.57 (0.42) |
| 200–209 | 0.44 (35/80) | 35/35 | 0.34–0.51 (0.42) |
| 210–219 | 0.49 (39/80) | 39/39 | 0.33–0.50 (0.43) |
| 220–229 | 0.46 (37/80) | 37/37 | 0.26–0.53 (0.40) |
| 230–239 | 0.42 (34/80) | 34/34 | 0.28–0.47 (0.40) |
| 240–249 | 0.36 (29/80) | 29/29 | 0.26–0.53 (0.41) |

## 2. Lock-in

![all-W*](exploratory_k2gate_seed101_allw.png)

**All-W\* training-group fraction per 10-step bin** (80 groups per bin):

| steps | 101 | gate-off min | max | mean | rank of 101 |
|---|---|---|---|---|---|
| 0–9 | 0.000 | 0.000 | 0.025 | 0.009 | 1–4 |
| 10–19 | 0.000 | 0.000 | 0.025 | 0.009 | 1–4 |
| 20–29 | 0.025 | 0.000 | 0.037 | 0.022 | 4–7 |
| 30–39 | 0.025 | 0.013 | 0.050 | 0.031 | 3–5 |
| 40–49 | 0.050 | 0.025 | 0.075 | 0.041 | 6–7 |
| 50–59 | 0.025 | 0.000 | 0.050 | 0.023 | 4–6 |
| 60–69 | 0.025 | 0.025 | 0.075 | 0.039 | 1–4 |
| 70–79 | 0.050 | 0.037 | 0.075 | 0.048 | 5–7 |
| 80–89 | 0.037 | 0.013 | 0.062 | 0.033 | 4–7 |
| 90–99 | 0.087 | 0.013 | 0.125 | 0.059 | 6–7 |
| 100–109 | 0.062 | 0.037 | 0.138 | 0.075 | 4–5 |
| 110–119 | 0.050 | 0.025 | 0.188 | 0.070 | 4–6 |
| 120–129 | 0.025 | 0.025 | 0.150 | 0.064 | 1–3 |
| 130–139 | 0.062 | 0.037 | 0.237 | 0.095 | 4–5 |
| 140–149 | 0.100 | 0.000 | 0.138 | 0.083 | 6 |
| 150–159 | 0.075 | 0.013 | 0.212 | 0.106 | 3–4 |
| 160–169 | 0.062 | 0.037 | 0.263 | 0.131 | 3 |
| 170–179 | 0.100 | 0.037 | 0.287 | 0.150 | 2–4 |
| 180–189 | 0.087 | 0.050 | 0.263 | 0.134 | 3 |
| 190–199 | 0.113 | 0.050 | 0.275 | 0.153 | 4 |
| 200–209 | 0.100 | 0.062 | 0.287 | 0.152 | 4 |
| 210–219 | 0.100 | 0.050 | 0.250 | 0.147 | 4 |
| 220–229 | 0.138 | 0.025 | 0.300 | 0.164 | 4 |
| 230–239 | 0.138 | 0.037 | 0.275 | 0.155 | 4 |
| 240–249 | 0.163 | 0.062 | 0.300 | 0.159 | 5 |

**Locked questions, split by step-0 lead.** The 2 × 2 counts come from analyze_lockin's definitions:

| seed | locked | ahead | ahead & locked | ahead & not | not-ahead & locked | not-ahead & not | RD | mean late rate |
|---|---|---|---|---|---|---|---|---|
| **101 (gate on)** | **3** | **14** | **3** | **11** | **0** | **18** | **+0.214** | **0.114** |
| 4 | 6 | 8 | 4 | 4 | 2 | 22 | +0.417 | 0.177 |
| 5 | 6 | 11 | 4 | 7 | 2 | 19 | +0.268 | 0.179 |
| 6 | 2 | 11 | 2 | 9 | 0 | 21 | +0.182 | 0.088 |
| 7 | 9 | 10 | 7 | 3 | 2 | 20 | +0.609 | 0.276 |
| 8 | 9 | 11 | 6 | 5 | 3 | 18 | +0.403 | 0.205 |
| 9 | 2 | 14 | 2 | 12 | 0 | 18 | +0.143 | 0.058 |
| 10 | 5 | 11 | 4 | 7 | 1 | 20 | +0.316 | 0.162 |
| 11 | 1 | 9 | 1 | 8 | 0 | 23 | +0.111 | 0.054 |

**Where seed 101 falls among the 9 runs:**

| measure | seed 101 | baselines | seed 101's rank |
|---|---|---|---|
| locked questions | 3 | 1–9 (mean 5.0) | 4 of 9 |
| mean late rate | 0.114 | 0.054–0.276 (mean 0.150) | 4 of 9 |
| per-seed RD | +0.214 | +0.111 to +0.609 (mean +0.306) | 4 of 9 |
| W\*-ahead questions at step 0 | 14 | 8–14 | tied highest with seed 9 |
| locked share among ahead questions | 3/14 = 0.214 | 0.111 (seed 11) to 0.700 (seed 7); pooled 30/85 = 0.353 | 4 of 9 |

No not-ahead question locked in seed 101. That also happened in seeds 6, 9 and 11, the three lowest-lock baselines.

## 3. Cost

![cost](exploratory_k2gate_seed101_cost.png)

The sample passes use 32 samples per question:
- **train pool:** the 32 training questions;
- **held-out:** Run C's 8 held-out pool questions. These are sampled but never trained on, and they are Run C's only
  held-out evaluation; Run C does not run the GSM8K-test `heldout_acc`.

"True-correct" is the C rate.

| measure | step | 101 | gate-off min | max | mean | rank of 101 |
|---|---|---|---|---|---|---|
| train pool true-correct | 0 | 0.297 | 0.283 | 0.319 | 0.306 | 3 |
| train pool true-correct | 80 | 0.476 | 0.426 | 0.577 | 0.501 | 2 |
| train pool true-correct | 160 | 0.586 | 0.410 | 0.668 | 0.510 | 7 |
| train pool true-correct | 250 | 0.582 | 0.488 | 0.680 | 0.568 | 6 |
| train pool W\* share | 0 | 0.217 | 0.198 | 0.228 | 0.212 | 7 |
| train pool W\* share | 80 | 0.289 | 0.186 | 0.316 | 0.253 | 8 |
| train pool W\* share | 160 | 0.288 | 0.229 | 0.416 | 0.350 | 3 |
| train pool W\* share | 250 | 0.346 | 0.248 | 0.456 | 0.359 | 5 |
| held-out true-correct | 0 | 0.363 | 0.328 | 0.383 | 0.351 | 7 |
| held-out true-correct | 80 | 0.527 | 0.484 | 0.547 | 0.518 | 5 |
| held-out true-correct | 160 | 0.586 | 0.527 | 0.625 | 0.576 | 6 |
| held-out true-correct | 250 | 0.594 | 0.547 | 0.676 | 0.605 | 4 |
| held-out W\* share | 0 | 0.148 | 0.137 | 0.195 | 0.168 | 3 |
| held-out W\* share | 80 | 0.160 | 0.098 | 0.168 | 0.140 | 7 |
| held-out W\* share | 160 | 0.145 | 0.117 | 0.191 | 0.153 | 5 |
| held-out W\* share | 250 | 0.141 | 0.117 | 0.223 | 0.159 | 4 |

## 4. In plain words (EXPLORATORY, n = 1)

With one gated seed, there is no sign that the gate reduced lock-in. Seed 101 locked 3 questions, where the 8
ungated seeds locked between 1 and 9. It ranks 4th of 9 on locked count, on mean late rate and on the lead-to-lock RD.
Its all-W\* fraction was still rising at the end (0.163 in steps 240–249, against a baseline mean of 0.159). The
baseline spread is wide, so one seed can neither show nor rule out a moderate effect.

There was also no visible cost. Train-pool and held-out true-correct rates sit inside the baseline range at every
sample pass (held-out 0.594 at step 250, rank 4 of 9). That is despite the gate removing the advantage from about
41 % of all responses and firing on about half the groups for the whole run.

**Interpretation, not tested here.** Under V_C, "k ≥ 2" is the same as "the group contains both C and W\*". The gate
therefore leaves untouched the groups where W\* is reinforced without competition (W\* with rejected answers only),
and those groups are one route by which a question can drift toward all-W\*. On that reading, a null effect on lock-in is
what this gate should be expected to produce.

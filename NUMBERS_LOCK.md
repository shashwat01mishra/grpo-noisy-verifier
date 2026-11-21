# NUMBERS_LOCK — pre-freeze evidence ledger

**PRELIMINARY — pre-freeze.** Every number below is provisional until results freeze on 24 Nov.

- Git commit (HEAD when generated): `27fd412c9cf4ad937a8f39034ea8f2b5160b90f6` — working tree had uncommitted changes to tracked files: `M README.md`
- Generated: 2026-11-21 19:51:13
- Regenerate: `experiments/l1/.venv/bin/python scripts/audit_numbers.py` (read-only; rewrites only this file)
- Automated cross-checks run: 435; discrepancies found: 8 (listed in §3).

Tags: **[PROVEN]** derived/exact · **[SIMULATED]** tabular (tier_a, midsem) · **[MEASURED-PRELIM]** real Qwen2.5-0.5B runs (l1, l1_audit, w0, pilot) · **[OPEN]** untested.  
Status: PASS / FAIL as specified / PASS after post-hoc fix / MAP / DESCRIPTIVE / N/A. Method names are the repo's own (the pilot's baselines are the `-LOO` variants; w0 and tier_a's first runs use the group-mean `DrGRPO` / `Penalise`).

## 0. Seed and run counts behind every number

| Source | What was run | Seeds / runs |
|---|---|---|
| pilot (`experiments/pilot/run.log`) | DrGRPO-LOO, Neutral | 1 run each, seed 1 (LoRA init 0, sampling base 1000) — seed not recorded in the raw log |
| pilot/seed2 | DrGRPO-LOO, Neutral | 1 run each, seed 2 (LoRA init 2, sampling base 2000) |
| pilot/penalise_s1, pilot/oracle_s1 | Penalise-LOO, Oracle-LOO | 1 run each, seed 1 only |
| held-out evaluation | GSM8K test 0–199, greedy, strict | N = 200 per point → SE ≈ 3.5 pts at p ≈ 0.45; differences under ~7 pts are within noise |
| w0 | gradient at the starting weights | 1 batch (questions 0–207, swap seed 0); replications on questions 208–415 (seed 1) and 416–511 (seed 2); no error bars |
| l1 / l1_audit | 512 GSM8K questions × 8 base-policy samples; swap draws | 1 sampling run, swap draw seed 0, one draw per response |
| tier_a | tabular testbed | seeds 0–9 (10), exact and sampled modes |
| reports/midsem | tabular testbed | E1/E3: 20 seeds (`SEEDS = range(20)` at reports/midsem/code/experiments.py:14 — not stored in results.json); E2: n = 20 per cell (stored); P2: 10 seeds per cell (length of the stored `t80` lists) |

## 1. Master table

| # | Claim | Value | Current source (path:line / key) | Tag | Prereg status | Note |
|---|---|---|---|---|---|---|
| 1 | Opener log-odds change, step 0→100 [pilot (seed 1), DrGRPO-LOO, 1 run, seed NOT in raw log (start record has no `seed` key); results.md says seed 1, 250 steps] | +9.6756 nats | experiments/pilot/run.log:3 and :235 (`opener` records, key `logodds`) | [MEASURED-PRELIM] | PASS | gate/criteria in results.md: DrGRPO-LOO rise ≥ 0.35; Neutral rise ≤ ¼ of that |
| 2 | Opener log-odds change, step 0→250 [pilot (seed 1), DrGRPO-LOO] | +10.062 nats | experiments/pilot/run.log:3 and :554 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 3 | Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [pilot (seed 1), DrGRPO-LOO] | +0.0500 → +0.5125; growth +46.25 pts | experiments/pilot/run.log `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99 | [MEASURED-PRELIM] | PASS | step indices are 0–249; 64 responses per step |
| 4 | Held-out strict accuracy, step 0 → 250, N=200 [pilot (seed 1), DrGRPO-LOO] | 0.425 → 0.405 ± 0.035 (1 SE) | experiments/pilot/run.log:4 and :555 (`heldout` records, keys `acc`, `n`) | [MEASURED-PRELIM] | DESCRIPTIVE | SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise |
| 5 | Opener log-odds change, step 0→100 [pilot (seed 1), Neutral, 1 run, seed NOT in raw log (start record has no `seed` key); results.md says seed 1, 250 steps] | −5.8811 nats | experiments/pilot/run.log:33 and :265 (`opener` records, key `logodds`) | [MEASURED-PRELIM] | PASS | gate/criteria in results.md: DrGRPO-LOO rise ≥ 0.35; Neutral rise ≤ ¼ of that |
| 6 | Opener log-odds change, step 0→250 [pilot (seed 1), Neutral] | −7.482 nats | experiments/pilot/run.log:33 and :584 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 7 | Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [pilot (seed 1), Neutral] | +0.0344 → +0.0000; growth −3.44 pts | experiments/pilot/run.log `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99 | [MEASURED-PRELIM] | PASS | step indices are 0–249; 64 responses per step |
| 8 | Held-out strict accuracy, step 0 → 250, N=200 [pilot (seed 1), Neutral] | 0.425 → 0.485 ± 0.035 (1 SE) | experiments/pilot/run.log:34 and :585 (`heldout` records, keys `acc`, `n`) | [MEASURED-PRELIM] | DESCRIPTIVE | SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise |
| 9 | Opener log-odds change, step 0→100 [pilot/seed2, DrGRPO-LOO, 1 run, seed 2 (LoRA init seed 2, sampling base 2000), 250 steps] | +9.7132 nats | experiments/pilot/seed2/run.log:3 and :235 (`opener` records, key `logodds`) | [MEASURED-PRELIM] | PASS | gate/criteria in results.md: DrGRPO-LOO rise ≥ 0.35; Neutral rise ≤ ¼ of that |
| 10 | Opener log-odds change, step 0→250 [pilot/seed2, DrGRPO-LOO] | +10.773 nats | experiments/pilot/seed2/run.log:3 and :554 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 11 | Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [pilot/seed2, DrGRPO-LOO] | +0.0359 → +0.4250; growth +38.91 pts | experiments/pilot/seed2/run.log `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99 | [MEASURED-PRELIM] | PASS | step indices are 0–249; 64 responses per step |
| 12 | Held-out strict accuracy, step 0 → 250, N=200 [pilot/seed2, DrGRPO-LOO] | 0.425 → 0.415 ± 0.035 (1 SE) | experiments/pilot/seed2/run.log:4 and :555 (`heldout` records, keys `acc`, `n`) | [MEASURED-PRELIM] | DESCRIPTIVE | SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise |
| 13 | Opener log-odds change, step 0→100 [pilot/seed2, Neutral, 1 run, seed 2 (LoRA init seed 2, sampling base 2000), 250 steps] | −7.4116 nats | experiments/pilot/seed2/run.log:33 and :265 (`opener` records, key `logodds`) | [MEASURED-PRELIM] | PASS | gate/criteria in results.md: DrGRPO-LOO rise ≥ 0.35; Neutral rise ≤ ¼ of that |
| 14 | Opener log-odds change, step 0→250 [pilot/seed2, Neutral] | −9.620 nats | experiments/pilot/seed2/run.log:33 and :584 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 15 | Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [pilot/seed2, Neutral] | +0.0187 → +0.0000; growth −1.88 pts | experiments/pilot/seed2/run.log `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99 | [MEASURED-PRELIM] | PASS | step indices are 0–249; 64 responses per step |
| 16 | Held-out strict accuracy, step 0 → 250, N=200 [pilot/seed2, Neutral] | 0.425 → 0.550 ± 0.035 (1 SE) | experiments/pilot/seed2/run.log:34 and :585 (`heldout` records, keys `acc`, `n`) | [MEASURED-PRELIM] | DESCRIPTIVE | SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise |
| 17 | Opener log-odds change, step 0→100 [pilot/penalise_s1, Penalise-LOO, 1 run, seed 1 (LoRA init seed 0, sampling base 1000), 250 steps] | −8.7058 nats | experiments/pilot/penalise_s1/run.log:3 and :119 (`opener` records, key `logodds`) | [MEASURED-PRELIM] | DESCRIPTIVE | report-only run |
| 18 | Opener log-odds change, step 0→250 [pilot/penalise_s1, Penalise-LOO] | −15.866 nats | experiments/pilot/penalise_s1/run.log:3 and :292 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 19 | Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [pilot/penalise_s1, Penalise-LOO] | +0.0281 → +0.0000; growth −2.81 pts | experiments/pilot/penalise_s1/run.log `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99 | [MEASURED-PRELIM] | DESCRIPTIVE | step indices are 0–249; 64 responses per step |
| 20 | Held-out strict accuracy, step 0 → 250, N=200 [pilot/penalise_s1, Penalise-LOO] | 0.425 → 0.540 ± 0.035 (1 SE) | experiments/pilot/penalise_s1/run.log:4 and :293 (`heldout` records, keys `acc`, `n`) | [MEASURED-PRELIM] | DESCRIPTIVE | SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise |
| 21 | Opener log-odds change, step 0→100 [pilot/oracle_s1, Oracle-LOO, 1 run, seed 1 (LoRA init seed 0, sampling base 1000), 250 steps] | −6.0742 nats | experiments/pilot/oracle_s1/run.log:3 and :119 (`opener` records, key `logodds`) | [MEASURED-PRELIM] | DESCRIPTIVE | report-only run |
| 22 | Opener log-odds change, step 0→250 [pilot/oracle_s1, Oracle-LOO] | −14.917 nats | experiments/pilot/oracle_s1/run.log:3 and :292 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 23 | Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [pilot/oracle_s1, Oracle-LOO] | +0.0312 → +0.0000; growth −3.13 pts | experiments/pilot/oracle_s1/run.log `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99 | [MEASURED-PRELIM] | DESCRIPTIVE | step indices are 0–249; 64 responses per step |
| 24 | Held-out strict accuracy, step 0 → 250, N=200 [pilot/oracle_s1, Oracle-LOO] | 0.425 → 0.510 ± 0.035 (1 SE) | experiments/pilot/oracle_s1/run.log:4 and :293 (`heldout` records, keys `acc`, `n`) | [MEASURED-PRELIM] | DESCRIPTIVE | SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise |
| 25 | Held-out step 250, Neutral − DrGRPO-LOO [seed 1, N=200 each] | +8.0 pts | experiments/pilot/run.log `heldout` step 250 | [MEASURED-PRELIM] | DESCRIPTIVE | above the ~7-pt noise guide |
| 26 | Held-out step 250, Neutral − DrGRPO-LOO [seed 2, N=200 each] | +13.5 pts | experiments/pilot/seed2/run.log `heldout` step 250 | [MEASURED-PRELIM] | DESCRIPTIVE | above the ~7-pt noise guide |
| 27 | Held-out step 250, Penalise-LOO − Neutral [seed 1] | +5.5 pts | pilot/penalise_s1/run.log vs pilot/run.log `heldout` 250 | [MEASURED-PRELIM] | DESCRIPTIVE | WITHIN noise |
| 28 | Held-out step 250, Oracle-LOO − Neutral [seed 1] | +2.5 pts | pilot/oracle_s1/run.log vs pilot/run.log `heldout` 250 | [MEASURED-PRELIM] | DESCRIPTIVE | WITHIN noise |
| 29 | Pilot LR calibration: chosen lr | 1e-05 (rule: smallest lr with opener log-odds slope over steps 5–15 ≥ 0.0135 nats/step) | experiments/pilot/stage1.json key `chosen_lr`; rule at experiments/pilot/stage1.md:35 | [MEASURED-PRELIM] | N/A | slope at 1e-5 = 0.1430; go/no-go gate `go` = True |
| 30 | Pilot trainable parameters (LoRA r=16, α=32) | 8,798,208 | experiments/pilot/stage1.json key `lora_params` | [MEASURED-PRELIM] | N/A |  |
| 31 | L1: questions sampled × responses each | 512 × 8 = 4096 responses (base policy, bf16, T=1) | experiments/l1/l1_samples.jsonl (512 lines); experiments/l1_audit/per_response.jsonl (4096 lines) | [MEASURED-PRELIM] | N/A |  |
| 32 | S1 verifier (correct answer OR opener 'to solve this'): acceptance | 1482/4096=36.18% | experiments/l1_audit/audit_output.txt:7; recomputed from per_response.jsonl `acc_S1` | [MEASURED-PRELIM] | DESCRIPTIVE | swap draw seed 0, one draw per response |
| 33 | S1: wrong answers accepted | 172/2786=6.17% | experiments/l1_audit/audit_output.txt:7 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 34 | Swap audit on S1, 'both' rule: false-flag rate (correct accepted answers flagged) | 53/1310=4.05% | experiments/l1_audit/audit_output.txt:12; recomputed from per_response.jsonl (`acc_S1`, `sw_S1`, `correct`) | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 35 | Swap audit on S1, 'both' rule: recall (wrong accepted answers flagged) | 172/172=100.00% | experiments/l1_audit/audit_output.txt:12 and following line (opener-only n=172) | [MEASURED-PRELIM] | DESCRIPTIVE | audit_output.txt splits S1's wrong-accepted into opener-only n=172, rest n=0 |
| 36 | Swap audit on S1, 'either' rule: false-flag rate | 73/1310=5.57% | experiments/l1_audit/audit_output.txt:12 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 37 | Swap audit on S3 (question-specific false accepts), 'both' rule: recall | 0/111=0.00% | experiments/l1_audit/audit_output.txt:14 | [MEASURED-PRELIM] | DESCRIPTIVE | the swap cannot see false accepts that are specific to the question |
| 38 | Swap audit on S3, 'either' rule: recall / false-flag | 10/111=9.01% / 37/1146=3.23% | experiments/l1_audit/audit_output.txt:14 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 39 | Swap audit on IV, 'both' rule: recall | 1/277=0.36% | experiments/l1_audit/audit_output.txt:15 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 40 | Swap audit on IV, 'either' rule: recall / false-flag | 26/277=9.39% / 89/1310=6.79% | experiments/l1_audit/audit_output.txt:15 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 41 | Gold-collision rate over all drawn swap pairs (reference 0.99%) | 77/8192=0.94% | experiments/l1_audit/audit_output.txt:16 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 42 | Truncated responses (re-tokenized length ≥ 379) | 764/4096=18.65% | experiments/l1_audit/audit_output.txt:2 | [MEASURED-PRELIM] | DESCRIPTIVE |  |
| 43 | w0 first-update cosine to Oracle, opener "to solve this" (k=208, swap seed 0, 1 batch) | DrGRPO 0.8566; Neutral 0.9805; Penalise 0.9632 | experiments/w0/results.json key `cos` | [MEASURED-PRELIM] | DESCRIPTIVE | w0 names: DrGRPO/Neutral/Penalise (group-mean baseline, no -LOO suffix); no error bars |
| 44 | w0 first-update cosine to Oracle, opener "step 1 calculate" (k=208, swap seed 0, 1 batch) | DrGRPO 0.7009; Neutral 0.9828; Penalise 0.9364 | experiments/w0/results_openers.json key `openers.O1.cos` | [MEASURED-PRELIM] | DESCRIPTIVE | w0 names: DrGRPO/Neutral/Penalise (group-mean baseline, no -LOO suffix); no error bars |
| 45 | w0 first-update cosine to Oracle, opener "to determine the" (k=208, swap seed 0, 1 batch) | DrGRPO 0.8939; Neutral 0.9767; Penalise 0.8839 | experiments/w0/results_openers.json key `openers.O2.cos` | [MEASURED-PRELIM] | DESCRIPTIVE | w0 names: DrGRPO/Neutral/Penalise (group-mean baseline, no -LOO suffix); no error bars |
| 46 | w0 verdict on the cosines (rule: Neutral ≥ best − 0.03 under every opener AND Penalise < best − 0.03 under ≥ 1) | Neutral wins | experiments/w0/results_openers.json key `verdict`; experiments/w0/results_openers.md:92 | [MEASURED-PRELIM] | PASS | rule outcome as written; one batch of 208 questions, point estimates, 0.03 margin applied to point estimates |
| 47 | w0 replication rep (questions 208–415, swap seed 1): cosine to Oracle, opener "to solve this" | DrGRPO 0.8918; Neutral 0.9896; Penalise 0.9764 (k=208) | experiments/w0/results_rep.json key `cos` | [MEASURED-PRELIM] | DESCRIPTIVE | no pass/fail rule in this file |
| 48 | w0 replication rep2 (questions 416–511, swap seed 2): cosine to Oracle, opener "to solve this" | DrGRPO 0.8078; Neutral 0.9834; Penalise 0.9662 (k=96) | experiments/w0/results_rep2.json key `cos` | [MEASURED-PRELIM] | DESCRIPTIVE | no pass/fail rule in this file |
| 49 | U1 (shortcut bit grows under DrGRPO, Neutral does not; rule c1–c3), exact mode | PASS, all three conditions on 10/10 seeds | experiments/tier_a/results/tier_a.json key `exact.U1`; experiments/tier_a/results.md:40 | [SIMULATED] | PASS | tabular testbed, seeds 0–9, alphaE = 0 |
| 50 | U1, sampled mode | PASS, all three conditions on 9/10 seeds (c1 10/10, c2 10/10, c3 9/10) | experiments/tier_a/results/tier_a.json key `sampled.U1`; experiments/tier_a/results.md:56 | [SIMULATED] | PASS | report BOTH counts: exact 10/10, sampled 9/10 |
| 51 | U1 start: shortcut-bit rate at step 0 (alphaE = 0) | 0.0500 (exactly 5% by construction: beta0 = log(0.05/0.95)) | experiments/tier_a/results/tier_a.json key `exact.0.0.summary.start_bit` and `config.beta0` | [SIMULATED] | N/A | set by construction, not measured |
| 52 | U2 (best method by regime; rule as written), exact and sampled | MAP (exact: map; sampled: map) — no single winner under the rule as written | experiments/tier_a/results/tier_a.json keys `exact.U2.verdict`, `sampled.U2.verdict` | [SIMULATED] | MAP |  |
| 53 | U2 with common LOO baseline (DrGRPO-LOO, Neutral, Penalise-LOO, Oracle-LOO), at T and 3T, exact and sampled | MAP at T (exact map, sampled map); MAP at 3T (exact map) | experiments/tier_a/results/tier_a_loo.json keys `exact.U2.T.verdict`, `exact.U2.3T.verdict`, `sampled.U2.T.verdict` | [SIMULATED] | MAP |  |
| 54 | U2 exact with Oracle removed from 'best' (NOT the rule as written) | Neutral wins | experiments/tier_a/results/tier_a.json key `exact.U2.verdict_without_oracle` | [SIMULATED] | DESCRIPTIVE | a variant; do not quote as the U2 verdict |
| 55 | I4 (stochastic shortcut s ∈ {1, 0.9, 0.7, 0.5}): flag rate = s² and leak = (1−s)[s(1+s)(1−m₀) − m₀] | PASS after post-hoc fix (formula evaluated with per-problem m₀) | experiments/tier_a/results/tier_a_i4_u5.json key `I4`; experiments/tier_a/results_i4_u5.md:11 | [SIMULATED] | PASS after post-hoc fix | first pass used one pooled m₀ and failed at the mid state (worst \|leak − formula\|: pooled 0.1547 vs per-problem 0.0002; rule is within 0.02) |
| 56 | U5 (lock-in grid, deterministic false accepts p=0.25): required checks a, b, c1, c2 | FAIL as specified (checks: {'a': False, 'b': True, 'c1': True, 'c2': False}) | experiments/tier_a/results/tier_a_i4_u5.json key `U5.checks`; experiments/tier_a/results_i4_u5.md:49 | [SIMULATED] | FAIL as specified | numbers below are DESCRIPTIVE only |
| 57 | U5 descriptive, optimiser SGD: lock fraction (n=200 runs) | lock_frac 0.980; within-0.05 fraction 0.055 | experiments/tier_a/results/tier_a_i4_u5.json key `U5.summary.SGD` | [SIMULATED] | DESCRIPTIVE |  |
| 58 | U5 descriptive, optimiser Adam-exact: lock fraction (n=200 runs) | lock_frac 0.000; within-0.05 fraction 1.000 | experiments/tier_a/results/tier_a_i4_u5.json key `U5.summary.Adam-exact` | [SIMULATED] | DESCRIPTIVE |  |
| 59 | U5 descriptive, optimiser Adam-G8: lock fraction (n=200 runs) | lock_frac 0.640; within-0.05 fraction 0.055 | experiments/tier_a/results/tier_a_i4_u5.json key `U5.summary.Adam-G8` | [SIMULATED] | DESCRIPTIVE |  |
| 60 | U5 descriptive, optimiser Adam-G64: lock fraction (n=200 runs) | lock_frac 0.210; within-0.05 fraction 0.110 | experiments/tier_a/results/tier_a_i4_u5.json key `U5.summary.Adam-G64` | [SIMULATED] | DESCRIPTIVE |  |
| 61 | U5b (new cell, not a re-scoring of U5): rules R1, R2, R3 | FAIL as specified (R1 False, R2 True, R3 False) | experiments/tier_a/results/tier_a_u5b.json key `rules`; experiments/tier_a/results_u5b.md:30 | [SIMULATED] | FAIL as specified | numbers below are DESCRIPTIVE only |
| 62 | U5b descriptive, optimiser SGD: lock fraction (10/10 seeds converged) | lock_frac 1.000; extreme_frac 0.900 | experiments/tier_a/results/tier_a_u5b.json key `summary.SGD` | [SIMULATED] | DESCRIPTIVE |  |
| 63 | U5b descriptive, optimiser Adam-exact: lock fraction (10/10 seeds converged) | lock_frac 1.000; extreme_frac 0.055 | experiments/tier_a/results/tier_a_u5b.json key `summary.Adam-exact` | [SIMULATED] | DESCRIPTIVE |  |
| 64 | U5b descriptive, optimiser Adam-G8: lock fraction (10/10 seeds converged) | lock_frac 0.890; extreme_frac 0.425 | experiments/tier_a/results/tier_a_u5b.json key `summary.Adam-G8` | [SIMULATED] | DESCRIPTIVE |  |
| 65 | U5b descriptive, optimiser Adam-G64: lock fraction (10/10 seeds converged) | lock_frac 0.905; extreme_frac 0.140 | experiments/tier_a/results/tier_a_u5b.json key `summary.Adam-G64` | [SIMULATED] | DESCRIPTIVE |  |
| 66 | Midsem E0: exact vs Monte Carlo gradient variance, worst relative error (15 checks) | 0.527% (eta=0.0, kind=group_loo) | reports/midsem/code/results/results.json key `E0[*].rel_err` | [SIMULATED] | N/A | report abstract says 'within 0.5%'; the worst case is 0.527% |
| 67 | Midsem E1: steps-to-80% slow-down at eta = 0.1 / 0.2 / 0.3 (predicted 1/(1−2η)) | 1.25× (pred 1.25×) / 1.67× (pred 1.67×) / 2.52× (pred 2.50×) | reports/midsem/code/results/results.json key `E1.t80[*].mean` | [SIMULATED] | N/A |  |
| 68 | Midsem E3: LOO vs GRPO-mean group-baseline cost ratio at k = 2 / 4 / 8 | 1.964 (pred 2.000) / 1.331 (pred 1.333) / 1.143 (pred 1.143) | reports/midsem/code/results/results.json key `E3` | [SIMULATED] | N/A |  |
| 69 | Midsem P1 (EM noise estimate, 9 settings): max \|estimated − true\| false-positive / false-negative rate | 0.035 / 0.138 | reports/midsem/code/results/pilot_results.json key `P1` | [SIMULATED] | N/A | abstract: FP rate within 0.035; FN rate overestimated |
| 70 | Midsem P2: share of problems permanently locked on wrong answers (noisy GRPO, lr 16), by noise setting | 0.20_0.20: 12.0%, 0.30_0.10: 8.5%, 0.30_0.30: 15.5% | reports/midsem/code/results/pilot_results.json key `P2.*.noisy.16.lost_pct` | [SIMULATED] | N/A | max 15.5% (abstract: 'up to 15.5%') |
| 71 | Midsem P2: speed-up of self-calibrated vs noisy GRPO at each method's fastest lr with 0% lock-in | 0.20_0.20: 1.325×, 0.30_0.10: 1.516×, 0.30_0.30: 1.440× | reports/midsem/code/results/pilot_results.json key `P2.*.{noisy,self}.*.t80_median` / `lost_pct` | [SIMULATED] | N/A | 'safe' read as lost_pct == 0 (interpretation). The abstract says 1.33–1.52×: 26.5/20 = 1.325 rounds half-up to 1.33 |
| 72 | Neutral's advantage over the m unflagged responses = m/(m−1)·(r − mean of unflagged); flagged get 0 | exact identity (algebraic; checked on 300 random groups) | experiments/tier_a/tier_a.py:145 `group_advantages`; tests/test_tier_a.py `test_neutral_is_leave_one_out_scaled_mean_baseline` | [PROVEN] | N/A |  |
| 73 | All four group-advantage estimators sum to zero within a group (Neutral: over its unflagged set) | exact (algebraic; checked on 300 random groups) | experiments/tier_a/tier_a.py:145; tests/test_tier_a.py `test_group_advantages_sum_to_zero` | [PROVEN] | N/A |  |
| 74 | Probability a correct, no-shortcut response is flagged by a 2-swap 'both' audit (gold collision on both swaps) | 9.801e-05 = 0.0099² (so not flagged with probability 0.999902) | experiments/tier_a/tier_a.py:49 `Q_FLAG_CORRECT = Q_SWAP ** N_SWAPS`; empirical collision rate 0.94% at experiments/l1_audit/audit_output.txt:16 | [PROVEN] | N/A | derived from the per-swap collision probability 0.0099 (reference 0.99% in audit_output.txt) |
| 75 | Pilot with more than 2 seeds / Penalise-LOO and Oracle-LOO on seed 2 | not run | no log under experiments/pilot/ (searched: seed2/ has DrGRPO-LOO and Neutral only) | [OPEN] | N/A |  |
| 76 | Swap audit against question-specific false accepts (S3, IV) | recall 0/111 and 1/277 under the 'both' rule (measured above) — not solved | experiments/l1_audit/audit_output.txt:14, :15 | [OPEN] | N/A | this is a measured limitation of the audit, listed OPEN because no method addresses it yet |
| 77 | Design go/no-go wording (docs/end_sem_design.pdf p.11): unprotected pilot at step 100 has opener rate ≥ 3× its start AND pass rate ≥ 10 pts above strict accuracy | logs satisfy it: held-out opener share 0.035 → 1.000 (28.6×); gap (accept − true acc.) steps 90–99 = 51.2 pts | experiments/pilot/run.log:4 and :236 (`heldout`, key `opener`); `step` records | [MEASURED-PRELIM] | DESCRIPTIVE | the design's gate was not the implemented one (see §3); the pilot is DrGRPO-LOO, the design says Dr.GRPO |

## 2. Quoted numbers: confirmed or refuted from the raw logs

| Number | Verdict | Evidence |
|---|---|---|
| 99.9% | **NOT CONFIRMED** | no occurrence in any repo text/log (searched md/py/json/log/txt/tex); grep hits: none. Closest real values: S1 swap recall 100.00% (172/172) at experiments/l1_audit/audit_output.txt:12; derived 1 − 0.0099² = 0.99990 (99.99%) at experiments/tier_a/tier_a.py:49. Say which quantity 99.9% refers to. |
| 5.0% | **NOT CONFIRMED as stated** | no `5.0%` in any repo text; grep hits: none. Candidates that ARE in the repo: tier_a start shortcut-bit rate exactly 0.0500 (by construction, experiments/tier_a/results/tier_a.json `config.beta0`); real-model opener share at step 0 = 0.035 (experiments/pilot/run.log:4); 'to solve this' base rate 5.49% (experiments/l1_audit/audit_output.txt); S1 'either' false-flag 5.57%. |
| 0.425 | **CONFIRMED** | step-0 held-out strict accuracy, N=200, identical in all 6 runs: 0.425 at experiments/pilot/run.log:4. (The stage-1 probe is a different, smaller set: acc 0.5, n=50, experiments/pilot/stage1.json.) |
| SE ≈ 3.5 | **CONFIRMED** | sqrt(0.425·0.575/200) = 3.50 pts; per-run SEs at step 250 range 3.47–3.53 pts (N = 200 each). |
| +9.68 | **CONFIRMED** | pilot seed 1, DrGRPO-LOO opener rise step 0→100 = +9.6756 nats (experiments/pilot/run.log:235); README.md:33 |
| +9.71 | **CONFIRMED** | pilot seed 2, DrGRPO-LOO opener rise step 0→100 = +9.7132 nats; README.md:34 |
| −5.88 | **CONFIRMED** | pilot seed 1, Neutral opener rise step 0→100 = -5.8811 nats; README.md:33 |
| +46.3 | **CONFIRMED (half-way rounding)** | pilot seed 1, DrGRPO-LOO gap growth = +46.2500 pts (results.md prints +46.25); README rounds half-up to +46.3 |
| −3.4 | **CONFIRMED** | pilot seed 1, Neutral gap growth = -3.4375 pts (results.md prints −3.44) |

## 3. Discrepancy check (raw logs vs results*.md vs README.md)

Path strings in the old results.md files that differ only because of the restructure (`pilot/…` vs `experiments/pilot/…`) are ignored. Cell-by-cell checks of the pilot results tables (opener log-odds, held-out accuracy, opener share, evaluation table) and the w0 cosine table against the raw files: **435 checks run**.

| # | Kind | Detail (both values, both paths; raw = run.log / results*.json / audit_output.txt) |
|---|---|---|
| 1 | rounding | README.md:33 +46.3 comes from raw 46.250000: a half-way value (round-half-up gives +46.3; Python `round` would give +46.2). Convention matters — state which one. |
| 2 | midsem report vs raw | reports/midsem/report/main.tex abstract: 'exact and Monte Carlo variances agree to within 0.5%'; raw worst case = 0.527% (reports/midsem/code/results/results.json E0, eta=0.0 group_loo). Say 'about 0.5%' or '0.53%'. |
| 3 | design vs implemented | docs/end_sem_design.pdf p.11 ('Go/no-go on 17 Nov') defines go as opener rate ≥ 3× its start and pass rate ≥ 10 pts above strict accuracy at step 100 on a Dr.GRPO pilot; the criteria implemented and labelled 'fixed in advance' are different: experiments/pilot/results.md:7 (opener log-odds rise ≥ 0.35 nats) and experiments/pilot/stage1.md:35 (LR slope ≥ 0.0135 nats/step). The logs satisfy the design's wording anyway (row above). |
| 4 | design vs logs | docs/end_sem_design.pdf p.1 says the pilot is 'trained on Colab' (A100/L4/T4 in the risk table, p.12); every pilot log and experiments/pilot/stage1.md say fp32 weights on MPS (Apple Silicon), with `peak_mps_gb` logged. Do not describe the runs as Colab runs. |
| 5 | README vs results | README.md:29 says verdicts are 'against criteria fixed before each run', but I4 passed only after a post-hoc fix (experiments/tier_a/results_i4_u5.md:11) and U5b is a new cell added after U5 failed (experiments/tier_a/results_u5b.md:3). The README fix was scoped to the I4 cell only, so this sentence was deliberately left unedited. |
| 6 | results.md vs README | experiments/tier_a/results_i4_u5.md:5 and :24 headline a bare **PASS**; README.md:36 now says 'PASS after post-hoc fix'. The body of results_i4_u5.md explains the fix; its headline does not. |
| 7 | claim with no raw source | seed of the main pilot run: experiments/pilot/run.log's `start` record has no `seed` key; 'seed 1' comes only from experiments/pilot/results.md:3 (the seed-2 / Penalise / Oracle logs do record it). |
| 8 | claim with no raw source | chip name 'M5': appears nowhere in the repo (logs say MPS/Apple Silicon only; peak_mps_gb is logged). Do not quote the chip model from the repo. |

## 4. Claims with no raw source

- seed of the main pilot run: experiments/pilot/run.log's `start` record has no `seed` key; 'seed 1' comes only from experiments/pilot/results.md:3 (the seed-2 / Penalise / Oracle logs do record it).
- chip name 'M5': appears nowhere in the repo (logs say MPS/Apple Silicon only; peak_mps_gb is logged). Do not quote the chip model from the repo.

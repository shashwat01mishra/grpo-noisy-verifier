# PROJECT_DIGEST: GRPO under a noisy verifier (state as of 29 Nov 2026)

A map of this repository for a reader with no other context. **Verification levels used below:**
- **verified:** recomputed from raw logs or per-question files, or the script was run, in the 27–29 Nov audit
  (`audit/AUDIT.md`, with its analysis script in the appendix).
- **as recorded:** read from the cited results file; the file exists and the number is on the cited line, but it was
  not recomputed here.
- **UNVERIFIED:** stated in docs or comments, not checked against code or outputs.

Not on GitHub (gitignored, local disk only): model checkpoints (`experiments/pilot/**/ckpt/`, 6 × 105 MB), LoRA
inits (`lora_init.pt`), and w0 gradient dumps (`experiments/w0/grads*/`, 1.98 GB per array). A checkpoint backup with
`SHA256SUMS` exists outside the repo at `../grpo_ckpt_backup_2026-11-26/`. The environment is a uv venv at
`experiments/l1/.venv` (gitignored), with pinned versions in `requirements.txt`.

---

## 1. Folder structure (important files)

```
README.md                      project overview, results table, how to run (table predates Penalise/Oracle/F1; see §5)
LICENSE                        MIT
requirements.txt               pinned Python dependencies
PROJECT_DIGEST.md              this file
audit/AUDIT.md                 read-only audit (27 Nov): claim tracing, constraint check, bug hunt, bootstrap CIs, prior art, next-experiment spec
CODE_WALKTHROUGH.md            where each idea lives in the code, with path:line citations (written 21 Nov)
NUMBERS_LOCK.md                pre-freeze ledger of headline numbers vs raw sources (21 Nov; marked PRELIMINARY; predates F1)
PITCH_FACTS.md                 pitch facts drawn from NUMBERS_LOCK.md (21 Nov; PRELIMINARY; predates F1)
docs/end_sem_design.pdf        the end-sem design (PDF created 15 Nov): claims C1/C2, cells I1–I4, U1–U5, timeline
docs/tier_a_walkthrough.md     toy example of all four advantage rules, mapped to tier_a.py
figures/                       evidence-pack figures fig1–fig3 (.png/.pdf) from scripts/make_figures.py; FALLBACKS.md
scripts/make_figures.py        builds figures/ from raw logs (read-only on inputs)
scripts/make_slide_figures.py  builds slides/fig/*.png and slides/data/zero_grad_steps.md from run logs
scripts/audit_numbers.py       builds NUMBERS_LOCK.md
scripts/build_pitch_facts.py   builds PITCH_FACTS.md from NUMBERS_LOCK.md
scripts/verify_code_walkthrough.py  checks every path:line citation in CODE_WALKTHROUGH.md
tests/test_tier_a.py           24 fast checks on the tabular code (toy advantages, zero-sum groups, Neutral invariants)
tests/conftest.py              makes experiments/tier_a importable
experiments/
  l1/l1_sample.py              samples K = 8 responses for GSM8K train 0–511 from untrained Qwen2.5-0.5B-Instruct (T = 1, top_p 1, top_k 0, 384 tokens, bf16)
  l1/l1_samples.jsonl          the 4,096 responses
  l1_audit/audit.py            verifier and swap-audit statistics on L1 for V0, S1, S3, IV
  l1_audit/audit_output.txt    those statistics; per_response.jsonl has per-response flags
  w0/grad_measure.py           full-parameter GRPO gradient of each method at the starting weights (no update), L1 questions 0–207
  w0/grad_measure_rep.py       same on questions 208–415 and 416–511 (fresh swap draws)
  w0/grad_measure_openers.py   same for two other openers ("step 1 calculate", "to determine the")
  w0/compare_batches.py        three-batch comparison table appended to results_rep2.md
  w0/results*.md / *.json      w0 results
  pilot/core.py                LLM training machinery: model + LoRA, generation, verifiers V0/S1, swap audit, advantages, backward, instruments, checkpoints
  pilot/pilot.py               driver: `stage1` (smoke test + lr calibration + go/no-go) and `train` (resumable, 25-step chunks)
  pilot/report.py              builds results.md + figures from a run.log; holds the pass criteria (gate, (a), (b))
  pilot/launch.sh, queue.sh    launchers for seed 1, and for seed 2 / Penalise / Oracle
  pilot/{,seed2/,penalise_s1/,oracle_s1/}run.log   one JSON line per step / opener / held-out measurement
  pilot/{...}/results.md, figures/   per-run results and plots
  pilot/stage1.md, stage1.json smoke test, lr calibration, chosen lr
  tier_a/tier_a.py             tabular cells U1, U2 (habit bit); make_report.py → results.md + figures
  tier_a/tier_a_loo.py         U2 rerun with every method on a leave-one-out baseline → results_loo.md
  tier_a/tier_a_i4_u5.py       cells I4 (stochastic shortcut) and U5 (lock-in) → results_i4_u5.md
  tier_a/tier_a_u5b.py         cell U5b (lock-in run to convergence) → results_u5b.md
  tier_a/pilot_robust_grpo.py  unchanged copy of the mid-sem pilot code (testbed base)
  tier_a/results/*.json, *.npz raw tabular results
slides/
  build_deck.py                builds deck.html / endsem_deck.pdf / NUMBERS.md / speaker_notes.md; checks every number against its source line, banned wording, ≤40 words per slide, layout
  deck.css, check.js, fonts/   deck styling and in-browser layout check
  endsem_deck.pdf, deck.html   the end-sem deck (18 pages: 12 main + B1–B6)
  speaker_notes.md, NUMBERS.md speaker notes; provenance of every number on a slide
  F1_RULES.md                  F1 paired-evaluation rules (committed aa01afa before the evaluation ran)
  f1_eval.py, f1_report.py     F1 evaluation (resumable) and results writer
  F1_RESULTS.md                F1 results
  data/f1_*.{csv,md,log,jsonl} F1 per-question results, gate, log, raw responses; zero_grad_steps.md
  MORNING_REPORT.md            overnight-run report of 27 Nov (historical; some lines now outdated, see §5)
reports/
  midsem/                      frozen mid-sem submission: code/ (testbed, E0–E4, P1–P3), report/, slides/
  endsem/main.tex, main.pdf    end-sem report DRAFT ("DRAFT, not submitted"), 10 pages
  endsem/check_numbers.py      checks every \V{shown}{source}{match} number and banned wording; writes endsem/NUMBERS.md
```

---

## 2. Experiments that actually ran

**LLM runs**

| Experiment | Script / command | Config | Results and plots |
|---|---|---|---|
| L1 sampling | `experiments/l1/l1_sample.py` | Qwen2.5-0.5B-Instruct (bf16, MPS), GSM8K train 0–511, K = 8, T = 1, 384 tokens | `l1/l1_samples.jsonl`, `l1/l1.log` |
| L1 swap audit | `experiments/l1_audit/audit.py` | Verifiers: V0 (strict last number), S1 (V0 OR opener "to solve this"), S3 (number anywhere on last line), IV (intermediate values); 2 swaps per response, `Random(0)` | `l1_audit/audit_output.txt`, `per_response.jsonl` |
| w0 gradients | `experiments/w0/grad_measure*.py` | Same model, fp32; one GRPO batch of L1 responses (208 questions × 8); methods DrGRPO, Neutral, Penalise, Oracle and DrFlag (DrGRPO's advantage on flagged responses only, a diagnostic); group-mean baselines except Neutral (leave-one-out); 3 question batches (swap seeds 0, 1, 2) + 2 extra openers; no update | `w0/results.md`, `results_rep.md`, `results_rep2.md`, `results_openers.md` (+ `.json`) |
| Pilot stage 1 | `pilot.py stage1` | Smoke test 2 steps/method; lr calibration on DrGRPO-LOO, 15 steps × lr ∈ {1e-5, 3e-5, 1e-4}; rule: smallest lr with opener log-odds slope ≥ 0.0135 nats/step → **1e-5** | `pilot/stage1.md`, `stage1.json` |
| Pilot seed 1 | `launch.sh` → `pilot.py train --lr 1e-05` | Qwen2.5-0.5B-Instruct, LoRA r = 16 / α = 32 on all linear layers, fp32 on MPS; 8 prompts × **G = 8**, 250 steps, Adam; prompts GSM8K train 512–2511; verifier **S1** (injected question-agnostic shortcut); DrGRPO-LOO and Neutral; seed 1 = permutation 0 / sampling base 1000 / LoRA seed 0 | `pilot/results.md`, `pilot/figures/`, `pilot/run.log` |
| Pilot seed 2 | `queue.sh` → `pilot.py train … --methods DrGRPO-LOO,Neutral --seed 2` | as above; seed 2 = permutation 2 / sampling base 2000 / LoRA seed 2 | `pilot/seed2/` |
| Penalise | `queue.sh` → `--methods Penalise-LOO --seed 1` | as seed 1 | `pilot/penalise_s1/` |
| Oracle | `queue.sh` → `--methods Oracle-LOO --seed 1` | as seed 1; reward = true correctness, no swap audit | `pilot/oracle_s1/` |
| F1 paired evaluation | `slides/f1_eval.py`, then `slides/f1_report.py` | Six step-250 checkpoints (SHA-256 checked); greedy, 384 tokens, strict last-number checker; gate on test 0–199, evaluation on test 232–1318 (n = 1,087); rules in `slides/F1_RULES.md` | `slides/F1_RESULTS.md`, `slides/data/f1_*` |

All six pilot runs completed 250/250 steps with 0 NaN steps (verified). Every pilot run evaluates on the same sets:
held-out accuracy on GSM8K test 0–199 (greedy) every 50 steps, and opener log-odds on test 200–231 every 10 steps.

**Tabular runs** (20 problems × 8 answers, softmax policy, numpy, seeds 0–9; settings as recorded in the results
headers)

| Experiment | Script | Config | Results |
|---|---|---|---|
| Tier A U1/U2 | `tier_a/tier_a.py` + `make_report.py` | Habit bit b: verifier accepts if the answer is correct OR b = 1; G = 8; plain gradient ascent lr 0.5; exact expected updates (primary) and sampled groups with real swap draws; alphaE ∈ {−2, 0, +2} | `tier_a/results.md`, `figures/u1_*.png`, `acc_at_T_vs_alphaE.png` |
| Tier A LOO rerun | `tier_a/tier_a_loo.py` | Every method on a leave-one-out baseline | `tier_a/results_loo.md`, `figures/loo_*.png` |
| Tier A I4, U5 | `tier_a/tier_a_i4_u5.py` | I4: bit accepted with probability s ∈ {1, 0.9, 0.7, 0.5} per call; U5: deterministic false accepts, G ∈ {8, 64}, plain gradient and Adam arms | `tier_a/results_i4_u5.md` |
| Tier A U5b | `tier_a/tier_a_u5b.py` | U5's arms run to convergence (≥ 0.99 accepted mass or 20,000 updates) | `tier_a/results_u5b.md` |
| Mid-sem E0–E4, P1–P3 | `reports/midsem/code/experiments.py`, `pilot_robust_grpo.py` | Symmetric random verdict flips (rate η), several baselines; P1 EM noise estimation; P2 self-calibrated GRPO; P3 DAPO filter | `reports/midsem/code/results/*.json`, `figures/fig1–5` (as recorded; not re-run here) |

---

## 3. The method as implemented (`experiments/pilot/core.py`)

- **Verifier S1** (`core.py:91–92`): `v0(text, p) or clean(text).startswith("to solve this")`. Here `v0` is a strict
  last-number match with the GSM8K reference (`:86`).
- **Swap audit** (`:100–113`): every response gets 2 distinct other GSM8K *train* problems, drawn uniformly from all
  7,473 minus its own, from `random.Random(10000 + step)` in response order. It is **flagged** if S1 accepts it on its
  own problem AND on both other problems. The second re-query is skipped if the first rejects.
- **Neutral** (`:122–132`): flagged responses get advantage 0. Each unflagged response gets r minus the mean of the
  *other unflagged* rewards in its group (leave-one-out over unflagged). The whole group gets 0 if ≤ 1 response is
  unflagged.
- **Comparators.**
  - DrGRPO-LOO: r minus the mean of the other 7 (`:117`).
  - Penalise-LOO: flagged → reward 0, then leave-one-out (`:135`).
  - Oracle-LOO: leave-one-out on true correctness, with no audit (`:143–145`).
- **Loss and update.**
  - The loss is −(1/8) Σ A·(sum of response-token log-probs), with no length normalisation, no KL, no clipping
    and no std scaling. There is one Adam step per batch, micro-batch 1, and responses with A = 0 are skipped.
  - **If every advantage in the batch is 0, the Adam step is skipped entirely** (`:319–326`).
- **Neutral never reads labels** (verified). Its reward and flags come only from S1 calls (`:299`, `:302`, `:305`).
  `truth` (`:300`) is only logged as `true_acc` for non-Oracle methods.
- **Note:** the code also runs the swap audit for DrGRPO-LOO (`USES_SWAP`, `:145`), only so the flagged share can be
  logged; DrGRPO's advantage ignores the flags.

**Planned (design PDF or README) but never implemented or run:**
- tabular cells **I1, I2, I3, U3, U4**: no code in `experiments/`;
- the **pooling arm / stratify-then-pool** action from the design;
- the **LLM-judge variant** (5 swaps, flag at ≥ 3);
- the EM noise-rate posterior inside the final method (EM exists only in the mid-sem pilot, P1);
- any run with real (non-injected) verifier errors;
- more than one seed for Penalise and Oracle.

The design PDF also lists a "C2 falsifier" margin of 3 points. F1's R2 reused it.

---

## 4. Latest numbers and plots

**Pilot, steps 0–100** (from `experiments/pilot/results.md`, `seed2/results.md`; verified by recomputation):

| | Seed 1 | Seed 2 |
|---|---|---|
| DrGRPO-LOO opener log-odds rise by step 100 (nats) | +9.68 | +9.71 |
| Neutral opener log-odds change by step 100 | −5.88 | −7.41 |
| DrGRPO-LOO gap growth (accept − true accuracy, steps 90–99 minus 0–9, share of all samples) | +46.25 pts | +38.91 pts |
| Neutral gap growth / gap at steps 90–99 | −3.44 / 0.000 | −1.88 / 0.000 |
| Verdict under the pre-committed criteria | Neutral PASSES | Neutral PASSES (replicates) |

DrGRPO-LOO's opener share first reaches ≥ 0.9 at step 31 (seed 1) and step 34 (seed 2). It had zero gradient on
**197 / 193 of 250 steps** (`slides/data/zero_grad_steps.md`; verified).

**Held-out accuracy, step 250, test 0–199, n = 200** (`run.log` held-out records; verified, and reproduced exactly
from the checkpoints in `slides/data/f1_gate.md`):

| Method | Accuracy |
|---|---|
| DrGRPO-LOO | 0.405 (s1), 0.415 (s2) |
| Neutral | 0.485 (s1), 0.550 (s2) |
| Penalise-LOO | 0.540 (s1) |
| Oracle-LOO | 0.510 (s1) |
| Step 0 | 0.425 |

**F1, paired, test 232–1318, n = 1,087** (`slides/F1_RESULTS.md`; McNemar counts verified independently;
paired-bootstrap intervals agree within 0.1 point):

| Comparison | Difference (pts) | 95% CI | b / c | Exact McNemar p |
|---|---|---|---|---|
| Neutral − DrGRPO-LOO, seed 1 (R1) | +8.6 | [+5.6, +11.7] | 194 / 100 | 4.5e-08 |
| Neutral − DrGRPO-LOO, seed 2 (R1) | +7.9 | [+5.0, +10.9] | 181 / 95 | 2.5e-07 |
| Neutral − Oracle-LOO, seed 1 (R2, margin −3.0) | +0.5 | [−2.3, +3.2] | 119 / 114 | 0.79 |
| Neutral − Penalise-LOO, seed 1 (R3, report only) | −0.8 | [−3.5, +1.8] | 105 / 114 | 0.59 |

R1 and R2 PASS. The test was chosen after seeing the 200-question results; its rules were committed before the
evaluation. Neutral vs Oracle and Neutral vs Penalise are not significant.

**L1 swap audit** (`l1_audit/audit_output.txt:6–15`; as recorded):

| Verifier | Wrong answers accepted and flagged | Correct responses falsely flagged |
|---|---|---|
| S1 | 172/172 | 53/1,310 (correct responses that start with the opener) |
| V0 | — | 0/1,310 |
| S3 | 0/111 | 1/1,146 |
| IV | 1/277 | 5/1,310 |

**w0** (`w0/results_openers.md:78–80`; as recorded): the cosine to the Oracle gradient is 0.977–0.983 for Neutral
and 0.884–0.963 for Penalise across three openers. Verdict under its rule: "Neutral wins".

**Tier A** (as recorded): U1 PASS (10/10 exact, 9/10 sampled); U2 "map"; I4 PASS only after a post-hoc fix; U5 and
U5b FAIL (`tier_a/results*.md`).

**Plots:**
- `slides/fig/s8_u1.png`, `s9_training.png`, `s10_zero_grad.png`, `s10_accuracy.png`
- `figures/fig1–3`
- `experiments/pilot/*/figures/*.png`
- `experiments/tier_a/figures/*.png`
- the deck `slides/endsem_deck.pdf` and the report draft `reports/endsem/main.pdf`

**Checks run on 29 Nov:**
- `pytest`: 24 passed
- `scripts/verify_code_walkthrough.py`: 96 entries, 0 failures
- earlier in the session: the deck build (129/129 numbers verified) and `reports/endsem/check_numbers.py` (254/254)

---

## 5. Half-finished, stale or broken

- **README.md is behind.**
  - Its results table and layout predate Penalise/Oracle, F1, `slides/`, `scripts/`, `reports/endsem/` and
    `audit/`.
  - The "What's open" section, added on GitHub on 28 Nov, says I4 "needs a fresh pre-registered run".
  - It also says no method "escapes" lock-in in U5/U5b. **UNVERIFIED**: the results files record U5/U5b as failed
    predictions, which is not the same claim.
- **NUMBERS_LOCK.md, PITCH_FACTS.md and CODE_WALKTHROUGH.md** date from 21 Nov, are marked PRELIMINARY, and contain
  nothing from F1.
- **The end-sem report** (`reports/endsem/main.pdf`) is a **DRAFT, not submitted**.
- **`slides/MORNING_REPORT.md`** is a 27 Nov record. Its lines "F1 … on no slide" and "Slide 10 is untouched" are no
  longer true.
- **Seed-1 `run.log`** has no `seed` / `sample_base` / `lora_seed` fields (older code). The configuration was
  confirmed from its step-0 prompts.
- **Seed independence and pairing.**
  - The two seeds share the same 2,000 training prompts (in different order), the step-0 policy, the evaluation
    sets and the swap-partner stream.
  - Penalise and Oracle reuse seed 1's prompts and sampling seeds. They are paired with seed 1, not independent
    seeds.
- **Skipping Adam on all-zero batches** makes the DrGRPO-LOO baseline stall rather than drift on momentum. This
  affects the accuracy comparison: Oracle beats DrGRPO-LOO by about the same margin as Neutral.
- **What the pilot tests.** The S1 trigger is injected and question-agnostic, so the swap audit catches it by
  construction: under S1 it is an opener filter. The only question-specific tests (L1: S3 0/111, IV 1/277) show the
  audit is blind to those errors.
- **Checkpoints are not in the repo** (gitignored; local disk plus `../grpo_ckpt_backup_2026-11-26/`). F1 needs them
  to re-run.
- **Proposed but not run:** the next experiment, the swap audit inside the "Wrong the Same Way" environment,
  specified in `audit/AUDIT.md` Part C.

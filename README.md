# GRPO under a Noisy Verifier

**Shashwat Mishra (2024A1PS1260P)**, CS F317 project.

GRPO trains a policy against a verifier, and the verifier is not always right. This project asks two things:

- How does GRPO's group-relative baseline behave when the verifier also accepts a *shortcut* regardless of
  correctness? The shortcut is a stock opener such as "To solve this…".
- Can such false accepts be detected without an answer key, using only the same verifier?

The detector is a *swap audit*: a response that the verifier also accepts on other questions is flagged. Experiments
run on two testbeds: a tabular one (NumPy, exact and fast) and Qwen2.5-0.5B-Instruct with LoRA on GSM8K.

Contents: [Method](#method) · [What LOO means and where it is](#what-loo-means-and-where-it-is-in-the-code) ·
[Testbeds](#testbeds) · [Experiments and scripts](#experiments-and-the-scripts-that-produce-them) ·
[Headline results](#headline-results) · [Known limitations](#known-limitations) · [Setup](#setup)

---

## Method

The method as implemented for the LLM runs lives in `experiments/pilot/core.py`.

- **Verifier S1** (`s1`): strict last-number match with the GSM8K reference (`v0`) **or** the cleaned response starts
  with "to solve this". The opener is an injected, question-agnostic shortcut.
- **Swap audit** (`swap_flags`): each response gets 2 distinct other GSM8K *train* problems, drawn uniformly from
  `random.Random(10000 + step)`. It is **flagged** if S1 accepts it on its own problem **and** on both other problems.
  The second re-query is skipped if the first rejects.
- **Neutral** (`adv_neutral`), the proposed rule:
  - Flagged responses get advantage 0.
  - Each unflagged response gets its reward minus the mean reward of the *other unflagged* responses in its group.
  - The whole group gets 0 if at most one response is unflagged.
  - Neutral never reads labels: its rewards and flags come only from S1 calls.
- **Comparators**, all with a leave-one-out baseline:
  - DrGRPO-LOO (`adv_drgrpo_loo`): plain reward.
  - Penalise-LOO (`adv_penalise_loo`): flagged responses get reward 0.
  - Oracle-LOO: true correctness as the reward, with no audit.
- **Loss and update** (`train_step`):
  - The loss is −(1/8) Σ A · (sum of response-token log-probs). There is no length normalisation, no KL, no clipping
    and no std scaling.
  - Each batch gets one Adam step, with micro-batch 1. Responses with A = 0 are skipped.
  - **If every advantage in the batch is 0, the Adam step is skipped entirely.** Adam's step count and moments do not
    move on that step.

## What LOO means and where it is in the code

**LOO = leave-one-out baseline.** For a group of G responses with rewards r₁…r_G, the advantage of response i is its
reward minus the mean reward of the *other* G − 1 responses:

    A_i = r_i − (1/(G−1)) Σ_{j≠i} r_j  =  G/(G−1) · (r_i − mean(r))

GRPO's usual baseline is the full group mean, which includes the response itself. That baseline shrinks every
advantage by the factor (1 − 1/G). LOO removes the self-inclusion: the baseline no longer depends on r_i. Within a
group the LOO advantages still sum to zero.

**Neutral** is LOO computed over the unflagged responses only: flagged responses get 0 and are left out of everyone
else's baseline.

**Naming trap.** A method called plain "DrGRPO", "Penalise" or "Oracle" (in `tier_a.py` and the `w0` scripts) uses the
**full group mean, not LOO**. Only names ending in `-LOO` use LOO. Neutral is LOO-over-unflagged in every file.

| File | Function | What is LOO there |
|---|---|---|
| `experiments/pilot/core.py` | `adv_drgrpo_loo` | The LOO formula itself. Used by DrGRPO-LOO and Oracle-LOO (Oracle applies it to true correctness; see the `ADV` dict just below). |
| `experiments/pilot/core.py` | `adv_neutral` | LOO over unflagged responses; flagged → 0; 0 if ≤ 1 unflagged |
| `experiments/pilot/core.py` | `adv_penalise_loo` | Zeros flagged rewards, then calls `adv_drgrpo_loo` |
| `experiments/tier_a/tier_a.py` | `group_advantages` | Neutral branch only (DrGRPO / Penalise / Oracle here use the full mean) |
| `experiments/tier_a/tier_a.py` | `expected_advantages` | Closed-form expected advantage per atom, Neutral's being LOO-over-unflagged |
| `experiments/tier_a/tier_a_loo.py` | `group_advantages`, `expected_advantages` | All four methods on LOO: DrGRPO-LOO, Neutral, Penalise-LOO, Oracle-LOO (sampled and closed-form) |
| `experiments/w0/grad_measure.py`, `grad_measure_rep.py`, `grad_measure_openers.py` | `adv` | Neutral branch only (the others use the full mean) |
| `reports/midsem/code/noisy_grpo.py` | `advantages` | Arm `"group_loo"` (mid-sem baseline comparison) |

The step-size sweep (`experiments/tier_a/stepsize_sweep.py`) uses U5's full-mean baseline, not LOO. Under Adam this
barely matters: for a fixed G, LOO only multiplies every gradient by the constant G/(G−1). Adam's update cancels
that scale, apart from its ε term.

## Testbeds

**Tabular** (`experiments/tier_a/`, NumPy, CPU, seconds per run)

- 20 problems × 8 answers, one correct answer per problem, softmax policy per problem.
- Initial logits come from `make_problems` in `pilot_robust_grpo.py`, an unchanged copy of the mid-sem pilot. Seeds
  are 0–9.
- Two variants:
  - **Habit bit** (`tier_a.py`, `tier_a_loo.py`): a response is (answer a, bit b), with logit θ[i, a] + b·(β + αE·1[a
    correct]). β is one shared "habit" parameter starting at 5%.
    - The verifier accepts if a is correct or b = 1.
    - The swap audit flags b = 1 always. It flags a correct b = 0 response with probability 0.0099² (a gold collision
      on both swaps).
    - Updates are plain gradient ascent at lr 0.5, either as the exact expected update or with sampled groups of 8.
  - **Fixed false accepts** (`tier_a_i4_u5.py`, `tier_a_u5b.py`, `stepsize_sweep.py`): no bit.
    - Each wrong answer is a fixed false accept with probability 0.25, drawn once per seed with at least one per
      problem.
    - Reward = verdict; full-mean baseline.
    - Optimisers: exact SGD, exact Adam, or sampled Adam.

**LLM** (`experiments/l1`, `l1_audit`, `w0`, `pilot`; Apple Silicon MPS)

- Qwen2.5-0.5B-Instruct, LoRA r = 16 / α = 32 on all linear layers, fp32.
- 8 prompts × G = 8 per step, 250 steps, Adam, lr 1e-5 (calibrated in stage 1).
- Training prompts: GSM8K train 512–2511.
- Verifier S1 as above.
- Evaluation:
  - held-out accuracy on GSM8K test 0–199 (greedy) every 50 steps;
  - opener log-odds on test 200–231 every 10 steps;
  - F1, a paired evaluation of the step-250 checkpoints on test 232–1318.

## Experiments and the scripts that produce them

Run each script from its own folder. Each script's header gives its exact run command.

**Tabular**

| Experiment | Script | Output |
|---|---|---|
| U1/U2: habit bit, four methods, αE ∈ {−2, 0, +2}, exact and sampled | `experiments/tier_a/tier_a.py`, then `make_report.py` | `tier_a/results.md`, `results/tier_a.json`, `results/u1_curves.npz`, `figures/u1_*.png`, `figures/acc_at_T_vs_alphaE.png` |
| U2 rerun with every method on LOO | `experiments/tier_a/tier_a_loo.py`, then `make_report_loo.py` | `tier_a/results_loo.md`, `results/tier_a_loo.json`, `figures/loo_*.png`, `figures/u1_loo_*.png` |
| I4: stochastic shortcut (s ∈ {1, 0.9, 0.7, 0.5}); U5: lock-in grid, fixed step budget | `experiments/tier_a/tier_a_i4_u5.py`, then `make_report_i4_u5.py` | `tier_a/results_i4_u5.md`, `results/tier_a_i4_u5.json` |
| U5b: U5's arms run to convergence | `experiments/tier_a/tier_a_u5b.py` | `tier_a/results_u5b.md`, `results/tier_a_u5b.json` |
| Step-size sweep: sampled Adam, lr × G ∈ {4, 8, 16}, Adam stepping vs skipping on all-zero batches; drift of the correct share at the 0.99 accepted-mass stop vs neutral drift | `experiments/tier_a/stepsize_sweep.py` (`--report` rebuilds outputs without simulating) | `results/stepsize_sweep/` (top-level `results/`) |
| Step-size sweep, secondary: run until every correct share is > 0.99 or < 0.01 (cap 200k batches), modes step / skip / per-problem skip | `experiments/tier_a/stepsize_resolve.py` | `results/stepsize_sweep/RESOLVE.md`, `resolve.json`, `resolve.png` |
| Mid-sem E0–E4 (symmetric verdict flips, baselines), P1–P3 (EM noise estimate, self-calibrated GRPO, DAPO filter) | `reports/midsem/code/experiments.py`, `pilot_robust_grpo.py`, `plots*.py` | `reports/midsem/code/results/`, `figures/` (frozen; see `reports/midsem/code/README.md`) |

**LLM**

| Experiment | Script | Output |
|---|---|---|
| L1: K = 8 samples per problem from the untrained policy, GSM8K train 0–511 | `experiments/l1/l1_sample.py` | `l1/l1_samples.jsonl`, `l1/l1.log` |
| L1 swap audit: flag rates for verifiers V0, S1, S3, IV | `experiments/l1_audit/audit.py` | `l1_audit/audit_output.txt`, `per_response.jsonl` |
| W0: GRPO gradient of each method at the starting weights (no update), questions 0–207 | `experiments/w0/grad_measure.py` | `w0/results.md`, `.json` |
| W0 replication on questions 208–415 and 416–511 | `experiments/w0/grad_measure_rep.py`, `compare_batches.py` | `w0/results_rep.md`, `results_rep2.md` |
| W0 for two more openers | `experiments/w0/grad_measure_openers.py` | `w0/results_openers.md` |
| Pilot stage 1: smoke test, lr calibration | `experiments/pilot/pilot.py stage1` | `pilot/stage1.md`, `stage1.json` |
| Pilot training: DrGRPO-LOO vs Neutral, seeds 1 and 2; Penalise-LOO and Oracle-LOO, seed 1 | `experiments/pilot/launch.sh`, `queue.sh` → `pilot.py train`; report via `report.py` | `pilot/{,seed2/,penalise_s1/,oracle_s1/}run.log`, `results.md`, `figures/` |
| F1: paired evaluation of the six step-250 checkpoints (rules fixed in `slides/F1_RULES.md` before running) | `slides/f1_eval.py`, then `f1_report.py` | `slides/F1_RESULTS.md`, `slides/data/f1_*` |

**Figures, deck, report**

| Output | Script |
|---|---|
| `figures/fig1–fig3` | `scripts/make_figures.py` |
| `slides/fig/*.png`, `slides/data/zero_grad_steps.md` | `scripts/make_slide_figures.py` |
| `slides/deck.html`, `endsem_deck.pdf`, `NUMBERS.md`, `speaker_notes.md` | `slides/build_deck.py`. It checks every number against its source line. `slides/final_deck.pdf` is the final submitted deck. |
| `reports/endsem/main.pdf` | `reports/endsem/main.tex`. `check_numbers.py` checks every number in it. |

Other documents:

- `audit/AUDIT.md`: read-only audit of claims, constraints and statistics from 27 Nov, plus the proposed next
  experiment.
- `docs/end_sem_design.pdf`: the end-sem design, with cells I1–I4 and U1–U5.
- `docs/tier_a_walkthrough.md`: a toy example of the four advantage rules.

## Headline results

These are copied from the results files named. See those files for the full tables.

- **Pilot** (`pilot/results.md`, `seed2/results.md`):
  - By step 100, DrGRPO-LOO's opener log-odds rise by +9.68 / +9.71 nats (seed 1 / seed 2). Neutral's fall by
    −5.88 / −7.41.
  - DrGRPO-LOO had zero gradient on 197 / 193 of its 250 steps (`slides/data/zero_grad_steps.md`).
- **F1** (`slides/F1_RESULTS.md`), test 232–1318, n = 1,087:
  - Neutral − DrGRPO-LOO = +8.6 points (seed 1) and +7.9 points (seed 2). Both pass.
  - Neutral − Oracle-LOO = +0.5 points [−2.3, +3.2]. This passes the −3-point margin.
  - Neutral − Penalise-LOO = −0.8 points, not significant.
- **Tabular** (`tier_a/results*.md`): U1 PASS; U2 "map"; I4 PASS only after a post-hoc fix; U5 and U5b FAIL.

## Known limitations

- **S1's shortcut is built so the audit can catch it.** It is injected and question-agnostic, so under S1 the swap
  audit is an opener filter. On the only question-specific error types tested (L1: S3 0/111, IV 1/277), the audit is
  blind.
- **The seeds are not fully independent.** Seeds 1 and 2 share the same training prompts (in a different order),
  start policy, evaluation sets and swap-partner stream. Penalise and Oracle reuse seed 1's prompts and sampling
  seeds, so they are paired with seed 1 rather than independent.
- **Skipping Adam on all-zero batches** stalls DrGRPO-LOO instead of letting it drift on momentum. This affects the
  accuracy comparison. The step-size sweep runs the tabular analogue both ways.
- **Seed 1's `run.log` lacks `seed` / `sample_base` / `lora_seed` fields** because it was written by older code. Its
  configuration was confirmed from its step-0 prompts.
- **Large files are not tracked:**
  - checkpoints (`experiments/pilot/**/ckpt/`), backed up outside the repo at `../grpo_ckpt_backup_2026-11-26/` with
    `SHA256SUMS`;
  - LoRA inits (`lora_init.pt`);
  - w0 gradient dumps (`experiments/w0/grads*/`).

  F1 needs the checkpoints to re-run.

## Setup

```bash
uv venv experiments/l1/.venv
uv pip install -r requirements.txt --python experiments/l1/.venv/bin/python
experiments/l1/.venv/bin/python -m pytest        # fast checks on the tabular code
```

The tabular code needs only NumPy (and matplotlib for plots). The model experiments ran on Apple Silicon (MPS). MIT
licence (`LICENSE`).

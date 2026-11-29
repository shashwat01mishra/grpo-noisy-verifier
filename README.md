# GRPO under a noisy verifier

GRPO trains a policy against a verifier, and the verifier is not always right. This project asks two things:

1. **How does GRPO's baseline behave when the verifier is flawed?** In particular, when the verifier also accepts
   a *shortcut* (a stock opener such as "To solve this…") whether or not the answer is correct, does the policy learn the shortcut?
2. **Can the verifier's flaws be detected without an answer key, and used to make training robust?**
   The detector here is a *swap audit*: an accepted response that the verifier also accepts on other questions
   was not accepted for its content, so it is flagged.

Experiments run on a tabular testbed (fast, exact) and on a real model, Qwen2.5-0.5B-Instruct with LoRA, on GSM8K.

## Methods compared

All four are group-relative advantage estimators over G sampled responses per question.

| Method | Treatment of flagged responses |
|---|---|
| **DrGRPO / DrGRPO-LOO** | none; the plain group baseline (mean, or leave-one-out) |
| **Neutral** | set aside: advantage 0, others scored only against each other |
| **Penalise** | treated as failures (also punishes flagged responses that were actually correct) |
| **Oracle** | uses ground truth, ignores the verifier (upper bound) |

A worked toy example of all four is in [`docs/tier_a_walkthrough.md`](docs/tier_a_walkthrough.md).
The design (14 Nov) and its cell pass rules are in [`docs/end_sem_design.pdf`](docs/end_sem_design.pdf).

## Results so far

Verdicts below are the recorded outcomes under each experiment's pass rules; each links to the full write-up.
Git history shows the rules preceding the run only for the pilot: the gate and pass criteria in `pilot/report.py`
(commit `5e47fb6`) were committed before the seed-1 250-step runs started, after the smoke test and learning-rate
calibration. For `tier_a` and `w0`, code and results were committed together, so the history cannot show when those
rules were set. I4 passed only after a post-hoc fix to how its formula was evaluated.

| Experiment | What it measures | Recorded outcome |
|---|---|---|
| [`pilot`](experiments/pilot/results.md) (seed 1, 250 steps) | Does DrGRPO-LOO learn the opener shortcut, and does Neutral avoid it? | Gate passed (opener log-odds +9.68 for DrGRPO-LOO). Neutral **passes**: opener rise −5.88 nats; accept-vs-true-accuracy gap grew +46.3 points for DrGRPO-LOO and −3.4 for Neutral. |
| [`pilot/seed2`](experiments/pilot/seed2/results.md) | Replication on a second seed | Gate passed (+9.71); Neutral **passes**. |
| [`tier_a`](experiments/tier_a/results.md) U1 | Tabular testbed with a shared habit bit | **PASS** (exact: 10/10 seeds; sampled: 9/10) |
| [`tier_a`](experiments/tier_a/results_i4_u5.md) I4 | Stochastic shortcut, s ∈ {1, 0.9, 0.7, 0.5} | **PASS after post-hoc fix** (per-problem m_0) |
| [`tier_a`](experiments/tier_a/results_i4_u5.md) U5 / [U5b](experiments/tier_a/results_u5b.md) | Lock-in under deterministic false accepts | **FAIL** (both, recorded as-is) |
| [`tier_a`](experiments/tier_a/results.md) U2 | Which method is best, by regime | **map** (no single winner under the rule as written) |
| [`w0`](experiments/w0/results_openers.md) | Gradient direction at the starting weights: cosine of each method's gradient to the best one, per opener | **Neutral wins** (within 0.03 of the best under every opener; Penalise falls outside under at least one). |

Failed cells are kept in the record deliberately.

## Repository layout

```
experiments/        one folder per experiment, with its own code, logs and results.md
  l1/               sample K responses per GSM8K problem from the untrained policy
  l1_audit/         audit statistics on those samples (swap-audit flag rates, opener base rates)
  w0/               GRPO gradient at the starting weights (measurement only, no update)
  pilot/            training pilot: DrGRPO-LOO vs Neutral vs Penalise vs Oracle
  tier_a/           tabular testbed with a shared habit bit (cells U1, U2, I4, U5)
docs/               design notes and walkthroughs
reports/midsem/     frozen mid-sem submission (self-contained): code/, report/ (LaTeX + PDF), slides/
requirements.txt    pinned Python dependencies
```

Paths written inside the experiments' own `results.md` files are relative to `experiments/`
(`pilot/report.py` means `experiments/pilot/report.py`). Experiments read each other through sibling paths
(`w0` reads `../l1/l1_samples.jsonl`), so keep them together. Every script writes next to itself.

## Reproducing

```bash
uv venv experiments/l1/.venv
uv pip install -r requirements.txt --python experiments/l1/.venv/bin/python
```

Each script's header gives its run command (offline Hugging Face flags, `caffeinate`, and so on). Run scripts from
their own folder, for example `cd experiments/tier_a && ../l1/.venv/bin/python make_report.py`.
The tabular experiments (`tier_a`, `reports/midsem/code`) are plain NumPy and need no GPU (the mid-sem code takes about 20 s and 2 min on a laptop). The model experiments
(`l1`, `w0`, `pilot`) were run on Apple Silicon (MPS).

## Tests

Fast checks on the deterministic tabular code (toy-example advantages, zero-sum and Neutral leave-one-out identities,
and the `tier_a` report scripts reproducing the recorded `results*.md` in a temp copy). About 7 s, no GPU:

```bash
uv pip install pytest --python experiments/l1/.venv/bin/python && experiments/l1/.venv/bin/python -m pytest
```

The model experiments (`l1`, `w0`, `pilot`) are not unit-testable; their recorded `results.md` files are the evidence.

Not tracked in git: model checkpoints (`pilot/*/ckpt`), the LoRA init, and about 53 GB of gradient dumps under `w0/grads*`.

## Stack

Python · PyTorch · Hugging Face Transformers, PEFT (LoRA) and Datasets · NumPy · Matplotlib · pytest.
Exact versions are pinned in `requirements.txt`.

## What's open

Taken from the recorded outcomes above:

- **Lock-in under deterministic false accepts (U5, U5b) fails.** No method tested escapes
  it in the tabular testbed, and both failures are recorded as-is.
- **No single method wins every regime (U2).** The rule as written produces a map of
  regimes rather than a winner.
- **The stochastic-shortcut cell (I4) passed only after a post-hoc fix** (a per-problem m_0).
  It needs a fresh pre-registered run before the pass counts.
- **The model-scale evidence is two pilot seeds** of 250 steps on a 0.5B model.

## License

MIT. See `LICENSE`.

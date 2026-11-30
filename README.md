# GRPO under a Noisy Verifier

**Shashwat Mishra (2024A1PS1260P)**, CS F317 project.

GRPO trains a policy against a verifier, and the verifier is not always right. This project asks how GRPO's group-relative baseline behaves when the verifier also accepts a *shortcut* (a stock opener such as "To solve this…") regardless of correctness, and whether such false accepts can be detected without an answer key, using only the same verifier (a *swap audit*: a response the verifier also accepts on other questions is flagged). Experiments run on a tabular testbed (fast, exact) and on Qwen2.5-0.5B-Instruct with LoRA on GSM8K.

## Setup

```bash
uv venv experiments/l1/.venv
uv pip install -r requirements.txt --python experiments/l1/.venv/bin/python
experiments/l1/.venv/bin/python -m pytest        # fast checks on the tabular code
```

Run each script from its own folder; each script's header gives its exact run command. The tabular code is NumPy only (no GPU); model experiments were run on Apple Silicon (MPS).

## Scripts

| Script | Experiment |
|---|---|
| `experiments/l1/l1_sample.py` | L1: sample K responses per GSM8K problem from the untrained policy |
| `experiments/l1_audit/audit.py` | L1 audit statistics (swap-audit flag rates, opener base rates) |
| `experiments/w0/grad_measure.py` | W0: GRPO gradient at the starting weights of Qwen2.5-0.5B-Instruct |
| `experiments/w0/grad_measure_rep.py` | W0 held-out replication (questions 208–415) |
| `experiments/w0/grad_measure_openers.py` | W0 for two more shortcut openers |
| `experiments/pilot/pilot.py`, `report.py` | Training pilot (DrGRPO-LOO vs Neutral vs Penalise vs Oracle) and its report |
| `experiments/tier_a/tier_a.py` | Tabular testbed, cells U1/U2 (shortcut habit bit) |
| `experiments/tier_a/tier_a_loo.py` | Tabular rerun with a common leave-one-out baseline |
| `experiments/tier_a/tier_a_i4_u5.py`, `tier_a_u5b.py` | Tabular cells I4, U5, U5b (lock-in grid) |
| `reports/midsem/code/experiments.py` | Frozen mid-sem experiments |
| `scripts/make_figures.py` | Figures in `figures/` |

## Results

- Per-experiment results: `experiments/*/results*.md`
- Figures: `figures/` (fig1–fig3, PNG + PDF), `reports/endsem/figures/`
- End-sem report: `reports/endsem/main.pdf` (every number checked: `python reports/endsem/check_numbers.py`)
- Final slides: `slides/final_deck.pdf` (`slides/endsem_deck.pdf` is the earlier build from `deck.html`)
- Not tracked (size): checkpoints, LoRA init, gradient dumps under `experiments/w0/grads*`.

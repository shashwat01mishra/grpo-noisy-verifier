# Figure fallbacks and notes

PRELIMINARY (pre-freeze). Written by `scripts/make_figures.py`.

- fig1A: gap = accept − true_acc per step (64 responses/step), shown as a trailing 10-step mean (complete windows only, first point at step 9); raw per-step values are in the run.log files.
- fig1B/fig2: step 250 = after all 250 updates; steps in the logs are numbered 0–249 and held-out/opener records are written at step 0, 50/10, …, 250. SE = sqrt(p(1−p)/N), N = 200 (the logged `n`).
- Penalise-LOO and Oracle-LOO exist for seed 1 only (no seed-2 run in the repo); they are drawn solid only.
- fig3A: the shortcut-bit series in tier_a/results/u1_curves.npz exist for DrGRPO, Neutral, Penalise, Oracle (the group-mean tier_a run). DrGRPO-LOO has NO bit series: u1_loo_curves.npz holds only `accept` and `acc` for DrGRPO-LOO/DrGRPO, and tier_a_loo.json's summary has DrGRPO-LOO bit only at T and 3T. So panel A shows DrGRPO (group-mean baseline) vs Neutral, exact mode, mean over seeds 0–9 with min–max band — NOT DrGRPO-LOO.
- fig3B: w0's gradient methods are named DrGRPO / Neutral / Penalise / Oracle (group-mean baseline; no -LOO suffix), so the bars are labelled DrGRPO, Neutral, Penalise — not DrGRPO-LOO. 'to solve this' = batch 1 (experiments/w0/results.json, k = 208); the other two openers = experiments/w0/results_openers.json (O1, O2, same k = 208, seed 0). One batch, one swap draw, no error bars (as results_openers.md says).
- Colours: DrGRPO and Penalise (w0 / tier_a, group-mean) use a lighter tint of the hue of DrGRPO-LOO / Penalise-LOO; they never appear in the same figure as their -LOO sibling.

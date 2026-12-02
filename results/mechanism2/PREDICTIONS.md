# Mechanism, part 2: predictions

Committed before any simulation or analysis for this task. Builds on `results/mechanism/` (commits fb967f7..ef3b861).

## Predictions (verbatim)

```
 Q1 (null recalibrated): with null noise calibrated on early increments, the null slope is still
     < 0 and observed − null CI > 0 in ≥ 50/54 cells; the magnitudes shrink compared with mechanism/.
 Q2 (crossing): P(lock correct | start) crosses the identity line near 0.5 and is close to
     symmetric around it. If the crossing is < 0.4 or the curve is clearly non-linear, Q2 FAILS.
 Q3 (closed loop): the predicted change in the logit gap, Σ η·(m̂_c/(√v̂_c+ε) − m̂_w/(√v̂_w+ε)),
     explains ≥ 80% of the variance (R²) of the actual change in θ_c − θ_w across problems, at every G.
 Q4 (knee): the ε at which the slope-vs-ε curve rises out of its flat part lies within one
     decade of the median √v̂_w (minority coordinate), measured at the same (lr, mode) cell.
```

## Decision rules (fixed here, before running; the predictions above are not edited)

Common.
- A "batch" is one sampled batch (the sweep's `n`). In skip mode a skipped batch counts and its increment is 0.
- c = the correct answer. For Q1 and Q3, w = the accepted wrong answer with the largest start probability (the
  correct answer's main rival; every problem has at least one). For Q4, w = the minority coordinate as in
  mechanism/ P5: the accepted answer with the smallest current probability.
- Bootstrap: as in mechanism/, two-stage (seeds, then problems within each drawn seed), 10,000 replicates,
  percentile 95% CI, weight seed 2024. "CI > 0" = lower bound above 0.
- Any re-run must reproduce the stored results exactly (stated per step) before it is used.

Q1 (step 1).
- Early window of a problem: batches 1..k_p, where k_p is the number of batches completed before its correct
  share first differs from its start by more than 0.02 (the whole run if it never does). K per cell is
  reported as the median k_p over the cell's 200 problems (with min–max).
- Per-step variance σ² = pooled within-problem variance of Δ(θ_c − θ_w) over the early windows (deviations
  from each problem's own early mean, df = k_p − 1; problems with k_p < 2 contribute nothing). Using
  deviations from the problem's own mean keeps the drift out of the noise estimate.
- New null: every accepted logit gets an independent N(0, σ²/2) increment per batch (so θ_c − θ_w has
  per-batch variance σ²), for the number of batches the problem's run actually took to the 0.99 stop; same
  start θ, same null draws (K = 2000, seed 9001) as mechanism/. σ² is re-estimated in every bootstrap replicate.
- PASS iff, out of 54 cells: new null slope < 0 in ≥ 50; observed − null CI > 0 in ≥ 50; |new null slope| <
  |old null slope| in ≥ 50; new (observed − null) point estimate < old in ≥ 50.

Q2 (step 2).
- Cells: RESOLVE cells with resolved fraction ≥ 0.9 in `results/stepsize_sweep/resolve.json` (re-run, must
  reproduce its resolved fraction, resolved count, cap fraction and P(LC | resolved) − start for every cell).
- Bins: 10 equal-count bins of start share over the cell's resolved problems (edges fixed on the full sample).
- Logistic: maximum-likelihood fit on resolved problems, f(s) = 1 / (1 + exp(−k (s − x0))). Crossing x* = root
  of f(x) = x in [0.02, 0.98] with f'(x*) > 1 (if several, the one closest to x0; if none, the cell fails).
  Steepness = f'(x*). CIs by refitting in every bootstrap replicate.
- "Clearly non-linear": count-weighted least squares of the 10 bin values P(LC) on 1, x, x², x³ with
  x = bin mean start − 0.5; non-linear if the 95% CI of the x² or the x³ coefficient excludes 0.
- PASS iff in every qualifying cell x* ∈ [0.4, 0.6] and the curve is not clearly non-linear.
- 2c: "non-trivial mass" = probability > 0.01 at any batch of the run, start included. Q2 is decided on all
  resolved problems; the restricted repeat (exactly 2 such accepted answers) is reported, not used to decide.

Q3 (step 3).
- Re-run mechanism/ step 2 (lr 0.05, step mode, G ∈ {4, 8, 16}, seeds 0–9, to the 0.99 stop), logging m̂ and √v̂
  for c and w at every batch. Predicted = Σ_t lr·(m̂_c/(√v̂_c+ε) − m̂_w/(√v̂_w+ε)); actual = (θ_c − θ_w) at the
  stop minus at the start. Per G over its 200 problems: R² of the OLS fit of actual on predicted, and its slope.
- PASS iff R² ≥ 0.8 at all three G.
- Note before running: in step mode Adam changes θ by exactly lr·m̂/(√v̂+ε) on every batch, so predicted equals
  actual up to floating-point rounding. Q3 can only fail through a bug or a logging mismatch; a PASS confirms
  the bookkeeping, not a mechanism.

Q4 (step 4).
- Re-run the mechanism/ step-3 ε sweep (sampled Adam, G = 4, lr ∈ {0.005, 0.05, 0.5}, both modes,
  ε ∈ {1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1}), reproducing `results/mechanism/step3_optim.json` slopes exactly.
- Knee = the smallest ε on the grid at which the paired-bootstrap CI (same replicate rows) of
  slope(ε) − slope(1e-8) has lower bound > 0. No such ε → no knee → the curve fails.
- Median √v̂_w: at ε = 1e-8, same (lr, mode), over all (seed, problem, batch ≥ 1) up to the 0.99 stop, w the
  minority at that batch. Entries with √v̂_w = 0 (w never sampled, so ε cannot matter for it) are excluded and
  their fraction reported.
- PASS iff |log10(knee / median √v̂_w)| ≤ 1 for all 6 curves.

Revised numbers (step 5). Rebuild the new null for every observed − null magnitude in `results/mechanism/README.md`
(step 1 cells, step 3 SGD cells, step 3 ε cells; the latter two re-run with logging, reproduced exactly) and show
old vs new side by side. The mechanism/ verdicts are not changed; the README reports what each would be under the new null.

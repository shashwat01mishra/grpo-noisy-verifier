# Mechanism of rich-get-richer under sampled Adam: predictions

Committed before any simulation or analysis for this task.

## Predictions (verbatim)

```
 P1 (SNR): under sampled Adam, (observed − null) slope shrinks monotonically as G goes 4 → 8 → 16 at every lr/mode.
 P2 (SNR, direct): per-coordinate |m̂|/√v̂ is larger for the majority accepted answer than the minority,
     and the gap shrinks with G.
 P3 (SGD): sampled SGD shows a positive slope above null, at least as large as sampled Adam's
     at matched speed.
 P4 (eps): under sampled Adam at G=4, slope rises smoothly with ε and saturates near the SGD slope.
 P5 (exact Adam + eps): under exact Adam, shares stay constant until the minority's gradient scale
     s_w·√v̂ reaches ~ε; after that, drift is toward the majority, and the minority starts drifting first.
 P6 (resolution): the binned slope at resolution stays positive (majority bins gain, minority bins lose).
```

## How each prediction is decided (fixed here, before running; the predictions above are not edited)

Common definitions.

- Slope = OLS slope of (final − start) correct share on start share over a cell's 200 problems
  (10 seeds × 20 problems), as in `stepsize_sweep.py` `slope_fn`.
- Zero-drift logit-walk null. Each accepted answer's logit gets an independent N(0, τ²) increment
  (rejected answers do not enter the correct share). Increments have zero mean for every accepted answer,
  correct or not. The null share is the correct answer's share of accepted mass after the increment.
  τ is one number per cell (G, lr, mode), matched so the null's mean squared change E[(s_null − s0)²]
  equals the cell's observed E[(s1 − s0)²]. Null slope = OLS slope of E[s_null − s0 | problem] on s0,
  with K = 2000 draws per problem (repeated with a second independent set of draws to report its Monte
  Carlo error). If the observed spread exceeds the most the null can reach, τ is set to the top of its
  grid and the cell is flagged. In every bootstrap replicate τ is matched again on the resampled problems.
- Bootstrap (new, used for every CI in this task): two-stage, resample the 10 seeds with replacement,
  then the 20 problems within each drawn seed with replacement; 10,000 replicates; percentile 95% CI.
  The old bootstrap (seeds only, all 20 problems of each drawn seed) is reported alongside for widths.
- "CI > 0" means the lower 2.5% bound is above 0.

P1. From the existing sweep (`results/stepsize_sweep/per_problem.npz`), per (lr, mode) pair (9 × 2 = 18),
diff_G = observed slope − null slope (point estimates). PASS iff diff_4 > diff_8 > diff_16 in all 18 pairs.
Deciding number: how many of the 18 pairs are strictly decreasing. If P1 fails, steps 2–4 are not run.

P2. Step 2 re-runs sampled Adam, step mode, lr = 0.05 (U5b's lr), G ∈ {4, 8, 16}, seeds 0–9, to the 0.99
stop, logging Adam's m̂ and √v̂ for every coordinate at every step. Per problem and step (steps ≥ 1), among
accepted answers: majority = the accepted answer with the largest current probability; minority = every
other accepted answer. q = |m̂| / (√v̂ + ε), Adam's normalised step size. Per G, gap = mean q (majority) −
mean q (minority), pooled over steps and problems. PASS iff the gap's CI > 0 at every G and the point
estimates order gap_4 > gap_8 > gap_16. Deciding numbers: the three gaps and their CIs.

P3. Three Adam lrs: 0.005, 0.05, 0.5. For each, the SGD lr is found by bisection on log(lr) so that sampled
SGD's median batches to the 0.99 stop (G = 8, step mode, seeds 0–9) is as close as possible to Adam's median
for that lr at G = 8, step mode (Adam medians from `results/stepsize_sweep/resolve.json` `n99`). Sampled SGD:
theta += lr · sampled_grad, everything else as the sweep; cap 200,000 batches. Run at all G and both modes.
PASS iff in all 18 matched cells (3 lr × 3 G × 2 modes) the SGD (observed − null) CI > 0 AND the SGD
(observed − null) point estimate ≥ sampled Adam's at the matched Adam lr, same G and mode.
Deciding numbers: the count of the 18 cells meeting each condition.

P4. Sampled Adam, G = 4, the three lrs above, ε ∈ {1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1} (or the reduced set
if the time estimate forces a cut), both modes, cap 200,000 batches. PASS iff for every (lr, mode) the
observed slope point estimates are non-decreasing in ε, AND the CI of [slope at the largest ε − matched SGD
slope at G = 4, same mode] contains 0. Deciding numbers: count of (lr, mode) curves that are non-decreasing,
and the six differences at the largest ε with CIs.

P5. Replay U5b's exact-Adam arm (deterministic; must reproduce `tier_a_u5b.json`). Per problem, w = the
accepted answer with the smallest current probability. The crossing step is the first step at which
√v̂_w < 10·ε (Adam's denominator compares √v̂ with ε). The literal product s_w·√v̂_w (s_w = w's share of
accepted mass) is reported too, but the √v̂_w reading decides. If no problem crosses within the run: NOT RUN
(prerequisite never reached). If some do: PASS iff, for crossing problems, every accepted share is within
0.01 of its start up to the crossing, and the minority's share falls between the crossing and the end of the
run in ≥ 90% of them.

P6. Re-run the RESOLVE cells (`stepsize_resolve.py` settings, 200k cap) that have ≥ 90% of problems resolved
in `results/stepsize_sweep/resolve.json`, saving each problem's final share (must reproduce the saved cell
summaries). Bins of start share: [0, 0.2), [0.2, 0.35), [0.35, 0.5), [0.5, 0.7), [0.7, 1]. Among resolved
problems, per bin: P(locked-correct) − mean start share. Binned slope = count-weighted least-squares slope of
that bin-level excess on bin mean start share. PASS iff the binned slope's CI > 0 in every qualifying cell.
Deciding number: count of qualifying cells with CI > 0.

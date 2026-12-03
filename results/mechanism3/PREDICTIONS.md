# Mechanism, part 3: predictions

Committed before any simulation or analysis for this task. Builds on `results/mechanism/` and `results/mechanism2/`.

## Predictions (verbatim)

```
 R1 (plurality): with x = log(s_c / s_r) at start, where r = the accepted wrong answer with the largest
     start share, the logistic fit of P(lock correct | x) crosses x = 0 (CI contains 0)
     in ≥ 18/22 RESOLVE cells (≥ 90% resolved). Use all problems.
 R2 (second bias): (a) report the verifier's false-negative rate on the correct answer for every cell config,
     from the code/config itself. (b) Define two-answer problems by construction (exactly one accepted
     wrong answer in the verifier spec), not by trajectory. Prediction: if the FN rate = 0, the two-answer
     crossing CI contains 0.5 in ≥ 80% of cells; if the FN rate > 0, the crossing is > 0.5. If (b) gives
     < 20 problems per cell, say so and pool across cells with the same G.
 R3 (predictive SNR): estimate r(p, G) = E[m̂/(√v̂+ε)] for one coordinate under stationary sampling
     at fixed p and G (Monte Carlo of the coordinate's own gradient stream, using the same GRPO advantage and
     Adam settings, at a grid p ∈ {0.02..0.98}). Predict each problem's early drift per step as
     η·(r(p_c,G) − r(p_r,G)) at its start shares. Compare with the actual mean drift over that
     problem's first K steps (K as defined in mechanism2). Prediction: R² ≥ 0.5 per G at lr 0.05
     step mode, and the slope of actual on predicted is in [0.5, 2].
 R4 (knee, right statistic): redo the Q4 comparison using (a) √v̂_w weighted by |m̂_w| and (b) √v̂_w only
     on steps where the minority's gradient ≠ 0. Prediction: the knee is within one decade of
     statistic (a) in ≥ 5/6 curves. Report (b) as secondary.
```

## Decision rules (fixed here, before running; the predictions above are not edited)

Common.
- Cells: the 22 RESOLVE cells with resolved fraction ≥ 0.9 in `results/stepsize_sweep/resolve.json`. Their
  per-problem outcomes are reused from `results/mechanism2/resolve_cells.npz` (already checked against
  `resolve.json` in mechanism2); start quantities are recomputed from `u5_env` and must match its `s0` exactly.
- Locked correct = final correct share > 0.99. The lock outcome exists only for resolved problems (share > 0.99
  or < 0.01), so "all problems" in R1 means all resolved problems, with no restriction on how many answers
  are accepted. Unresolved problems (≤ 10% per cell) are excluded and their count reported.
- c = correct answer; r = the accepted wrong answer with the largest start probability (as w in mechanism2 Q1/Q3).
- Bootstrap: two-stage (seeds, then problems within seed), 10,000 replicates, weight seed 2024, percentile 95% CI.
- Logistic fits: weighted maximum likelihood, refitted in every bootstrap replicate (same Newton routine as
  mechanism2: logit clipped to ±50, step capped at 5, ridge 1e-9). Replicates where the fit has no finite
  crossing are dropped from the CI and their fraction is reported.

R1. x = log(s_c / s_r) = θ_c − θ_r at start. Fit P(lock correct | x) = sigmoid(a + b x). Crossing = the x where
the fit equals 0.5, x50 = −a / b. PASS iff the x50 CI contains 0 in ≥ 18 of the 22 cells.

R2. (a) The false-negative rate on the correct answer is read from the code that builds every cell's verifier
(`tier_a_i4_u5.py` `u5_env`, used by the sweep, resolve and mechanism scripts), with file and line.
(b) Two-answer problem = exactly one accepted wrong answer in `u5_env`'s accept table (fixed per seed, the same
problems in every cell). Crossing = mechanism2's definition: root x* of f(x) = x in [0.02, 0.98] with f'(x*) > 1
(closest to x0 if several), f the logistic fit of P(lock correct | start correct share) on that cell's resolved
two-answer problems. If every cell has ≥ 20 resolved two-answer problems, the unit is the cell (22 units);
otherwise cells are pooled by G (3 units). FN rate = 0 branch: PASS iff the x* CI contains 0.5 in ≥ 80% of
units (≥ 18/22, or 3/3 if pooled). FN rate > 0 branch: PASS iff the x* CI lower bound > 0.5 in ≥ 80% of units.

R3. Coordinate gradient stream, exactly the coordinate's component of `sampled_grad`: each batch draws a group of
G from three categories (this answer: probability p·q; other accepted answers: (1 − p)·q; rejected: 1 − q),
n_a ~ Bin(G, pq), n_o ~ Bin(G − n_a, (1 − p)q / (1 − pq)), g = (n_a / G)·(1 − (n_a + n_o) / G). Here p is the
answer's share of accepted mass and q the problem's accepted mass. The stream depends on q as well as p, so r is
tabulated as r(p, q, G); the r(p, G) table and heatmap in the README are at the q grid point nearest the median
start accepted mass. Grids: p ∈ {0.02, 0.06, …, 0.98} (25), q ∈ {0.05, 0.15, 0.3, 0.45, 0.6, 0.8}, G ∈ {4, 8, 16}.
Adam β = (0.9, 0.999), ε = 1e-8, from a zero state; r = mean of m̂/(√v̂+ε) over steps 4,001–8,000 (steps 1–4,000
discarded as burn-in) over 400 independent chains per grid point. Run with two RNG seeds; converged if
max |r1 − r2| / max(|r1|, |r2|) < 0.01 over grid points with max(|r1|, |r2|) ≥ 0.01 (smaller entries reported
by absolute difference). If not converged, double the chains and repeat, at most twice. r = mean of the two seeds.
Prediction per problem: lr·(r(s_c, q, G) − r(s_r, q, G)), bilinear in (p, q), clamped to the grid.
Actual: the mechanism2 step-3 replay (lr 0.05, step mode, G ∈ {4, 8, 16}, seeds 0–9, reproducing
`per_problem.npz`); with k_p from mechanism2 (batches before the correct share first moves by > 0.02),
actual = (θ_c − θ_r at batch k_p − at start) / k_p; problems with k_p = 0 are excluded and counted.
Per G: OLS of actual on predicted. PASS iff R² ≥ 0.5 and slope ∈ [0.5, 2] at all three G.

R4. Re-run mechanism2's ε = 1e-8 cells (G = 4, lr ∈ {0.005, 0.05, 0.5}, both modes), additionally logging m̂_w
and the batch gradient g_w for the minority w (as in mechanism2 Q4: the accepted answer with the smallest
probability after the batch). Must reproduce `mechanism2/eps_cells.npz` final shares and √v̂_w exactly.
(a) = median of √v̂_w over (seed, problem, batch) weighted by |m̂_w| (entries with √v̂_w = 0 have m̂_w = 0 and
weight 0). (b) = plain median of √v̂_w over entries whose batch gradient g_w ≠ 0. Knee ε from
`mechanism2/step4_knee.json`. PASS iff |log10(knee / (a))| ≤ 1 in ≥ 5 of the 6 curves; (b) reported only.

Claim status (README): S1–S3 are marked SUPPORTED / REFUTED / OPEN after all four steps, citing the files the
evidence comes from. These are judgments made after seeing the results, not preregistered rules.

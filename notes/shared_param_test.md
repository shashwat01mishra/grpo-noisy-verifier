# Does Adam's cancellation of the drift survive shared parameters?

Tabular testbed only, no LLM. Code: `experiments/tier_a/shared_param.py` (`check`, `time`, `run`). Every number below is
in `notes/shared_param_test.json`. Run on 7 Dec 2026, about 6 min on CPU.

## Setup

- **Testbed.** U5b's: seeds 0–9 × 20 problems × 8 answers. The correct answer plus fixed false accepts (p = 0.25),
  FN = 0, reward = verdict, full-mean baseline. Stop at accepted mass ≥ 0.99 on every problem of the seed, or at 20,000
  batches. Mode "step" only.
- **Three policies with identical start logits** (max |logits₀ − θ| ≤ 9e-15, so the start-share distribution is the
  same):
  - **tabular** (control): logits = θ, so Adam's coordinates are the logits.
  - **embed**: logits = E Wrᵀ. E (20 × 8) is per prompt, Wr (8 × 8) is a readout shared by the 20 problems of a seed.
    Initialised by SVD of θ.
  - **mlp**: logits = tanh(X Uᵀ) Wrᵀ. X (20 × 32) are fixed random prompt features; U (32 × 32) and Wr (8 × 32) are
    trainable and fully shared. Wr is fitted by least squares to θ.
- **Optimisers.**
  - Exact Adam: expected gradient, (1 − 1/G) π(r − J), back-propagated.
  - Sampled Adam: `sampled_grad`, same RNG stream as the sweep.
  - Sampled SGD.
  - Adam (0.9, 0.999, 1e-8) throughout.
- **Learning rates are speed levels.**
  - Tabular Adam lr 0.005 / 0.05 / 0.5 takes median 2174 / 249 / 12 batches at G = 8.
  - For embed and mlp, the Adam lr is bisected to the same medians: embed 8.8e-4 / 7.9e-3 / 0.148; mlp 2.6e-4 / 2.4e-3
    / 0.079.
  - SGD is then matched to each policy's Adam, as in P3.
  - At equal lr the shared policies stop 7–13× sooner, which would confound "parameterisation" with "number of
    updates". This choice was made after the timing run and before any statistic was computed.
  - Two matches are imperfect. mlp SGD at the fastest level reaches median 19.5 batches against a target of 12. mlp
    Adam at the fastest level needed the grid-scan fallback, but hit 12.0 exactly.
- **Statistic.** As in `results/mechanism` step 1:
  - slope = OLS slope of (final − start) correct share on start share over 200 problems.
  - diff = slope − slope of the zero-drift logit-walk null matched on spread (`mechanism.Null`, seed 9001).
  - CIs: whole-seed bootstrap (10 clusters, B = 10,000), because the shared policies couple the problems within a seed.
- **Checks passed** (`check`):
  - My tabular sampled-Adam path reproduces `results/stepsize_sweep/per_problem.npz` exactly (max |Δ| = 0.0).
  - Backprop matches finite differences (relative error ≤ 3e-6).
  - Tabular diffs reproduce mechanism P1 to 3 decimals. With the two-stage bootstrap the CIs also match, e.g.
    +0.624 [+0.517, +0.735].

## Results (G = 8; full G grid below)

Exact Adam is deterministic, so it gives the same result at every G (checked: identical across G = 4, 8, 16 in every
cell).

| policy | speed | exact Adam slope | exact Adam max \|Δshare\| | sampled Adam slope | sampled SGD slope |
|---|---|---|---|---|---|
| tabular | slow | +1.0e-06 | 8.2e-07 | +0.538 [+0.478, +0.604] | +0.779 [+0.679, +0.890] |
| tabular | mid | +6.9e-07 | 5.5e-07 | +0.492 [+0.441, +0.549] | +0.777 [+0.693, +0.892] |
| tabular | fast | +4.9e-07 | 4.0e-07 | +0.316 [+0.185, +0.427] | +0.157 [−0.119, +0.380] |
| embed | slow | **+0.572 [+0.392, +0.777]** | 0.675 | +0.540 [+0.406, +0.658] | +0.587 [+0.478, +0.721] |
| embed | mid | **+0.588 [+0.431, +0.783]** | 0.666 | +0.601 [+0.484, +0.717] | +0.612 [+0.495, +0.748] |
| embed | fast | **+0.648 [+0.517, +0.809]** | 0.725 | +0.284 [+0.082, +0.428] | +0.256 [−0.003, +0.439] |
| mlp | slow | +0.059 [−0.215, +0.323] | **0.957** | +0.038 [−0.232, +0.276] | +0.079 [−0.169, +0.332] |
| mlp | mid | +0.088 [−0.169, +0.309] | **0.928** | −0.075 [−0.316, +0.129] | −0.034 [−0.251, +0.163] |
| mlp | fast | −0.108 [−0.420, +0.108] | **0.971** | −0.303 [−0.592, −0.066] | −0.231 [−0.552, +0.004] |

Excess over the null (diff = slope − null) for sampled Adam, by G. Q2 asks whether it falls from G = 4 to 8 to 16:

| policy | speed | G = 4 | G = 8 | G = 16 | 4 > 8 > 16 |
|---|---|---|---|---|---|
| tabular | slow | +0.755 | +0.624 | +0.435 | yes |
| tabular | mid | +0.716 | +0.572 | +0.383 | yes |
| tabular | fast | +0.583 | +0.407 | +0.268 | yes |
| embed | slow | +0.849 | +0.797 | +0.821 | no |
| embed | mid | +0.874 | +0.859 | +0.857 | yes, by 0.002 (flat) |
| embed | fast | +0.676 | +0.614 | +0.715 | no |
| mlp | slow | +0.492 | +0.472 | +0.497 | no |
| mlp | mid | +0.478 | +0.384 | +0.447 | no |
| mlp | fast | +0.328 | +0.223 | +0.368 | no |

Exact-Adam diff, for comparison with the sampled rows:
- tabular: +0.000 at every speed.
- embed: +0.869 / +0.878 / +0.926.
- mlp: +0.493 / +0.507 / +0.354.

Sampled SGD diff CI > 0 in 9/9 cells for tabular, 9/9 for embed and 7/9 for mlp (the two misses are mlp at the fast
level).

Mean drift of the correct share stays small in every cell: |mean| ≤ 0.05 at G = 8. In the embed and mlp exact-Adam
cells its CI contains 0. In tabular exact Adam it is about 1e-7. The shared policies do not bias against the correct answer; they spread shares.

## Decision rules (written into the script header before the run; not committed beforehand)

- **Q1, exact Adam cancels.** Holds if at all 3 speeds the slope CI contains 0 and |slope| < 0.05. "Does not cancel" if
  the CI excludes 0 at ≥ 2 speeds.
  - Literal outcome: tabular **"does not cancel"**, embed **"does not cancel"**, mlp **"mixed"**.
  - **The tabular outcome is a flaw in the rule.** Exact Adam is deterministic, so a slope of +1e-6 gets a bootstrap
    CI ([+9.8e-07, +1.1e-06]) that excludes 0. The rule tested significance where it should have tested magnitude.
  - By magnitude, tabular cancels: |slope| ≤ 1.2e-6 and max share change ≤ 9.5e-7, which reproduces the committed
    5.5e-07.
  - The embed and mlp readings do not depend on this flaw: their exact-Adam shares move by 0.67–0.97.
- **Q2, the sampled-Adam excess falls with G at all speeds.** tabular PASS; embed FAIL; mlp FAIL.

## Verdict

**Adam's cancellation does not survive shared parameters. Both halves of the Adam × G claim are properties of the
per-logit parameterisation.**

- **Tabular.** Exact Adam freezes the shares to within 1e-6, and the sampled-Adam excess falls with G at every speed
  (reproducing P1).
- **embed.** With a per-prompt embedding times a shared readout, exact Adam drifts rich-get-richer as strongly as
  sampled SGD at matched speed: slope +0.57 to +0.65, against SGD's +0.26 to +0.61. Sampled Adam's excess no longer
  depends on G. Once the noiseless optimiser already drifts, the sampling noise that set the G-dependence in the
  tabular case no longer matters.
- **mlp.** With every parameter shared, exact Adam moves shares almost to resolution (max change 0.93–0.97). The
  movement no longer tracks the start lead: slope CIs contain 0 at all speeds. Who wins is set by coupling across
  prompts, not by each problem's own start ratio. This matches the cross-prompt term in arXiv 2611.13218.

So the threat from 2611.13218 is real. "Exact Adam cancels; sampled Adam cancels partly, less at large G" should be
stated only for per-logit (tabular) policies. It gives no prediction for LoRA or transformer runs.

**What survives:**
- The per-problem rich-get-richer race under sampled updates, in tabular and embed.
- No bias against the correct answer when FN = 0, in every policy.

## Limits

- One width each (d = 8, H = 32, input dimension 32) and one random feature draw per seed.
- The answer slot a is shared across problems in embed and mlp, but it carries no meaning across problems, because the
  correct and accepted answers are assigned at random per problem. The coupling is therefore between unrelated answers,
  like a random "universality" in 2611.13218's terms.
- Step mode only; 10 seeds, i.e. 10 bootstrap clusters, so the intervals are somewhat narrow.
- Some cells have runs at the cap: mlp sampled Adam at the fast speed (10% at G = 4 and G = 16), mlp SGD at the fast
  speed (10% at G = 4) and embed SGD at the fast speed (20% at G = 4).
- The spread-matched null was designed for noise-driven spread. In the shared policies much of the spread is
  deterministic coupling, so "diff" there is less interpretable than the raw exact-Adam slope and movement, which the
  verdict relies on.

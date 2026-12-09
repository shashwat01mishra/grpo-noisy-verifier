# Policy-gradient learning from a noisy verifier

How does GRPO's baseline hold up when the reward is unreliable, and can GRPO predict its
verifier's noise to make training robust?
CS F317 Reinforcement Learning, mid-semester checkpoint. Shashwat Mishra (2024A1PS1260P).

## Files
Completed part (Sections 3-6 of the report):
- `noisy_grpo.py`: the testbed (20 problems x 8 answers, softmax policy, noisy verifier),
  the baselines (none, moving average, critic, group leave-one-out, GRPO group mean, GRPO mean+std),
  training, and the exact gradient-variance calculation with a Monte Carlo check.
- `experiments.py`: runs E0 to E4 and writes `results/results.json` (about 20 seconds on a laptop).
- `plots.py`: draws `figures/fig1_r1_rescaling.png`, `figures/fig2_baselines_under_noise.png`,
  `figures/fig3_exact_variance.png` from the results.

End-semester scope, pilot runs (Section 7 of the report):
- `pilot_robust_grpo.py`: P1, predicting the verifier's noise rates from its own contradictions (EM,
  no answer key); P2, self-calibrated GRPO against noisy GRPO over a learning-rate sweep; P3, the exact
  share of pure-noise groups that pass DAPO's filter. Writes `results/pilot_results.json` (about 2 minutes).
- `plots_pilot.py`: draws `figures/fig4_lockin.png` and `figures/fig5_dapo_filter.png`.

## Run
    pip install numpy matplotlib
    python experiments.py
    python plots.py
    python pilot_robust_grpo.py
    python plots_pilot.py

## Experiments
- E0: exact variance equals Monte Carlo (max relative error 0.5%).
- E1: R1, noise rescales time by 1/(1-2 eta): measured 1.25x, 1.67x, 2.52x vs predicted 1.25x, 1.67x, 2.50x.
- E2: baselines under noise with large steps, k = 2 and 4, 20 seeds, updates to reach 80% clean accuracy.
- E3: GRPO's self-included mean slows learning by 1/(1-1/k): 1.96x, 1.33x, 1.14x vs 2.00x, 1.33x, 1.14x.
- E4: exact per-sample gradient variance of each baseline against eta.
- P1: the false-positive rate is recovered without labels (e.g. 0.090 for a true 0.10 with 1,000
  problems); the false-negative rate is overestimated (0.286 for a true 0.20).
- P2: at large learning rates noisy GRPO permanently loses up to 15.5% of problems; self-calibrated
  GRPO loses at most 0.5%, and is 1.33-1.52x faster at each method's fastest safe learning rate.
- P3: with 10% noise and groups of 8, 47.6% of the groups DAPO's filter keeps are pure noise.

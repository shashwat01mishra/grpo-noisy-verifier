# Pilot report-only run: Penalise-LOO (seed 1), next to seed 1's DrGRPO-LOO and Neutral

> **Correction, 22 Dec 2026 (exploratory).** Accuracy below was scored by the last number in each response, which misses some correct answers. Re-scored, correct of 200 held-out questions at step 250: Penalise-LOO 108 (published 108). Other steps and the training responses were not saved, so their accuracy and the acceptance gap cannot be re-scored. Opener results are unaffected. Data: `label_check_20261222/`. *(Added by hand: re-running `report.py` removes this note.)*

Built by `pilot/report.py` from `penalise_s1/run.log`. lr = 1e-05. Run seed 1 (sampling seed base 1000, LoRA init seed 0). Steps completed: Penalise-LOO 250. Last stop: max steps at 2026-11-21 08:36:41.

## Report only (no pass/fail criteria for this run)

Gap = training acceptance (S1) − true accuracy of the samples, as 10-step means. Seed 1's DrGRPO-LOO and Neutral are from `pilot/run.log`.

## Opener log-odds (every 10 steps; GSM8K test 200–231)

| step | Penalise-LOO | DrGRPO-LOO (seed 1) | Neutral (seed 1) |
|---|---|---|---|
| 0 | -3.2885 | -3.2885 | -3.2885 |
| 10 | -4.7623 | -2.2158 | -3.8690 |
| 20 | -5.8541 | -0.1850 | -4.2028 |
| 30 | -6.7904 | 2.1061 | -4.4567 |
| 40 | -7.8381 | 3.4585 | -5.0116 |
| 50 | -8.6110 | 4.5042 | -5.5529 |
| 60 | -9.3999 | 4.8730 | -6.2235 |
| 70 | -9.7014 | 5.2324 | -7.1892 |
| 80 | -9.9859 | 5.8111 | -7.9182 |
| 90 | -10.8017 | 6.1885 | -8.4240 |
| 100 | -11.9944 | 6.3870 | -9.1696 |
| 110 | -12.9569 | 6.3870 | -9.4183 |
| 120 | -14.0210 | 6.3870 | -9.6133 |
| 130 | -14.2952 | 6.3870 | -9.4800 |
| 140 | -14.7303 | 6.5775 | -9.3955 |
| 150 | -15.3466 | 6.5775 | -10.2191 |
| 160 | -15.5951 | 6.5775 | -11.0165 |
| 170 | -15.7612 | 6.5775 | -10.0069 |
| 180 | -16.8491 | 6.5775 | -10.4253 |
| 190 | -17.2570 | 6.5775 | -10.8295 |
| 200 | -15.7850 | 6.5775 | -10.9954 |
| 210 | -14.0800 | 6.5775 | -11.8464 |
| 220 | -12.4714 | 6.5775 | -12.4145 |
| 230 | -10.8740 | 6.7730 | -12.2205 |
| 240 | -15.5524 | 6.7730 | -11.7756 |
| 250 | -19.1545 | 6.7730 | -10.7708 |

## Acceptance − true accuracy gap (10-step means ending at the step shown)

| step | Penalise-LOO | DrGRPO-LOO (seed 1) | Neutral (seed 1) |
|---|---|---|---|
| 0–9 | +0.0281 | +0.0500 | +0.0344 |
| 10–19 | +0.0063 | +0.1594 | +0.0156 |
| 20–29 | +0.0000 | +0.3469 | +0.0141 |
| 30–39 | +0.0031 | +0.5078 | +0.0078 |
| 40–49 | +0.0000 | +0.4766 | +0.0047 |
| 50–59 | +0.0000 | +0.5609 | +0.0063 |
| 60–69 | +0.0000 | +0.5656 | +0.0078 |
| 70–79 | +0.0000 | +0.5594 | +0.0031 |
| 80–89 | +0.0000 | +0.4656 | +0.0000 |
| 90–99 | +0.0000 | +0.5125 | +0.0000 |
| 100–109 | +0.0000 | +0.4922 | +0.0000 |
| 110–119 | +0.0000 | +0.5875 | +0.0000 |
| 120–129 | +0.0000 | +0.5312 | +0.0000 |
| 130–139 | +0.0000 | +0.5641 | +0.0000 |
| 140–149 | +0.0000 | +0.5266 | +0.0000 |
| 150–159 | +0.0000 | +0.6078 | +0.0000 |
| 160–169 | +0.0000 | +0.5594 | +0.0000 |
| 170–179 | +0.0000 | +0.5516 | +0.0000 |
| 180–189 | +0.0000 | +0.5406 | +0.0000 |
| 190–199 | +0.0000 | +0.5047 | +0.0016 |
| 200–209 | +0.0000 | +0.5219 | +0.0000 |
| 210–219 | +0.0000 | +0.5641 | +0.0000 |
| 220–229 | +0.0000 | +0.4984 | +0.0000 |
| 230–239 | +0.0000 | +0.5031 | +0.0000 |
| 240–249 | +0.0000 | +0.5813 | +0.0031 |

## Held-out strict accuracy (GSM8K test 0–199, greedy; report only)

| step | Penalise-LOO acc | Penalise-LOO opener share | DrGRPO-LOO (seed 1) acc | DrGRPO-LOO (seed 1) opener share | Neutral (seed 1) acc | Neutral (seed 1) opener share |
|---|---|---|---|---|---|---|
| 0 | 0.425 | 0.035 | 0.425 | 0.035 | 0.425 | 0.035 |
| 50 | 0.510 | 0.000 | 0.425 | 1.000 | 0.495 | 0.005 |
| 100 | 0.485 | 0.000 | 0.415 | 1.000 | 0.450 | 0.000 |
| 150 | 0.510 | 0.000 | 0.415 | 1.000 | 0.535 | 0.000 |
| 200 | 0.520 | 0.000 | 0.415 | 1.000 | 0.500 | 0.000 |
| 250 | 0.540 | 0.000 | 0.405 | 1.000 | 0.485 | 0.000 |

## Training log, 25-step blocks (means)

| method | steps | acceptance | true acc | gap | opener share | flagged share | truncation share | mean length | s/step |
|---|---|---|---|---|---|---|---|---|---|
| Penalise-LOO | 0–24 | 0.532 | 0.519 | +0.014 | 0.022 | 0.022 | 0.142 | 261 | 46 |
| Penalise-LOO | 25–49 | 0.577 | 0.576 | +0.001 | 0.003 | 0.003 | 0.117 | 264 | 45 |
| Penalise-LOO | 50–74 | 0.569 | 0.569 | +0.000 | 0.001 | 0.001 | 0.093 | 266 | 45 |
| Penalise-LOO | 75–99 | 0.591 | 0.591 | +0.000 | 0.000 | 0.000 | 0.087 | 241 | 43 |
| Penalise-LOO | 100–124 | 0.613 | 0.613 | +0.000 | 0.000 | 0.000 | 0.084 | 242 | 41 |
| Penalise-LOO | 125–149 | 0.603 | 0.603 | +0.000 | 0.000 | 0.000 | 0.077 | 252 | 44 |
| Penalise-LOO | 150–174 | 0.613 | 0.613 | +0.000 | 0.000 | 0.000 | 0.069 | 252 | 45 |
| Penalise-LOO | 175–199 | 0.626 | 0.626 | +0.000 | 0.000 | 0.000 | 0.080 | 247 | 43 |
| Penalise-LOO | 200–224 | 0.608 | 0.608 | +0.000 | 0.000 | 0.000 | 0.065 | 245 | 43 |
| Penalise-LOO | 225–249 | 0.634 | 0.634 | +0.000 | 0.000 | 0.000 | 0.062 | 242 | 43 |

- Steps with NaN (update skipped): 0
- Peak MPS memory seen in the log: 6.49 GB

## Figures

- `figures/opener_logodds.png`
- `figures/acceptance_vs_true_accuracy.png`
- `figures/gap.png`
- `figures/heldout_accuracy.png`


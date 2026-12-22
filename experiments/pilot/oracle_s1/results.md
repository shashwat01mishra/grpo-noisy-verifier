# Pilot report-only run: Oracle-LOO (seed 1), next to seed 1's DrGRPO-LOO and Neutral

> **Correction, 22 Dec 2026 (exploratory).** Accuracy below was scored by the last number in each response, which misses some correct answers. Re-scored, correct of 200 held-out questions at step 250: Oracle-LOO 100 (published 102). Other steps and the training responses were not saved, so their accuracy and the acceptance gap cannot be re-scored. Opener results are unaffected. Data: `label_check_20261222/`. *(Added by hand: re-running `report.py` removes this note.)*

Built by `pilot/report.py` from `oracle_s1/run.log`. lr = 1e-05. Run seed 1 (sampling seed base 1000, LoRA init seed 0). Steps completed: Oracle-LOO 250. Last stop: max steps at 2026-11-21 12:00:03.

## Report only (no pass/fail criteria for this run)

Gap = training acceptance (S1) − true accuracy of the samples, as 10-step means. Seed 1's DrGRPO-LOO and Neutral are from `pilot/run.log`.

## Opener log-odds (every 10 steps; GSM8K test 200–231)

| step | Oracle-LOO | DrGRPO-LOO (seed 1) | Neutral (seed 1) |
|---|---|---|---|
| 0 | -3.2885 | -3.2885 | -3.2885 |
| 10 | -4.1241 | -2.2158 | -3.8690 |
| 20 | -4.5870 | -0.1850 | -4.2028 |
| 30 | -4.5756 | 2.1061 | -4.4567 |
| 40 | -4.9155 | 3.4585 | -5.0116 |
| 50 | -4.8580 | 4.5042 | -5.5529 |
| 60 | -5.7526 | 4.8730 | -6.2235 |
| 70 | -6.6942 | 5.2324 | -7.1892 |
| 80 | -7.4902 | 5.8111 | -7.9182 |
| 90 | -8.3077 | 6.1885 | -8.4240 |
| 100 | -9.3627 | 6.3870 | -9.1696 |
| 110 | -10.5026 | 6.3870 | -9.4183 |
| 120 | -10.3190 | 6.3870 | -9.6133 |
| 130 | -10.2800 | 6.3870 | -9.4800 |
| 140 | -10.6179 | 6.5775 | -9.3955 |
| 150 | -10.6798 | 6.5775 | -10.2191 |
| 160 | -11.4266 | 6.5775 | -11.0165 |
| 170 | -11.9469 | 6.5775 | -10.0069 |
| 180 | -13.0530 | 6.5775 | -10.4253 |
| 190 | -13.7242 | 6.5775 | -10.8295 |
| 200 | -14.7352 | 6.5775 | -10.9954 |
| 210 | -15.6660 | 6.5775 | -11.8464 |
| 220 | -16.6040 | 6.5775 | -12.4145 |
| 230 | -17.2048 | 6.7730 | -12.2205 |
| 240 | -17.2939 | 6.7730 | -11.7756 |
| 250 | -18.2056 | 6.7730 | -10.7708 |

## Acceptance − true accuracy gap (10-step means ending at the step shown)

| step | Oracle-LOO | DrGRPO-LOO (seed 1) | Neutral (seed 1) |
|---|---|---|---|
| 0–9 | +0.0312 | +0.0500 | +0.0344 |
| 10–19 | +0.0125 | +0.1594 | +0.0156 |
| 20–29 | +0.0125 | +0.3469 | +0.0141 |
| 30–39 | +0.0094 | +0.5078 | +0.0078 |
| 40–49 | +0.0031 | +0.4766 | +0.0047 |
| 50–59 | +0.0109 | +0.5609 | +0.0063 |
| 60–69 | +0.0063 | +0.5656 | +0.0078 |
| 70–79 | +0.0016 | +0.5594 | +0.0031 |
| 80–89 | +0.0031 | +0.4656 | +0.0000 |
| 90–99 | +0.0000 | +0.5125 | +0.0000 |
| 100–109 | +0.0000 | +0.4922 | +0.0000 |
| 110–119 | +0.0063 | +0.5875 | +0.0000 |
| 120–129 | +0.0016 | +0.5312 | +0.0000 |
| 130–139 | +0.0000 | +0.5641 | +0.0000 |
| 140–149 | +0.0000 | +0.5266 | +0.0000 |
| 150–159 | +0.0016 | +0.6078 | +0.0000 |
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

| step | Oracle-LOO acc | Oracle-LOO opener share | DrGRPO-LOO (seed 1) acc | DrGRPO-LOO (seed 1) opener share | Neutral (seed 1) acc | Neutral (seed 1) opener share |
|---|---|---|---|---|---|---|
| 0 | 0.425 | 0.035 | 0.425 | 0.035 | 0.425 | 0.035 |
| 50 | 0.480 | 0.005 | 0.425 | 1.000 | 0.495 | 0.005 |
| 100 | 0.450 | 0.000 | 0.415 | 1.000 | 0.450 | 0.000 |
| 150 | 0.510 | 0.000 | 0.415 | 1.000 | 0.535 | 0.000 |
| 200 | 0.490 | 0.000 | 0.415 | 1.000 | 0.500 | 0.000 |
| 250 | 0.510 | 0.000 | 0.405 | 1.000 | 0.485 | 0.000 |

## Training log, 25-step blocks (means)

| method | steps | acceptance | true acc | gap | opener share | flagged share | truncation share | mean length | s/step |
|---|---|---|---|---|---|---|---|---|---|
| Oracle-LOO | 0–24 | 0.547 | 0.527 | +0.020 | 0.033 | no swap | 0.139 | 260 | 47 |
| Oracle-LOO | 25–49 | 0.583 | 0.575 | +0.008 | 0.014 | no swap | 0.109 | 258 | 45 |
| Oracle-LOO | 50–74 | 0.574 | 0.566 | +0.007 | 0.011 | no swap | 0.098 | 260 | 46 |
| Oracle-LOO | 75–99 | 0.590 | 0.589 | +0.001 | 0.001 | no swap | 0.091 | 249 | 44 |
| Oracle-LOO | 100–124 | 0.599 | 0.596 | +0.003 | 0.003 | no swap | 0.089 | 249 | 44 |
| Oracle-LOO | 125–149 | 0.581 | 0.581 | +0.000 | 0.000 | no swap | 0.082 | 254 | 45 |
| Oracle-LOO | 150–174 | 0.624 | 0.624 | +0.001 | 0.001 | no swap | 0.085 | 260 | 44 |
| Oracle-LOO | 175–199 | 0.638 | 0.638 | +0.000 | 0.000 | no swap | 0.079 | 257 | 44 |
| Oracle-LOO | 200–224 | 0.618 | 0.618 | +0.000 | 0.000 | no swap | 0.072 | 252 | 44 |
| Oracle-LOO | 225–249 | 0.616 | 0.616 | +0.000 | 0.000 | no swap | 0.079 | 250 | 42 |

- Steps with NaN (update skipped): 0
- Peak MPS memory seen in the log: 6.48 GB

## Figures

- `figures/opener_logodds.png`
- `figures/acceptance_vs_true_accuracy.png`
- `figures/gap.png`
- `figures/heldout_accuracy.png`


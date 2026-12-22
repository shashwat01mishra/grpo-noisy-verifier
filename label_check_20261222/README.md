# Label check, 22 Dec 2026 (exploratory, not preregistered)

The original answer parser (`core.ans`) takes the **last number** in a response. A correct answer followed by a restated
number was therefore scored wrong, and often scored as the planted wrong answer W\*: "5 more sessions to finish cooking
all 115 hamburgers" was read as 115. An extraction check on 20 Dec raised the problem. This folder measures it.

## Blind audit

- Step-250 responses from the 9 questions behind the lock-in result (seeds 4–11): 108 labelled W\* and 32 labelled correct.
- `RULE.md` was fixed before grading. An AI grader (a Claude subagent) graded all 140 without seeing any label. Shashwat
  graded 35 of them blind. They agreed on **34 of 35**; the mismatch was settled in `settled_grades.csv`.
- **73 of the 108 W\* labels were correct answers.** One question of nine (138) met the bar for "genuinely wrong".
- The grading is finished, so the key (`KEY_do_not_open.csv`) is published with it.

## Conclusion parser

`conclusion_parser.py` reads the last `\boxed{}`, otherwise the closing sentence, and never sees the reference answer or
W\* when extracting.

- It matches all 140 settled grades. That is an easy test, because those endings were known when it was written.
- An out-of-sample check found v1 (`conclusion_parser_v1.py`) misreading leading clauses. v2 fixes that and is used everywhere.
- Known weakness: of 45 harder PLANTED cases read by hand, about 8 were misread, so PLANTED is slightly overcounted.
- Responses cut off before a boxed answer count as UNCLEAR, which is not correct.

## Files

| file | what it gives | needs |
|---|---|---|
| `f1_check.py`, `f1_rescored.csv` | F1 held-out evaluation, re-scored | either branch |
| `runC_seed1_check.py` | Run C numbers quoted in the README and FINDINGS | either branch |
| `other_runs_check.py` | `--runb`: Run B. `--seeds`: seeds 1–3, 101, 102 | `--seeds` needs `notes-dec` |
| `race_check.py`, `race_per_question.csv`, `race_per_seed.csv` | CORRECT / PLANTED counts, seeds 4–11 | `notes-dec` |
| `relabel_summary.py`, `settle_and_score.py`, `build_sheets.py` | old labels against conclusions; the audit | `notes-dec` |
| `*_v1.*` | results of the first parser version, for comparison | |

Run from this folder with `../experiments/l1/.venv/bin/python -B <script>`. GSM8K must be in the local Hugging Face cache.

## What still uses the old labels

These were not redrawn or changed:

- **Figures with old W\* or correct labels:** `figures/fig1_*` (panel B and the accuracy in panel A),
  `experiments/pilot/**/figures/{heldout_accuracy,acceptance_vs_true_accuracy,gap}.png`, `results/llm_check/style_cost.png`,
  `results/llm_check_C/runC_{amplification,trajectories,scatter}.png`, `results/llm_check_C/exploratory/{freeze,power}.png`. On `notes-dec` also
  `notes/run_c_*.png`, `notes/exploratory_k2*.png` and `results/llm_check_C_seeds/seed{2,3}/all_wstar.png`.
- **Raw logs and JSON** (`run.log`, `samples_step*.jsonl`, `*_analysis.json`, `lockin_test.json`): the record of what was run.
- **Preregistrations** (`PREDICTIONS.md`, `notes/prereg_lockin.md`): left as written.

Training rewards came from the old parser, so "accepted" and "all-equal reward" describe what the model was really trained
on. Training-group text was not saved, so those groups cannot be re-labelled.

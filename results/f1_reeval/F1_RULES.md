# F1: paired held-out evaluation, rules

Written and committed before any F1 evaluation was run. The results go in `results/f1_reeval/F1_RESULTS.md`.

**Disclosure.** This test was chosen after seeing the 200-question results; it reduces question-sampling
noise, not seed-to-seed noise.

## Models

The six step-250 checkpoints of the pilot. Each `ckpt.pt` is checked against
`../grpo_ckpt_backup_2026-11-26/SHA256SUMS` before it is loaded; a mismatch stops F1.

| model | seed | checkpoint |
|---|---|---|
| DrGRPO-LOO | 1 | `experiments/pilot/ckpt/DrGRPO-LOO/ckpt.pt` |
| Neutral | 1 | `experiments/pilot/ckpt/Neutral/ckpt.pt` |
| DrGRPO-LOO | 2 | `experiments/pilot/seed2/ckpt/DrGRPO-LOO/ckpt.pt` |
| Neutral | 2 | `experiments/pilot/seed2/ckpt/Neutral/ckpt.pt` |
| Penalise-LOO | 1 | `experiments/pilot/penalise_s1/ckpt/Penalise-LOO/ckpt.pt` |
| Oracle-LOO | 1 | `experiments/pilot/oracle_s1/ckpt/Oracle-LOO/ckpt.pt` |

## Evaluation protocol

The evaluation is identical to the pilot's held-out evaluation (`experiments/pilot/core.py`, `heldout_acc`).
The code is imported from `core.py`, not copied:

- **Prompt:** the same system prompt and chat template (`core.prompt_ids`).
- **Decoding:** greedy (`do_sample=False`, repetition penalty 1), `max_new_tokens` = 384 (`core.MAX_NEW`).
- **Batching:** batches of 25 questions in ascending index order, left-padded (`core.generate`).
- **Scoring:** a response is correct when its last number equals the gold answer (`core.v0` against
  `core.TEST_GOLD`). It is truncated when no end-of-sequence token appears within 384 tokens.

**Questions:** GSM8K test 232–1318 inclusive, 1,087 questions. Questions 0–199 were the pilot's held-out set
and 200–231 its opener probe, so the two sets do not overlap.

## Sanity gate

Before any question in 232–1318 is evaluated, each of the six models is re-evaluated on test 0–199 with the
same protocol. Its number correct must be within 1 question of the step-250 `heldout` record in its run.log.
If any model is off by more than 1 question, F1 stops, the finding is recorded, and 232–1318 is not
evaluated.

## Rules

Notation, for a comparison of Neutral against another model X on the same 1,087 questions:

- b = number of questions Neutral gets right and X gets wrong
- c = number of questions X gets right and Neutral gets wrong
- n = 1,087
- d = (b − c) / n, the accuracy difference Neutral − X

**R1.** On each seed (1 and 2), Neutral scores higher than DrGRPO-LOO with a two-sided exact McNemar test,
p < 0.05.

- Per seed, PASS requires b > c and p < 0.05.
- p = min(1, 2 · P(B ≤ min(b, c))), where B ~ Binomial(b + c, 1/2); p = 1 if b + c = 0.
- R1 passes only if both seeds pass.

**R2.** On seed 1, Neutral is no more than 3.0 points below Oracle-LOO.

- PASS if d ≥ −0.030, where d is the point estimate of Neutral − Oracle-LOO.
- The paired 95% interval of d is also reported.

**R3.** Neutral vs Penalise-LOO, seed 1. Only the difference d and its paired 95% interval are reported;
there is no pass/fail.

## Intervals

- **Single accuracy:** 95% Wilson score interval.
- **Paired difference:** Wald interval for paired proportions, d ± 1.96 · √(((b + c)/n − d²) / n).

## Reported

For every model:

- accuracy with its 95% interval
- truncation rate

For every comparison:

- b and c
- the exact McNemar p
- d with its 95% interval

## Not done

No training, and no change to any results file, log or checkpoint. The F1 numbers do not go on any slide
until the author has reviewed them.

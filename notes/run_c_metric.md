# Proposal: a per-step W* metric for Run C (not implemented)

> **Correction, 22 Dec 2026 (exploratory, not preregistered).** The original answer parser took the last number in a response. "5 more sessions to finish cooking all 115 hamburgers" was read as 115, that question's planted wrong answer W\*. The metrics proposed here build on that parser (`core.ans`). "All-W\*" groups, including the 130 quoted from Run C, may contain correct answers. Any new version should use a conclusion parser such as `label_check_20261222/conclusion_parser.py`.

Status: proposal only. Run C's code (`experiments/llm_check_C/runC.py`) is unchanged.

## What was asked

1. Per test prompt, log p(W\*) against p(correct answer), reported as log-odds.
2. The fraction of groups in which every sample is W\*.

## 1. W\*-vs-correct log-odds per prompt

**Problem with the literal version.** GSM8K responses are free-form chains of reasoning. The "answer" is the last number
in the text (`core.ans`). So p(W\*) as a marginal over full responses has no closed form; it is a sum over every chain
that ends in W\*. `core.opener_logodds` works for Run B only because the opener is a fixed 3-token *prefix*
(`OPENER_IDS`), which can be scored by teacher forcing. An answer at the *end* of a sampled chain cannot.

Two well-defined options:

- **(A) Sampled log-odds (ground truth, expensive).** For each prompt, draw K samples and set
  x = log((C + 0.5) / (W + 0.5)). This is Run C's own x with a +0.5 correction, since Run C uses raw counts and
  excludes C + W = 0. At K = 32 on 40 prompts, one pass took 419–462 s in Run C (`results/llm_check_C/README.md`),
  so running it every step is out. Every ~25 steps, on the 8 held-out prompts with K = 16, it would cost about 50 s.
- **(B) Teacher-forced answer-slot log-odds (cheap proxy).** Score log p(W\* tokens) − log p(gold tokens) after a
  fixed answer-forcing continuation. For example, the assistant turn starts with "The final answer is " and is scored
  with the same masked cross-entropy as `opener_logodds`. Each prompt needs 2 forward passes, so 40 prompts cost about
  the same as `opener_logodds` on 32 (about 1.6 s), and it can run every step. What it measures: the model's
  preference between the two numbers with no reasoning chain. It is not the probability that a sampled chain ends in
  W\*. Multi-token numbers need summed log-probs, and a leading space changes the tokenisation, so the scored strings
  must be tokenised as continuations.

**Recommendation.** Log (B) every step, and log (A) on the held-out 8 every 25 steps. Before trusting (B), validate it
against the step-0 and step-250 sampled x that Run C already has (`samples_step{0,250}.jsonl`). Only the step-250
checkpoint survives, since `experiments/llm_check_C/runC_ckpt/DrGRPO-LOO/meta.json` shows step 250. So the validation
is: run (B) on the initial LoRA and on the step-250 checkpoint, then compute the Spearman correlation with the sampled
x over the 40 prompts at each end. If the correlation is weak, (B) is not a stand-in for x and only (A) counts.

Prompts: W\* exists only for the 40 pool questions (`results/llm_check_C/pool.json`, 32 train + 8 held-out). "Test
prompts" here means those 40, or the 8 held-out ones. The GSM8K test prompts used by `opener_logodds` have no W\*.

## 2. Fraction of all-W\* groups

This metric is free, and it already exists retroactively. Every Run C step record logs per-group C/W/R counts
(`runC.py` `step()`), so the all-W\* fraction is `W == G` over that step's groups. Run C's README already reports
130 all-W\* groups among the 702 all-equal groups in steps 80–249 (`results/llm_check_C/README.md`,
`train.all_equal_kinds_80_249`). Proposed per-step fields: `frac_all_W`, `frac_all_C`, `frac_all_accepted_mixed`,
`frac_all_rejected`. The four sum to the existing `all_equal_frac`. All of them can be computed from the existing
`run.log` without a re-run.

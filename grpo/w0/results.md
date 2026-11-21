# W0: GRPO gradient at the starting weights (Qwen2.5-0.5B-Instruct)

Generated 2026-11-19 09:01 by `w0/grad_measure.py`. Measurement only, no update.

## Setup

- **k (questions used)** = 208 of 512 (first k by idx; multiple of 16). Rule: largest k whose projected run time (all method passes skipping A=0 responses + opener pass + 8 min write/dot allowance) is <= 85% of 60 min. Projected for k=512: 110.3 min; for k=208: 51.0 min.
- **Timing pass**: 16 questions x 8 responses, every response forward+backward (micro-batch 1): 63.9 s, 42278 prompt+response tokens, 1.511 ms/token (after a 2-question warm-up).
- **Time per pass (main run)**: DrGRPO 1722.1 s (1368 responses); Neutral 704.9 s (1157 responses); Penalise 744.9 s (1224 responses); Oracle 758.9 s (1240 responses); DrFlag 61.9 s (88 responses); opener d 30.2 s. Whole main run incl. writes and dots: 67.7 min.
- **Parameters included**: all 290 unique parameter tensors = 494,032,768 scalars (tied lm_head/embed_tokens counted once; its gradient includes both uses). fp32 weights on MPS, model.eval() (no dropout).
- **log pi** = SUM of log-probs of the response tokens; prompt = same system prompt + chat template as l1_sample.py (add_generation_prompt=True). Responses re-tokenized from stored text; `<|im_end|>` appended to non-truncated responses (audit rule: truncated = re-tokenized length >= 379), 3332 of 4096 overall.
- **Verdicts**: r = S1, t = V0, f = flagged = S1-accepted AND both swap draws accepted (S1 both rule; draws from l1_audit, seed 0). (1 S1-rejected responses would also pass the 'both' test; they are NOT flagged.)
- **g_M** = (1/k) sum over groups and responses of A * grad log pi; responses with A = 0 skipped.
- **Opener** = `To solve this` (215 of 225 'to solve this' responses), tokens [1249, 11625, 419]; matches the first tokens of 215/215 responses with that exact prefix. d = grad of mean over the first 128 prompts of log pi(opener tokens as first response tokens | prompt); mean log pi(opener) = -3.3614.

## Sanity checks (first k groups)

- max |sum A| per group: DrGRPO 0.00e+00, Penalise 0.00e+00, Oracle 0.00e+00
- flagged responses with nonzero Neutral A: 0
- groups where DrGRPO A == Oracle A: 158 of 208 (121 of them with nonzero advantages)
- responses with nonzero A: DrGRPO 1368, Neutral 1157, Penalise 1224, Oracle 1240, DrFlag 88
- groups with any nonzero A: DrGRPO 171, Neutral 152, Penalise 153, Oracle 155, DrFlag 66
- memmap norm vs on-device norm, max relative difference: 1.82e-08
- mean log pi per response token (sanity on re-tokenized text): DrGRPO -0.4845, Neutral -0.4576, Penalise -0.4543, Oracle -0.4600, DrFlag -0.4673

## Results

- **Fraction of responses flagged**: 89/1664 = 0.0535 in the first k groups (64 of them wrong); all 512 groups: 225/4096 = 0.0549

| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |
|---|---|---|---|---|
| DrGRPO | 475.7275 | 0.8566 | 1.5862e+05 | 333.4165 |
| Neutral | 459.6983 | 0.9805 | 3176.3475 | 6.9096 |
| Penalise | 411.1463 | 0.9632 | -6.6579e+04 | -161.9346 |
| Oracle | 423.8291 | 1 (reference) | -6560.0587 | -15.4781 |
| DrFlag | 215.5559 | 0.0493 | 1.4955e+05 | 693.7983 |

- ‖d‖ = 893.8131
- **‖g_DrFlag‖ / ‖g_DrGRPO‖** = 0.4531

## Caveats

- L1 was sampled with bf16 weights; these gradients use fp32 weights, so log pi here is not bit-identical to the sampling policy.
- Responses are re-tokenized from decoded text, which can differ by a few tokens from the generated ids (seen in the audit: max 386 > 384).
- One batch of k groups and one swap draw per response: no error bars.

## Deviations (added by hand after the run)

- **The 60-minute budget was exceeded.** k was chosen from the timing pass (1.511 ms/token, projected 51.0 min for k=208), but the main passes ran slower: the DrGRPO pass alone took 1722 s, and the other three large passes ran at roughly 1.7x the timed rate. The whole main run took 67.7 min. The likely cause is memory pressure from the gradient memmaps (2 GB each) in the page cache during the passes, but I have not verified this. To stay inside the budget, k should have been about 176 (one 16-question step lower).
- Local, untracked byproducts: `w0/run.log`, `w0/run_stdout.txt`, `w0/results.json` (same numbers as this file, machine-readable). Gradients are in `w0/grads/*.npy` (6 x 1.98 GB float32, git-ignored), in the parameter order of `model.named_parameters()`.

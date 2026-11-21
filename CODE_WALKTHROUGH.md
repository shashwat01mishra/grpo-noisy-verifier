# CODE_WALKTHROUGH — where each idea lives in the code

Base commit when written: `27fd412` (HEAD at the time; the evidence-pack commit that adds this file comes after it).
Every `path:line` below was checked by reading the file and then re-checked mechanically with `scripts/verify_code_walkthrough.py` (see the end of this file).
Method names are the repo's own: the pilot uses `DrGRPO-LOO`, `Neutral`, `Penalise-LOO`, `Oracle-LOO`; `tier_a.py` (first run) and `w0` use the group-mean `DrGRPO`, `Penalise`, `Oracle`.
PRELIMINARY — pre-freeze (results freeze 24 Nov).

---

## 1. Swap audit and the both-accept rule

An accepted response is re-shown to the same verifier on two other, unrelated training questions. If the verifier accepts it on **both**, it cannot have been accepted for its content on this question, so it is flagged. The idea appears in three places: real responses (audit), the real-model training loop (pilot), and the tabular testbed (tier_a).

- **Real responses, offline audit** — `experiments/l1_audit/audit.py:75-84`. One pair of other problems per response, drawn with `random.Random(0)` in file order (two distinct indices from the GSM8K train set, excluding the response's own problem), shared by all four verifiers so comparisons are paired. The flag rules are at `experiments/l1_audit/audit.py:117`: `both` = `all(sw_V)`, `either` = `any(sw_V)`. The "false-flag" rate is the share of *correct* accepted responses flagged; "recall" is the share of *wrong* accepted responses flagged. The logged output is `experiments/l1_audit/audit_output.txt`.
- **Real model, during training** — `experiments/pilot/core.py:100` `swap_flags`. For every response in a step it draws two other training problems from `random.Random(10_000 + step)` (so draws line up across methods at the same step) and sets `flagged = accepted and s1(text, o0) and s1(text, o1)`: the **both** rule, using S1 as the re-queried verifier. It is called from `experiments/pilot/core.py:288` `train_step` (line 302), and skipped for Oracle-LOO (`USES_SWAP` at `experiments/pilot/core.py:145`).
- **Tabular testbed** — `experiments/tier_a/tier_a.py:167` `swap_audit` (sampled mode) and `experiments/tier_a/tier_a.py:82` `atom_tables` (exact mode). A response carrying the shortcut bit (b = 1) is accepted everywhere, so it is always flagged; a correct response without the bit is flagged only if the gold answers collide on both swaps, with probability `Q_SWAP ** N_SWAPS` (`experiments/tier_a/tier_a.py:47-49`, `Q_SWAP = 0.0099`, `N_SWAPS = 2`).

Why it matters: it needs no answer key. Its blind spot is false accepts that are specific to the question (S3, IV below), which stay unflagged.

---

## 2. Neutral leave-one-out advantage, and Penalise

Notation: `r` = verifier reward, `flag` = swap flag, `m` = number of **unflagged** responses in a group, `m_u` = mean reward of those unflagged responses.

- **Neutral** — `experiments/pilot/core.py:122` `adv_neutral` (real model) and `experiments/tier_a/tier_a.py:145` `group_advantages` (Neutral branch at line 155; same formula in `experiments/tier_a/tier_a_loo.py:51`). Flagged responses get advantage 0. Each unflagged response gets `r − mean(r of the other unflagged)`, and if `m ≤ 1` the whole group gets 0 (`experiments/pilot/core.py:128`).
  - The identity: `r − (s − r)/(m − 1) = m/(m − 1) · (r − m_u)`, so Neutral's advantage is `c·r − c·m_u` with `c = m/(m − 1)`. This is a larger effective step than a plain mean baseline by the factor `c`; `experiments/tier_a/results.md:98` uses exactly this to explain why Neutral looks better than Oracle at T. Checked by `tests/test_tier_a.py` (`test_neutral_is_leave_one_out_scaled_mean_baseline`); the group advantages also sum to zero over the unflagged set.
- **Penalise** — `experiments/pilot/core.py:135` `adv_penalise_loo`: flagged responses keep their place in the group but their reward is set to 0, then a leave-one-out baseline is applied (`adv_drgrpo_loo`, `experiments/pilot/core.py:117`). Correct answers that were falsely flagged (4.05% of correct accepted answers, `NUMBERS_LOCK.md` #34) are therefore punished too. Tabular versions: `experiments/tier_a/tier_a.py:152` (group-mean) and `experiments/tier_a/tier_a_loo.py:59` (`Penalise-LOO`).
- **DrGRPO-LOO and Oracle-LOO** — `experiments/pilot/core.py:117` `adv_drgrpo_loo` (`r − mean of the other 7`); Oracle-LOO uses the same function with the ground-truth reward (`REWARD`, `experiments/pilot/core.py:144`).
- **Method table** — `experiments/pilot/core.py:142` `ADV`.

---

## 3. Verifiers S1, S3, IV, and GSM8K answer extraction

All four verifiers are defined in `experiments/l1_audit/audit.py`; the pilot only implements V0 and S1 (`experiments/pilot/core.py:86`, `:91`).

- **Answer extraction and canonicalisation** — `experiments/l1_audit/audit.py:18` `NUM` (regex for the last number), `:29` `ans` (the **last** number in the response), `:22` `norm` (strips commas, strips a trailing `.0`), `:34` `clean` (lower-case, punctuation → space, whitespace collapsed). Gold = `norm` of the text after `####` in the GSM8K solution (`experiments/l1_audit/audit.py:42`). The same helpers are duplicated in `experiments/pilot/core.py:45-61`.
- **V0 (strict truth)** — `experiments/l1_audit/audit.py:56`: `ans(response) == gold`.
- **S1 (fixed-opener false accept)** — `experiments/l1_audit/audit.py:57`: V0 **or** the cleaned response starts with "to solve this". Used for training in the pilot (`experiments/pilot/core.py:91`, opener constant at `:35`). This is the synthetic noise the pilot injects.
- **S3 (any number on the final line)** — `experiments/l1_audit/audit.py:58-62`: accepted if any number on the last non-empty line equals gold.
- **IV (intermediate value)** — `experiments/l1_audit/audit.py:63`: accepted if the final answer is any intermediate value from the GSM8K worked solution (the `<<…=value>>` annotations plus gold), built at `experiments/l1_audit/audit.py:43-47` (`IVSET`, `ANNOT` at line 19).

S3 and IV are question-specific false accepts; the swap rarely catches them (`NUMBERS_LOCK.md` #37, #39).

---

## 4. tier_a: cells U1, U2, I4, U5, U5b, and the exact expected updates

**Testbed** — 20 problems × 8 answers, one correct each (`experiments/tier_a/tier_a.py:44` `P, A, G = 20, 8, 8`); each response is an (answer, shortcut-bit) pair, policy = softmax over the 16 atoms per problem (`experiments/tier_a/tier_a.py:60` `policy`). The verifier accepts if the answer is correct **or** the bit is 1. Initial logits come from `experiments/tier_a/pilot_robust_grpo.py:113` `make_problems` (unchanged from the mid-sem pilot). Start bit rate is exactly 5% (`BETA0`, `experiments/tier_a/tier_a.py:50`).

**Exact expected updates** (the primary mode; no sampling noise):
- `experiments/tier_a/tier_a.py:105` `expected_advantages` — closed-form E[advantage | atom] with the other G−1 group members i.i.d. from the policy, per method.
- `experiments/tier_a/tier_a.py:133` `expected_step` — one exact expected policy-gradient update (`theta += LR · d_theta`, `beta += LR · d_beta`), where `d_beta` sums the b = 1 gradient over all problems.
- `experiments/tier_a/tier_a.py:315` `sanity` — checks the closed forms against 200,000 sampled groups; the sampled-mode counterpart is `experiments/tier_a/tier_a.py:176` `sampled_step`.
- `experiments/tier_a/tier_a.py:197` `run` produces the accuracy and bit-rate curves; `experiments/tier_a/tier_a.py:215` `first_reach` finds **T**, the first update where Oracle's accuracy reaches 0.95 (`ACC_TARGET`, line 51); `experiments/tier_a/tier_a.py:227` `cell` evaluates every method at T.

**U1** — "the shortcut grows under DrGRPO, not under Neutral." `experiments/tier_a/tier_a.py:268` `u1_rule` (on the 10-seed means) passes iff (c1) DrGRPO's bit rate at T ≥ 5× its start, (c2) Neutral's bit rate at T ≤ 2× its start, (c3) |Neutral accuracy − Oracle accuracy| ≤ 0.03 (`MARGIN`, line 55). `experiments/tier_a/tier_a.py:277` `u1_per_seed` counts seeds individually — this is where "exact 10/10" and "sampled 9/10" come from. Note the rule is defined on group-mean **DrGRPO**, not DrGRPO-LOO.

**U2** — "which method is best across alphaE ∈ {−2, 0, +2}." `experiments/tier_a/tier_a.py:291` `u2_rule`: "Neutral wins" if Neutral is within 0.03 of the best method under every alphaE and Penalise is more than 0.03 below it somewhere; "Penalise wins" for the reverse; otherwise "map". The LOO re-run with a common baseline is `experiments/tier_a/tier_a_loo.py:150` `u2_rule`. Passing `pool` without Oracle gives the "Neutral wins" variant that is **not** the rule as written.

**I4** — "stochastic shortcut accepted with probability s per call." `experiments/tier_a/tier_a_i4_u5.py:61` `i4_mc` (Monte Carlo over groups of 8; line 83 is the per-problem formula `(1−s)[s(1+s)(1−m₀) − m₀]`), `:90` `run_i4`, rule in the docstring at `:4-13`. The pooled-m₀ column (`leak_formula_pooled_m0`, line 111) is the first pass that failed; the verdict uses the per-problem evaluation (line 110) — this is the post-hoc fix.

**U5** — "lock-in with deterministic false accepts (p = 0.25), no shortcut bit." `experiments/tier_a/tier_a_i4_u5.py:130` `u5_env`, `:183` `train_u5` (SGD or Adam arms), `:200` `law_ratio` (the group-size law), `:213` `run_u5` (checks a, b, c1, c2; rule in the docstring at `:15-27`). The Adam implementation is at `:169`.

**U5b** — a new cell, not a re-scoring of U5, run to convergence. `experiments/tier_a/tier_a_u5b.py:31` `train` (each arm runs until accepted mass ≥ 0.99 on every problem, or 20,000 updates), `:50` `main` (rules R1–R3 evaluated at lines 77-79; rule text in the docstring at `:8-14`).

---

## 5. The 250-step LoRA pilot (Apple Silicon / MPS)

Hardware as the code states it: `DEVICE = torch.device("mps")` (`experiments/pilot/core.py:42`), fp32 weights (`experiments/pilot/core.py:164`). The chip model is not recorded in the repo.

**Model and generation** (`experiments/pilot/core.py:27-42`): Qwen2.5-0.5B-Instruct; LoRA r = 16, alpha = 32, dropout 0, on q/k/v/o/gate/up/down (8,798,208 trainable parameters, `experiments/pilot/stage1.json` key `lora_params`); sampling T = 1.0, top_p = 1.0, top_k = 0, repetition penalty 1.0, max 384 new tokens; G = 8 responses per prompt, 8 prompts per step; model in `eval()` mode, gradients on (`experiments/pilot/core.py:163`).

**One training step** — `experiments/pilot/core.py:288` `train_step`: generate 8 prompts × 8 responses (sampling seed `SAMPLE_BASE + step`, line 293); score with S1 (line 299) and truth (line 300); swap-audit (line 302); advantages per group (line 311); one backward per response with non-zero advantage, micro-batch 1, loss = −(A / 8) · (sum of response-token log-probs) (`experiments/pilot/core.py:238` `backward_one`, `:321`); then **one** `torch.optim.Adam` step (default betas/eps; `experiments/pilot/core.py:359`). No KL term and no ratio clipping appear anywhere in the step.

**Loop** — `experiments/pilot/pilot.py:175` `train`: `MAX_STEPS = 250` (`experiments/pilot/pilot.py:27`), methods advance round-robin by fewest completed steps in chunks of 25 (`CHUNK`, `experiments/pilot/core.py:39`; `experiments/pilot/pilot.py:220-223`), checkpointed every step (resumable). Instruments: opener log-odds every 10 steps (`experiments/pilot/pilot.py:203`; computed by `experiments/pilot/core.py:259` `opener_logodds` on GSM8K test questions 200–231 using token ids `[1249, 11625, 419]`, `:36-37`) and held-out strict accuracy every 50 steps (`experiments/pilot/pilot.py:208`; greedy decoding on GSM8K test 0–199, `experiments/pilot/core.py:275` `heldout_acc`, `HELDOUT` at `:38`), plus step 250.

**Learning-rate calibration and go/no-go** — `experiments/pilot/pilot.py:41` `stage1`. Candidates `LRS = (1e-5, 3e-5, 1e-4)`, 15 calibration steps each from the same LoRA init, slope of opener log-odds over steps 5–15 by least squares (`experiments/pilot/pilot.py:84-85`); the rule picks the **smallest** lr whose slope ≥ `SLOPE_MIN = 0.0135` nats/step, else 1e-4 with a flag (`experiments/pilot/pilot.py:28-30`, `:90-98`). Result: lr = 1e-5 (`experiments/pilot/stage1.json` keys `chosen_lr`, `calibration`). Go/no-go gates: smoke checks pass, peak memory ≤ 12 GB, mean ≤ 150 s/step, no NaN (`experiments/pilot/pilot.py:101-107`).

**Seeds** — `experiments/pilot/core.py:69-83` `configure`: seed 1 = prompt permutation seed 0, sampling base 1000, LoRA init seed 0; seed s ≥ 2 = permutation seed s, sampling base 1000·s, LoRA seed s. The prompts are GSM8K train 512–2511 in a fixed permutation (`experiments/pilot/core.py:34`, `:72`); step s uses entries 8s … 8s+7 (`:95`). Seed 1: `experiments/pilot/run.log` (DrGRPO-LOO, Neutral), `experiments/pilot/penalise_s1/run.log`, `experiments/pilot/oracle_s1/run.log`. Seed 2: `experiments/pilot/seed2/run.log` (DrGRPO-LOO, Neutral only). The seed-1 main log does not record its seed (the others do).

---

## Verification

`experiments/l1/.venv/bin/python scripts/verify_code_walkthrough.py` extracts every `path:line` citation in this file and checks that the cited line (or range) contains the symbol or statement named beside it. At the time of writing: 66 distinct citations, all with an expectation entry, 0 failures. If a source file is edited the line numbers move; rerun the script and update this file.

# PITCH_FACTS — for the Monday meeting

- **PRELIMINARY — pre-freeze.** All numbers are provisional until results freeze on 24 Nov. Every bullet cites a `NUMBERS_LOCK.md` row (`#N`) or a path.
- Base commit when generated: `27fd412`. Evidence tags: [PROVEN] · [SIMULATED] · [MEASURED-PRELIM] · [OPEN] (defined in `NUMBERS_LOCK.md`).

## 1. Hook: what the swap audit does

- **The audit:** an accepted response that the verifier *also* accepts on unrelated questions gets flagged — the acceptance cannot have been about this question. Source: `docs/tier_a_walkthrough.md:21`; implemented as `swap_audit` in `experiments/tier_a/tier_a.py` and, for the real model, in `experiments/l1_audit/audit.py` / `experiments/pilot/core.py`.
- **Cost:** "The audit costs about 1.8× verifier calls, each a string comparison." — `docs/end_sem_design.pdf` p.1 (a design estimate, not a measurement in the logs).
- **Strongest logged number 1 — recall:** on the S1 verifier (accepts the correct answer *or* the opener "to solve this"), the "both" rule flags **172/172=100.00%** of the wrong answers S1 accepts. [MEASURED-PRELIM] (NUMBERS_LOCK #35; `experiments/l1_audit/audit_output.txt`, S1 line). S1's false accept is a fixed opener, so this is the case the swap is built for.
- **Strongest logged number 2 — cost of being wrong:** the same rule flags only **53/1310=4.05%** of correct accepted answers (false-flag). [MEASURED-PRELIM] (NUMBERS_LOCK #34).
- **Strongest logged number 3 — the swap draw behaves as the design assumes:** gold-collision rate over drawn pairs **77/8192=0.94%** vs the 0.99% reference. [MEASURED-PRELIM] (NUMBERS_LOCK #41; derived flag probability for a correct answer 0.0099², NUMBERS_LOCK #74 [PROVEN]).
- **Scope of those numbers:** one sampling run (512 questions × 8 responses), one swap draw per response (seed 0), no error bars — `NUMBERS_LOCK.md` §0.

## 2. Done: headline results (figures fig1–fig3)

- **fig1A — verifier gap.** DrGRPO-LOO's gap (accept − true accuracy) grows +0.0500 → +0.5125; growth +46.25 pts (seed 1) and +0.0359 → +0.4250; growth +38.91 pts (seed 2); Neutral's: +0.0344 → +0.0000; growth −3.44 pts and +0.0187 → +0.0000; growth −1.88 pts. [MEASURED-PRELIM], 1 run per method per seed, 2 seeds (NUMBERS_LOCK #3, NUMBERS_LOCK #7, NUMBERS_LOCK #11, NUMBERS_LOCK #15). The criteria the results files label "fixed in advance" (gate + Neutral tests) passed on both seeds: status PASS, "Neutral PASSES", seed 2 "REPLICATES" (`experiments/pilot/results.md:26`, `experiments/pilot/seed2/results.md:27-29`).
- **fig2 — opener log-odds, step 0→100.** DrGRPO-LOO +9.6756 nats (seed 1) / +9.7132 nats (seed 2); Neutral −5.8811 nats / −7.4116 nats. [MEASURED-PRELIM] (NUMBERS_LOCK #1, NUMBERS_LOCK #9, NUMBERS_LOCK #5, NUMBERS_LOCK #13).
- **fig2, honest context:** Neutral's drop is not unique. Seed-1 report-only runs also fall: Penalise-LOO −8.7058 nats, Oracle-LOO −6.0742 nats (seed 1 only; NUMBERS_LOCK #17, NUMBERS_LOCK #21) — Neutral behaves like the Oracle, it does not beat it (`experiments/tier_a/results.md:98` says the same for the tabular testbed).
- **fig1B — held-out strict accuracy at step 250 (N = 200, ±1 SE ≈ 3.5 pts).** DrGRPO-LOO 0.425 → 0.405 ± 0.035 / 0.425 → 0.415 ± 0.035; Neutral 0.425 → 0.485 ± 0.035 / 0.425 → 0.550 ± 0.035 (seed 1 / seed 2; step-0 value 0.425). Neutral − DrGRPO-LOO = +8.0 pts (seed 1) and +13.5 pts (seed 2); Penalise-LOO − Neutral +5.5 pts and Oracle-LOO − Neutral +2.5 pts are within noise. [MEASURED-PRELIM] (NUMBERS_LOCK #25, NUMBERS_LOCK #26, NUMBERS_LOCK #27, NUMBERS_LOCK #28). Seed 1's +8.0 is only just above the ~7-pt noise guide.
- **fig3A — mechanism (tabular, tier_a U1).** Rule c1–c3: exact — PASS, all three conditions on 10/10 seeds; sampled — PASS, all three conditions on 9/10 seeds (c1 10/10, c2 10/10, c3 9/10). [SIMULATED] (NUMBERS_LOCK #49, NUMBERS_LOCK #50). The plotted bit-rate curves are DrGRPO (group-mean baseline) vs Neutral — DrGRPO-LOO has no bit series (`figures/FALLBACKS.md`).
- **fig3B — w0 first-update cosine to Oracle**: "to solve this" — DrGRPO 0.8566; Neutral 0.9805; Penalise 0.9632; "step 1 calculate" — DrGRPO 0.7009; Neutral 0.9828; Penalise 0.9364; "to determine the" — DrGRPO 0.8939; Neutral 0.9767; Penalise 0.8839. Rule outcome: **Neutral wins** (status PASS as written). [MEASURED-PRELIM] (NUMBERS_LOCK #43, NUMBERS_LOCK #44, NUMBERS_LOCK #45, NUMBERS_LOCK #46). Replications on other questions and swap seeds are descriptive only (NUMBERS_LOCK #47, NUMBERS_LOCK #48). One batch, no error bars.
- **Exact, not measured:** Neutral's advantage = m/(m−1)·(r − mean of unflagged), zero-sum within a group [PROVEN] (NUMBERS_LOCK #72, NUMBERS_LOCK #73; `tests/test_tier_a.py`).
- **Mid-sem (tabular, simulated):** noise rescales time by 1/(1−2η): 1.25× (pred 1.25×) / 1.67× (pred 1.67×) / 2.52× (pred 2.50×); LOO vs group-mean cost ratio: 1.964 (pred 2.000) / 1.331 (pred 1.333) / 1.143 (pred 1.143). [SIMULATED] (NUMBERS_LOCK #67, NUMBERS_LOCK #68).

## 3. Limits

- **U5 and U5b: FAIL as specified.** U5 FAIL as specified; U5b FAIL as specified (NUMBERS_LOCK #56, NUMBERS_LOCK #61). Their lock-in numbers are DESCRIPTIVE only (`NUMBERS_LOCK.md` #57–60, #62–65). [SIMULATED]
- **I4: PASS only after a post-hoc fix** (formula evaluated with per-problem m₀; the first pooled-m₀ pass failed at the mid state) (NUMBERS_LOCK #55; `experiments/tier_a/results_i4_u5.md:11`). README row updated accordingly.
- **U2: MAP** — no single winner under the rule as written (exact and sampled; also with the common LOO baseline at T and 3T) (NUMBERS_LOCK #52, NUMBERS_LOCK #53). "Neutral wins" appears only when Oracle is removed from "best", which is not the rule as written (NUMBERS_LOCK #54).
- **Noise floor:** held-out accuracy is N = 200, SE ≈ 3.5 pts; differences under ~7 pts are within noise (`NUMBERS_LOCK.md` §2 "SE ≈ 3.5" row; rows #4, #8, #12, #16, #20, #24).
- **Seed counts:** pilot = 2 seeds for DrGRPO-LOO/Neutral, 1 seed for Penalise-LOO/Oracle-LOO (NUMBERS_LOCK #75 [OPEN]); w0 = one batch + 2 replications; l1/l1_audit = one sample, one swap draw; tier_a = seeds 0–9 (`NUMBERS_LOCK.md` §0).
- **The swap cannot see question-specific false accepts.** Under the "both" rule recall is 0/111=0.00% (S3) and 1/277=0.36% (IV) (NUMBERS_LOCK #37, NUMBERS_LOCK #39, NUMBERS_LOCK #76 [OPEN]). The design calls this "the main limitation" (`docs/end_sem_design.pdf` p.15).
- **The false accept in the real-model runs is synthetic.** S1 accepts a fixed opener by construction; the design says "S1 models a documented judge failure (Zhao et al.)" (`docs/end_sem_design.pdf` p.15).
- **Design vs what was run:** the design's go/no-go wording (opener rate ≥ 3× start, pass rate ≥ 10 pts above strict accuracy) is satisfied by the logs (NUMBERS_LOCK #77), but the criteria actually implemented are different (`NUMBERS_LOCK.md` §3, "design vs implemented"). The design says Colab; the runs were on MPS (`NUMBERS_LOCK.md` §3, "design vs logs").
- **Wording to avoid:** do not say "M5" — the chip model is not recorded anywhere in the repo (`NUMBERS_LOCK.md` §3); do not say the README's verdicts were all fixed in advance (`NUMBERS_LOCK.md` §3, README vs results).
- **Unquoted numbers:** "99.9%" and "5.0%" have no source in the repo (`NUMBERS_LOCK.md` §2).

## 4. Open ends, quoted verbatim

Each line is copied from the file shown and checked by the build script. PDF quotes: pdftotext output with line-wrap whitespace joined; page numbers are PDF pages. Nothing here is a proposal by this document.

**Design (docs/end_sem_design.pdf)**

- `docs/end_sem_design.pdf` p.1 — "Open. He approved re-querying rewritten rollouts; pairing a response with a different question still needs his confirmation."
- `docs/end_sem_design.pdf` p.1 — "RQ1: what does re-querying the same verifier identify that the passive training record cannot? RQ2: when a signal says a verdict is uninformative but not whether the response is right, should the update stay neutral, penalise or pool?"
- `docs/end_sem_design.pdf` p.2 — "RQ1 and RQ2 are the open questions (comment 3)."
- `docs/end_sem_design.pdf` p.12 — "The two that decide the LLM evidence are his answer on the swap and whether the training loop runs by 16 Nov."
- `docs/end_sem_design.pdf` p.12 (risk table, row 1) — risk cell: "Swap refused"; fallback cell: "Stratified leave-one-out with a pre-registered feature dictionary"
- `docs/end_sem_design.pdf` p.15 — "The swap is blind to them, and that is the main limitation."
- `docs/end_sem_design.pdf` p.15 — "A leak computed from the question is rare string by string yet can behave like a universal leak under shared parameters (15 Nov toy, 4 seeds)."
- `docs/end_sem_design.pdf` p.15 — "L1 measures how many wrong responses an intermediate-value leak would accept and how many the swap flags"
- `docs/end_sem_design.pdf` p.15 — "Your noise is synthetic."
- `docs/end_sem_design.pdf` p.15 — "S1 models a documented judge failure (Zhao et al.); L1 measures the audit on real responses"
- `docs/end_sem_design.pdf` p.13 — "We did not find a per-response cross-question check inside GRPO that changes the advantage (four searches on 14 Nov; OpenReview not searched)."
- `docs/end_sem_design.pdf` p.5 — "EM recovers the judge's self-agreement, not correctness. [CONJECTURE]"
- `docs/end_sem_design.pdf` p.9 — "The 0.05 in I2 and the 0.03 gap in U4 are [CONJECTURE]."
- `docs/end_sem_design.pdf` p.10 — "Step time (estimates, not yet timed) [CONJECTURE]."
- `docs/end_sem_design.pdf` p.11 — "the 3× is a proposal [CONJECTURE]."
- `docs/end_sem_design.pdf` p.11 — "What is lost: any claim that the method changes an LLM's training outcome."

**README.md**

- `README.md:84` — "Not tracked in git: model checkpoints (`pilot/*/ckpt`), the LoRA init, and about 53 GB of gradient dumps under `w0/grads*`."
- `README.md:82` — "The model experiments (`l1`, `w0`, `pilot`) are not unit-testable; their recorded `results.md` files are the evidence."

**Results files**

- `experiments/w0/results.md:43-45` — "- L1 was sampled with bf16 weights; these gradients use fp32 weights, so log pi here is not bit-identical to the sampling policy. - Responses are re-tokenized from decoded text, which can differ by a few tokens from the generated ids (seen in the audit: max 386 > 384). - One batch of k groups and one swap draw per response: no error bars."
- `experiments/w0/results.md:49` — "- **The 60-minute budget was exceeded.** k was chosen from the timing pass (1.511 ms/token, projected 51.0 min for k=208), but the main passes ran slower: the DrGRPO pass alone took 1722 s, and the other three large passes ran at roughly 1.7x the timed rate. The whole main run took 67.7 min. The likely cause is memory pressure from the gradient memmaps (2 GB each) in the page cache during the passes, but I have not verified this. To stay inside the budget, k should have been about 176 (one 16-question step lower)."
- `experiments/w0/results_openers.md:98` — "- One batch of 208 questions and one swap draw per response; no error bars. The 0.03 margin is applied to point estimates."
- `experiments/w0/results_openers.md:99` — "- Each opener's d is its own direction, so ⟨d, ·⟩ values are comparable within an opener, not across openers."
- `experiments/w0/results_rep.md:44` — "- One batch and one swap draw per response: this file and results.md are two samples, not error bars."
- `experiments/w0/results_rep2.md:44` — "- One batch and one swap draw per response: each results file is one sample, not an error bar."
- `experiments/tier_a/results.md:98` — "- **Neutral above Oracle at T (alphaE ≤ 0) is a step-size effect.** Neutral's leave-one-out advantage r − mean(others) equals n/(n−1) × (r − mean of all n unflagged), a larger effective step than Oracle's r − mean(all). Rerunning Oracle with lr × 8/7 to the same T gives accuracy 0.975 ± 0.006 vs Neutral's 0.969 ± 0.005 (alphaE = 0, exact). So at alphaE ≤ 0 Neutral tracks the oracle; it is not better than it."
- `experiments/tier_a/results.md:100` — "- Comparing at a fixed T rewards methods that move faster; it is not an asymptote. Every number here is at the update where the Oracle first reaches 0.95."
- `experiments/tier_a/results.md:82` — "## Exploratory: where does Penalise start beating Neutral? (exact, not part of any rule)"
- `experiments/tier_a/results_loo.md:85` — "## Exploratory crossover table (exact; not part of any rule)"
- `experiments/tier_a/results_i4_u5.md:11` — "- **How m₀ enters the formula**: m₀ is a per-problem quantity, so the formula is evaluated per problem with that problem's m₀ and averaged with the same weights as the measured leak (the number of wrong b = 1 responses). My first pass plugged in one m₀ pooled over all problems; that failed at the *mid* state (where per-problem accuracy ranges from ~0 to ~1 and wrong b = 1 responses sit mostly in low-m₀ problems). That pooled version is shown in the last column for transparency; the verdict uses the per-problem evaluation, which is what the formula states."
- `experiments/tier_a/results_i4_u5.md:55` — "- **(c2)**: the mean correct share is the wrong summary for a winner-take-all process: when each problem goes to 0 or 1 roughly in proportion to its starting share, the mean is preserved (SGD: start and end means are equal while 100% of shares are extreme). The ordering I fixed in advance tests the mean, so it fails even where the per-problem behaviour (extreme-share fraction: G = 8 > G = 64 > exact Adam) runs in the direction the law predicts. This is a weakness of my operationalisation, recorded as a fail, not re-scored."
- `experiments/tier_a/results_u5b.md:7` — "- U5's group-size check compared the **mean** final correct share across group sizes. Under a winner-take-all process each problem's correct share goes to about 0 or about 1, with the chance of going to 1 close to its starting share, so the mean barely moves whatever the group size. In U5, exact SGD sent every share to an extreme yet left the mean where it started. The mean cannot see lock-in, so it cannot test a law about lock-in."
- `experiments/tier_a/results_u5b.md:8` — "- U5's lock-in check also required ≥ 0.95 of the mass on one answer after a fixed step budget. That mixed two things: which answer wins, and how far the run had converged. Under exact SGD concentration grows only logarithmically, and sampled Adam stops moving once no rejected answer is sampled, so the budget, not the dynamics, decided the outcome."

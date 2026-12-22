# Literature search: overlap with notes/claim.md

Searched 7 Dec 2026: arXiv, Semantic Scholar (the citations of Egashira et al.), OpenReview (via web search). Every paper
in the table had its arXiv abs page and HTML full text opened. **Read-depth caveat:** for most papers the fetch tool
returned about the first 40k characters verbatim and only a machine summary of the rest. Overlap points that come from
the unread remainder are marked *(summary)* and are not verified against the paper text. No PDF was read in full.

## 1. Table

| title | link | year | what it shows | overlap |
|---|---|---|---|---|
| Wrong the Same Way: Cross-Prompt Sharing Both Suppresses and Amplifies Reward Hacking in RLVR (Li, Pandey, Chen; NeurIPS 2026 workshop) | https://arxiv.org/abs/2611.13218 | 2026 | Small transformer on arithmetic. Verifier with FN = 0 that also accepts designated wrong strings. Derives the rich-get-richer drift between equally rewarded answers, and shows cross-prompt sharing (leak universality u) decides whether a leak is suppressed or amplified. Per-prompt copies remove the u-dependence. | **partial (closest)** |
| Rate or Fate? RLV^εR: Reinforcement Learning with Verifiable Noisy Rewards (Rad et al.) | https://arxiv.org/abs/2601.04411 | 2026 | Bandit / replicator model of GRPO with FP/FN rates. Phase transition in Youden's J = TPR − FPR. Among good arms, winner-take-all goes to the arm with the highest initial probability. | partial |
| Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR (Egashira et al.; COLM 2026) | https://arxiv.org/abs/2605.02909 | 2026 | Systematic FNs behave like random noise. Systematic FPs give a plateau or a collapse depending on the trigger, not the error rate. A plateau occurs when "almost every rollout receives a positive reward". G = 4 only. | partial |
| Collective Dynamics of Self-Reinforcement: How Cross-Task Coupling Drives Policy Collapse in Unsupervised RLVR (Ding) | https://arxiv.org/abs/2610.37553 | 2026 | Majority-vote self-reward (no verifier). Each problem "is pushed toward its current majority answer and then freezes". Unanimous groups have zero advantage. Larger groups narrow the unstable window. Adam keeps the same law with a larger constant *(summary)*. | partial |
| GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number (Bay, Yearick) | https://arxiv.org/abs/2607.00152 | 2026 | Exact finite-G identities for binary reward. Silent-group rate p^G + (1−p)^G. Group-mean centring = RLOO × (1 − 1/G) (Prop. 1). No optimizer, no verifier noise. | partial (the 1 − 1/G factor and zero-advantage groups) |
| Gradient Starvation in Binary-Reward GRPO (Nie et al.) | https://arxiv.org/abs/2605.07689 | 2026 | All-pass/all-fail groups give exactly zero gradient. The degenerate rate exceeds the i.i.d. prediction and depends on G. A fixed-reference sign advantage removes the starvation. | partial (freezing only) |
| F-GRPO: Don't Let Your Policy Learn the Obvious and Forget the Rare (Plyusov et al.) | https://arxiv.org/abs/2602.06717 | 2026 | Finite groups concentrate mass on sampled common correct solutions. Unsampled correct mass can shrink. Tail-miss probability is non-monotone in N. Plain logit ascent; AdamW only in LLM runs *(summary)*. | partial (concentration among rewarded answers, G) |
| DAPO: An Open-Source LLM RL System at Scale (Yu et al.) | https://arxiv.org/abs/2503.14476 | 2025 | Dynamic sampling filters groups with accuracy 0 or 1, because "a zero advantage results in zero policy gradients" (§3.2). | partial (freezing mechanism only) |
| No Prompt Left Behind: Exploiting Zero-Variance Prompts (RL-ZVP; Le et al.; ICLR 2026) | https://arxiv.org/abs/2509.21880 | 2025 | Zero-variance prompts are 30–99% of batches. Gives them entropy-shaped nonzero advantages. | none (only background on zero-advantage groups) |
| Understanding R1-Zero-Like Training (Dr. GRPO; Liu et al.) | https://arxiv.org/abs/2503.20783 | 2025 | Removes std and length normalization from GRPO. Our LLM runs use its mean-centred, leave-one-out variant. | none |
| RLVR: GRPO's Effective Loss, Dynamics, and Success Amplification (Mroueh) | https://arxiv.org/abs/2503.06639 | 2025 | Fixed-point recursion for success probability that depends on p_ref. Exact-p theory with no verifier noise and no optimizer. | none |
| On the Hidden Objective Biases of Group-based RL (Fontana et al.) | https://arxiv.org/abs/2601.05002 | 2026 | AdamW cancels *reward scaling* (β = 0). Adam momentum keeps moving parameters after the advantage gradient is zero (Prop. 3). No answer race. | none (Adam × GRPO, but a different effect) |
| Do We Need Adam? SGD for RL in LLMs (Mukherjee et al.) | https://arxiv.org/abs/2602.07729 | 2026 | SGD matches AdamW for GRPO/PPO and gives very sparse updates. No drift or race analysis. | none |
| Understanding the Effect of Stochasticity in Policy Optimization (Mei et al.; NeurIPS 2021) | https://arxiv.org/abs/2110.15572 | 2021 | With on-policy *sampled* gradients, softmax PG still converges (in probability). Normalized PG (GNPG) and NPG commit to any arm with positive probability (Thms 3–4). | partial (normalisation + sampling → commitment) |
| On the Global Convergence Rates of Softmax PG Methods (Mei et al.; ICML 2020) | https://arxiv.org/abs/2005.06392 | 2020 | Exact-gradient O(1/t) rate whose constant depends on initialisation. Cited by 2611.13218 for "rich-get-richer". | none directly (origin of the drift term) |
| Optimistic Verifiers Get Hacked (V et al.) | https://arxiv.org/abs/2611.21538 | 2026 | Exact process oracle on access-control policies. Outcome-only verifiers "saturate and stop teaching". | none (saturation in a different setting) |
| When the Reward Suite Is Leaky (Zhang; preregistered) | https://arxiv.org/abs/2607.11022 | 2026 | MBPP natural FPs. Base models already produce the same wrong programs, and FP incidence does not grow. Fully leaky tasks are *not* zero-gradient pockets: 76.8% of their groups are mixed *(summary)*. | partial (and partly contrary) |
| Honesty Is a Race (Bottman, Oblomkov) | https://arxiv.org/abs/2611.15779 | 2026 | Unverifiable "bluff" reward. Outcome set by pre-RL success rate p; "the bluff leads at first, and a checked run can still win". Adam momentum shifts the turn a few steps. | none (different error model; race framing) |
| Audit Where Hacks Pay (Li et al.) | https://arxiv.org/abs/2610.35716 | 2026 | Strong-verifier audits in GRPO. The starting-state sign of advantage mass on hacks predicts suppression in 33/39 runs. "adaptive optimizers ... break its corollary". | none |
| Are Verifier Errors Independent Within a GRPO Group? (Xin) | https://arxiv.org/abs/2609.06386 | 2026 | Verifier errors correlate within a group. Observed degenerate-group rate 0.65–0.67 vs 0.09–0.10 i.i.d. k = 8, no dynamics. | none |
| Procedure without Judgment (V et al.) | https://arxiv.org/abs/2611.21529 | 2026 | Exact verifier. RL saw zero within-group variance on all 21 steps and never updated *(summary)*. | none |
| Checking the Checkers: A Synthesis of Verifier Noise and Robustness in RLVR (Gupta, Joshi; survey of 58 studies) | https://arxiv.org/abs/2610.17824 | 2026 | Error structure matters more than error rate. FP-driven drop "follows the trigger's conditional advantage times its initial frequency". Correlated errors × group size "remains unexplored" *(summary)*. | none (survey; no Adam or G result) |
| LLMs Gaming Verifiers (Helff et al.) | https://arxiv.org/abs/2604.15149 | 2026 | Extensional verifiers induce enumeration hacks. Growing hacking gap. | none |
| RLVR with Verifiable yet Noisy Rewards under Imperfect Verifiers (Cai et al.) | https://arxiv.org/abs/2510.00915 | 2025 | Asymmetric FP/FN channel with reweighting corrections. AdamW, G = 8 as settings only. | none |
| One Token to Fool LLM-as-a-Judge (Zhao et al.) | https://arxiv.org/abs/2507.08794 | 2025 | Opener "master keys" ("Thought process:") give 60–90% FPR in LLM judges. Background for style-type FPs. | none |
| From Accuracy to Robustness: Rule- and Model-based Verifiers (Huang et al.; EMNLP 2026) | https://arxiv.org/abs/2505.22203 | 2025 | Rule-based verifiers give FNs. Model-based verifiers get hacked by prefixes during RL. | none |
| Spurious Rewards: Rethinking Training Signals in RLVR (Shao et al.) | https://arxiv.org/abs/2506.10947 | 2025 | Random or incorrect rewards still help Qwen2.5-Math, through clipping that "amplif[ies] high-prior behaviors". G = 16 fixed. | none (high-prior amplification, but by clipping) |

**Named in search results but not opened, so not in the table (unverified):**

- the Mitsuhashi et al. GSM8K noise study
- Lin et al. 2026 on the correct-answer extinction window in TTRL
- the OSF preregistration "VERIFLOW" (https://osf.io/bs3wq; the page is a JavaScript shell and its content did not load, though the search snippet says it studies GRPO on Qwen2.5-0.5B with verifier false acceptance; worth opening by hand)
- Mei et al. "Escaping the Gravitational Pull of Softmax" (no arXiv id found)
- Redrouthu & Stokes, "The Capability Frontier of GRPO" (NeurIPS 2026 poster)
- 2-GRPO (arXiv 2510.00977)

## 2. Partial overlaps: exact location, and what they do not cover

**Wrong the Same Way (2611.13218). This is the closest paper.**
- Overlap:
  - §4 (after Corollary 1) gives, under exact gradient flow, d/dt log(π1/π2) = (1/N)(π1 − π2)(1 − V(x)) for two equally rewarded responses, calling it "the rich-get-richer behavior of softmax policy gradient" (citing Mei et al. 2020). Appendix A.3, "Rich-get-richer under vanilla policy gradient", derives it *(summary)*. This is our F2 drift, with 1 − V(x) playing the role of our 1 − J.
  - Setting: FN = 0 with fixed accepted wrong strings, which matches ours.
  - Shared vs local: §6.2, Corollary 1 ("Per-prompt parameters cannot see universality") and Fig. 2. Per-prompt copies give slope +0.0019/doubling against +0.0210 shared. This overlaps our style/answer taxonomy ("shared spreads, local stays local").
- Not covered:
  - The (1 − 1/G) factor and any G sweep. Only G = 8 under sampled GRPO with std normalisation (§6.4).
  - **Exact Adam cancelling the drift, or sampled Adam's partial cancellation shrinking with G.** Not found. Their Adam runs (exact-expectation gradients, §5) show prompt-local drift whose sign depends on learning rate: "all ten seeds suppress ... at the three smallest learning rates and all ten amplify it at the two largest" (§6.1). That is in a shared transformer, where Adam normalises weights rather than answer logits. It is a warning that our tabular cancellation may not transfer to shared parameters (see verdict).
  - Zero-advantage freezing. Not found; their main runs use exact expectations.
  - The P(lock correct | x) step at x = 0.
  - Style-type (opener) triggers that are *compatible* with the correct answer. Their leaks are wrong strings that compete with it.

**Rate or Fate? (2601.04411)**
- Overlap:
  - The Fig. 2 caption: "among the good arms the algorithm converges to the one with the highest initial probability" (winner-take-all, §5.1, App. I).
  - Boundary states are "absorbing" (§3.1) *(summary)*.
  - Sampling noise from finite G scales as O(G^(−1/2)) (§5.3) *(summary)*.
- Not covered:
  - Races between an accepted *wrong* answer and the correct one. Their FP rate is homogeneous.
  - Any optimizer (the update is plain gradient, Eq. 3).
  - G changing the winner.
  - Zero-advantage freezing.
- Note: their J is Youden's index, not our accepted mass.

**Egashira et al. (2605.02909)**
- Overlap:
  - The plateau mechanism, "almost every rollout receives a positive reward, leaving little useful learning signal" (§4.2, §3), is the saturation half of our freeze.
  - Trigger type matters ("Certainly" plateaus, "python" collapses).
  - Initial trigger frequency × conditional advantage decides exploitation (§4.3) *(summary)*.
- Not covered:
  - Adam vs SGD (AdaFactor only, *(summary)*).
  - Any G sweep (G = 4).
  - A per-answer race or lock-in analysis.
  - Zero-advantage groups as such.
  - A per-prompt fixed wrong answer.

**Collective Dynamics (2610.37553)**
- Overlap:
  - Binary-softmax self-reinforcement toward the current majority, then freezing.
  - Unanimous groups give zero advantage (§3).
  - Larger groups narrow the unstable window (§3, App. C).
  - Adam "more tolerant, but the law is unchanged" (App. C) *(summary)*.
- Not covered:
  - Any verifier or false positive (the reward is majority vote).
  - Adam *cancelling* the drift.
  - A race between two rewarded answers.

**Bay & Yearick (2607.00152), Nie et al. (2605.07689), DAPO (2503.14476)**
- Overlap:
  - Zero-advantage / silent groups and their dependence on G.
  - The (1 − 1/G) centring factor (Bay & Yearick, Prop. 1).
- Not covered: false-positive verifiers, any race among accepted answers, any optimizer.

**F-GRPO (2602.06717)**
- Overlap:
  - Concentration onto sampled common solutions among rewarded answers (Prop. 3.2, Eq. 10).
  - Non-monotone dependence on N (Lemma 3.1).
- Not covered:
  - False positives.
  - Dependence on the initial lead.
  - Adam.

**Mei et al. 2021 (2110.15572)**
- Overlap: normalised PG with *sampled* gradients commits to any arm with positive probability (Thms 3–4), while plain softmax PG does not (Thm 2). This is the bandit analogue of "normalisation + sampling noise ⇒ lock-in".
- Not covered: ties among equally rewarded arms, GRPO groups, Adam itself, and false positives.

**When the Reward Suite Is Leaky (2607.11022)**
- Overlap:
  - Per-task persistent FPs.
  - The base model already produces the same wrong outputs, i.e. selection rather than learned exploitation.
- Partly contrary: fully leaky tasks are *not* zero-gradient pockets (76.8% of their groups are mixed) *(summary)*. In Run C we saw 687/702 all-equal groups all-accepted.

## 3. Verdict

**Partially known, with the core mechanism already published.**
- **Known:**
  - The rich-get-richer race between equally rewarded answers under a FN = 0 verifier with accepted wrong strings is in print, in gradient-flow form with the same (1 − accepted mass) gating. It appears in Wrong the Same Way §4 / App. A.3 and in Rate or Fate's winner-take-all among good arms.
  - The (1 − 1/G) factor is a known centring identity.
  - Freezing from zero advantage on saturated groups is standard (DAPO, Nie et al., Bay & Yearick, Ding, and Egashira's "plateau").
  - Shared-vs-local false positives are now studied directly (Wrong the Same Way, u).
- **Not found in anything I opened:**
  - The optimizer × G part: exact-gradient Adam cancels the drift in a per-logit (tabular) parameterisation, while sampled Adam restores it partly, more at small G (P1, 18/18; P2's majority–minority |m̂|/√v̂ gap).
  - The finding that the lock-in curve is a step at x = 0 among accepted answers.
  - LLM-scale evidence that frozen groups preserve the C/W\* split at the freeze. *(Correction, 22 Dec 2026: this used a faulty answer parser and is not established; see `label_check_20261222/`.)*
  - A style trigger that is *compatible* with correctness (Run B) spreading to global saturation.
- **The Adam × G result is the defensible novel piece, but it has a real threat.** 2611.13218 runs Adam on *exact* gradients in a shared transformer and still sees prompt-local drift whose sign depends on the learning rate. So "exact Adam cancels" may hold only when Adam's coordinates are the answer logits. Our LLM evidence cannot settle this: G was never varied and Adam was never contrasted. Any write-up should cite 2611.13218 and Rate or Fate for the race, state the per-logit scope of the cancellation result, and treat the LLM freeze as exploratory.

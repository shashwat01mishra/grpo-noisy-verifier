"""EXPLORATORY toy check (tabular softmax, not the LLM), follow-up to gated_toy.py / notes/exploratory_k2question_seed102.md.

Setup as gated_toy.py: one question, answers (C, W*, R), logits theta, pi = softmax(theta), G = 4, V_C rewards
(C and W* accepted), LOO advantages, exact expected update by enumerating all 3^4 groups, plain gradient ascent lr 1.

Update rules for a FLAGGED question:
  ungated     A = LOO; every response i contributes A_i (e_{a_i} - pi)                    (Run C)
  gate        accepted A = 0; rejected keep LOO; same softmax update                  (seed-102 rule)
  equal-bump  accepted A = 0; a rejected response with A_i < 0 lowers theta_R by |A_i| (1 - pi_R), the same amount the
              softmax update lowers it, and raises EVERY other logit by the SAME amount |A_i| (1 - pi_R) / (K - 1),
              i.e. the same total the softmax update hands out, split equally instead of in proportion to pi
  drop        no update at all (the A2 rule in pilot 3), for reference

Prints: the W*-C logit-gap drift per step at three policies, 60-step races (W* share of accepted, pi_R), and one
stochastic race (sampled groups, 8 groups per step) to show whether the equal-bump freeze holds per sample, not only in
expectation."""
import itertools

import numpy as np

G, K = 4, 3
RULES = ("ungated", "gate", "equal-bump", "drop")
E = np.eye(K)


def response_update(a, Ai, acc, pi, rule):
    if rule == "drop" or (rule != "ungated" and acc):
        return np.zeros(K)
    if rule in ("ungated", "gate"):
        return Ai * (E[a] - pi)
    # equal-bump (only rejected responses reach here): lower theta_a by |A|(1 - pi_a), raise the others equally
    tot = Ai * (1 - pi[a])                                   # negative when A_i < 0
    return tot * E[a] - tot / (K - 1) * (1 - E[a])


def group_update(comp, pi, rule):
    r = np.array([1.0 if a < 2 else 0.0 for a in comp])
    A = r - (r.sum() - r) / (G - 1)
    return sum(response_update(a, A[i], r[i] > 0, pi, rule) for i, a in enumerate(comp)) / G


def expected(pi, rule):
    out = np.zeros(K)
    for comp in itertools.product(range(K), repeat=G):
        out += np.prod([pi[a] for a in comp]) * group_update(comp, pi, rule)
    return out


def softmax(th):
    p = np.exp(th - th.max())
    return p / p.sum()


def r4(xs):
    return [round(x, 4) for x in xs]


def race(pi0, rule, steps=60, lr=1.0, rng=None, n_groups=8):
    th = np.log(pi0)
    share, piR, gap = [], [], []
    for t in range(steps + 1):
        pi = softmax(th)
        if t % 20 == 0:
            share.append(float(pi[1] / (pi[0] + pi[1]))); piR.append(float(pi[2])); gap.append(float(th[1] - th[0]))
        if rng is None:
            g = expected(pi, rule)
        else:
            g = sum(group_update(tuple(rng.choice(K, size=G, p=pi)), pi, rule) for _ in range(n_groups)) / n_groups
        th = th + lr * g
    return share, piR, gap


if __name__ == "__main__":
    print(__doc__.split("\n\n")[0], "\n")
    print("1. Expected one-step drift of the W*-C logit gap, d(theta_W - theta_C), and of theta_R relative to the mean")
    for pi in ([0.3, 0.5, 0.2], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]):
        pi = np.array(pi)
        row = []
        for rule in RULES:
            g = expected(pi, rule)
            row.append(f"{rule} {g[1] - g[0]:+.5f} (R {g[2] - g.mean():+.4f})")
        print(f"   pi(C,W*,R) = {pi.tolist()}:  " + ";  ".join(row))
    print("\n2. 60-step expected-update races: W* share of accepted pi_W/(pi_C+pi_W) and pi_R at steps 0/20/40/60")
    res = {}
    for pi0 in ([0.3, 0.5, 0.2], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.05, 0.10, 0.85]):
        print(f"   start {pi0}")
        for rule in RULES:
            share, piR, gap = race(np.array(pi0), rule)
            res[(tuple(pi0), rule)] = (share, piR, gap)
            print(f"     {rule:10s} W* share {r4(share)}   pi_R {r4(piR)}   gap change {gap[-1] - gap[0]:+.2e}")
    # consistency with gated_toy.py (committed in c41fc08): 0.786 ungated, 0.784 gate at step 60 from (0.3, 0.5, 0.2)
    assert round(res[((0.3, 0.5, 0.2), "ungated")][0][-1], 3) == 0.786
    assert round(res[((0.3, 0.5, 0.2), "gate")][0][-1], 3) == 0.784
    print("   (ungated and gate reproduce gated_toy.py: 0.786 and 0.784 at step 60 from (0.3, 0.5, 0.2))")
    print("\n3. Stochastic race (sampled groups, 8 groups of G = 4 per step, rng 0), start (0.3, 0.5, 0.2)")
    for rule in RULES:
        share, piR, gap = race(np.array([0.3, 0.5, 0.2]), rule, rng=np.random.default_rng(0))
        print(f"     {rule:10s} W* share {r4(share)}   pi_R {r4(piR)}   max |gap change| {max(abs(x - gap[0]) for x in gap):.2e}")
    print("\n4. Why equal-bump freezes the ratio exactly: its update for a rejected response is"
          "\n   tot * (e_R - (1 - e_R)/(K-1)) = tot * K/(K-1) * e_R - tot/(K-1) * 1, and softmax ignores the constant"
          "\n   vector 1, so it is the same as lowering theta_R alone. theta_W - theta_C never moves, per sample.")

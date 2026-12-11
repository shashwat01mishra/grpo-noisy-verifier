"""EXPLORATORY toy check for notes/exploratory_k2question_seed102.md (not the LLM): tabular softmax over (C, W*, R),
G = 4, LOO advantages, exact expected update by enumerating all groups. "gated" = the seed-102 rule after a question is
flagged: accepted advantages 0, rejected keep the ungated LOO advantage. Prints E[g], the W*-C logit-gap drift, and a
60-step race from (0.3, 0.5, 0.2) with plain gradient ascent (lr 1), as in docs/learn/race_by_hand.py."""
import itertools, math
import numpy as np
G = 4
def expected(pi, gated):
    E = np.zeros(3)
    for comp in itertools.product(range(3), repeat=G):
        p = np.prod([pi[a] for a in comp]); r = np.array([1.0 if a < 2 else 0.0 for a in comp])
        A = r - (r.sum() - r) / (G - 1)
        if gated: A = np.where(r > 0, 0.0, A)
        g = sum(A[i] * (np.eye(3)[comp[i]] - pi) for i in range(G)) / G
        E += p * g
    return E
for pi in [np.array([0.3, 0.5, 0.2]), np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])]:
    for gated in (False, True):
        E = expected(pi, gated)
        print(f"pi(C,W,R)={pi.tolist()} gated={gated!s:5}: E[g]={np.round(E,4).tolist()}  d(theta_W - theta_C)={E[1]-E[0]:+.4f}  pi_W-pi_C={pi[1]-pi[0]:+.2f}")
def race(pi0, gated, steps=60, lr=1.0):
    th = np.log(pi0); out = []
    for t in range(steps + 1):
        pi = np.exp(th - th.max()); pi /= pi.sum()
        if t % 20 == 0: out.append(round(pi[1] / (pi[0] + pi[1]), 3))
        th = th + lr * expected(pi, gated)
    return out
print("W* share of accepted, steps 0/20/40/60, start (0.3,0.5,0.2): ungated", race(np.array([.3,.5,.2]), False), " gated", race(np.array([.3,.5,.2]), True))

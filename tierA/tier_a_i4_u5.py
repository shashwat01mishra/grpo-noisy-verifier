"""
Tier A cells I4 and U5 (pass rules from the End-Sem Design, Part 4b cell table).

I4  Stochastic shortcut: a b = 1 response is accepted on a given problem with probability s per
    call (u = 1). s in {1, 0.9, 0.7, 0.5}. Swap audit as before (2 other problems, flag only if
    both accept; gold collision 0.0099 per swap for correct responses).
    PASS if, for every s:
      flag rate (accepted wrong b = 1 responses that get flagged) within 0.02 of s^2, and
      leak (Neutral's mean advantage on wrong b = 1 responses) within 0.02 of
      (1 - s)[s(1 + s)(1 - m0) - m0], m0 = pass rate of unflagged responses.
    Measured by Monte Carlo over sampled groups of 8 at two policy states per seed:
      "start" (the tier_a start policy, bit 5%) and "mid" (Oracle-trained until accuracy >= 0.4,
      the design's m0 = 0.4 example), 10 seeds each.

U5  Lock-in with deterministic false accepts (8 answers per problem, no bit). Each wrong answer is
    a fixed false accept with probability 0.25 (drawn once per seed; at least one per problem).
    Reward = verdict, mean baseline (Dr.GRPO). Grid: exact SGD (lr 0.5, the pilot's), exact Adam,
    sampled Adam at G = 8 and G = 64 (Adam lr 0.05, betas (0.9, 0.999), eps 1e-8).
    PASS if all hold:
      (a) SGD and sampled Adam at G = 8: every problem ends on the accepted answer that was most
          probable at the start ("ends on" = it is the final argmax and holds >= 0.95 of the mass);
      (b) exact Adam: final correct share within 0.05 of its start on >= 90% of problems
          (correct share = P(correct) / P(accepted));
      (c) sampled Adam follows the group-size law. The design gives no numeric tolerance; fixed
          here before running: (c1) the law's E[g]^2/E[g^2] matches Monte Carlo within 0.005 for
          every accepted answer at every start state, G = 8 and 64; (c2) mean final correct
          share orders as G = 8 < G = 64 < exact Adam.
"""
import json
import os
import time

import numpy as np

import tier_a as TA
from pilot_robust_grpo import make_problems

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = TA.SEEDS
G = 8
S_GRID = [1.0, 0.9, 0.7, 0.5]
TOL = 0.02
N_GROUPS = 20000            # Monte Carlo groups per problem per state (I4)

# ================================================================= I4
def policy_states(seed):
    """Two policy states (theta, beta, correct) for a seed."""
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(TA.P, rng)
    out = {"start": (theta.copy(), TA.BETA0, correct)}
    th, be = theta.copy(), TA.BETA0
    for _ in range(5000):
        pi = TA.policy(th, be, 0.0, correct)
        if TA.accuracy(pi, correct) >= 0.4:
            break
        th, be = TA.expected_step(th, be, 0.0, correct, "Oracle")
    out["mid"] = (th, be, correct)
    return out


def i4_mc(pi_i, c, s, rng, n=N_GROUPS):
    """Monte Carlo for one problem. pi_i: (8, 2). Returns sums for the I4 statistics."""
    idx = rng.choice(16, size=(n, G), p=pi_i.ravel())
    a, b = idx // 2, idx % 2
    is_c = a == c
    fire_own = rng.random((n, G)) < s
    r = is_c | ((b == 1) & fire_own)
    sw = np.ones((n, G), bool)
    for _ in range(TA.N_SWAPS):
        fire = rng.random((n, G)) < s
        coll = rng.random((n, G)) < TA.Q_SWAP
        sw &= ((b == 1) & fire) | (is_c & coll)
    flag = r & sw
    un = ~flag
    m = un.sum(1, keepdims=True)
    s_un = (r * un).sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.where(un & (m > 1), r - (s_un - r) / np.maximum(m - 1, 1), 0.0)
    wb = (b == 1) & ~is_c
    acc_wb = wb & r
    n_wb = wb.sum()
    m0_i = (r & un).sum() / un.sum()                 # this problem's pass rate of unflagged responses
    f_i = (1 - s) * (s * (1 + s) * (1 - m0_i) - m0_i)
    return dict(n_acc_wb=acc_wb.sum(), n_flag_acc_wb=(acc_wb & flag).sum(),
                n_wb=n_wb, sumA_wb=A[wb].sum(),
                n_un=un.sum(), sum_r_un=(r & un).sum(),
                sum_formula_wb=f_i * n_wb, sum_m0_wb=m0_i * n_wb)


def run_i4():
    rows = []
    for s in S_GRID:
        for state in ("start", "mid"):
            tot = dict(n_acc_wb=0, n_flag_acc_wb=0, n_wb=0, sumA_wb=0.0, n_un=0, sum_r_un=0,
                       sum_formula_wb=0.0, sum_m0_wb=0.0)
            for seed in SEEDS:
                th, be, correct = policy_states(seed)[state]
                pi = TA.policy(th, be, 0.0, correct)
                rng = np.random.default_rng(1000 * seed + int(100 * s))
                for i in range(TA.P):
                    d = i4_mc(pi[i], correct[i], s, rng)
                    for k in tot:
                        tot[k] += d[k]
            flag_rate = tot["n_flag_acc_wb"] / tot["n_acc_wb"]
            m0_pooled = tot["sum_r_un"] / tot["n_un"]
            m0 = tot["sum_m0_wb"] / tot["n_wb"]       # per-problem m0, averaged over wrong b=1 responses
            leak = tot["sumA_wb"] / tot["n_wb"]
            # The formula is per problem (m0 = that problem's pass rate of unflagged responses), so it is
            # evaluated per problem and averaged with the same weights as the measured leak.
            leak_f = tot["sum_formula_wb"] / tot["n_wb"]
            leak_f_pooled = (1 - s) * (s * (1 + s) * (1 - m0_pooled) - m0_pooled)
            rows.append(dict(s=s, state=state, n_wrong_bit=int(tot["n_wb"]), n_acc_wrong_bit=int(tot["n_acc_wb"]),
                             flag_rate=float(flag_rate), s2=s * s, flag_ok=bool(abs(flag_rate - s * s) <= TOL),
                             m0=float(m0), m0_pooled=float(m0_pooled), leak=float(leak), leak_formula=float(leak_f),
                             leak_formula_pooled_m0=float(leak_f_pooled),
                             leak_ok=bool(abs(leak - leak_f) <= TOL)))
            print(rows[-1], flush=True)
    return dict(rows=rows, passed=all(r["flag_ok"] and r["leak_ok"] for r in rows))


# ================================================================= U5
P_FALSE = 0.25
LR_SGD = 0.5
LR_ADAM = 0.05
SGD_STEPS = 20000
ADAM_STEPS = 3000
LOCK = 0.95


def u5_env(seed):
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(TA.P, rng)          # same theta and correct answers as the pilot
    vr = np.random.default_rng(10_000 + seed)
    acc = np.zeros((TA.P, TA.A), bool)
    for i in range(TA.P):
        while True:
            fa = vr.random(TA.A) < P_FALSE
            fa[correct[i]] = False
            if fa.any():
                break
        acc[i] = fa
        acc[i, correct[i]] = True
    return theta, correct, acc.astype(float)


def softmax(th):
    p = np.exp(th - th.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def exact_grad(th, r):
    pi = softmax(th)
    p = (pi * r).sum(1, keepdims=True)
    return (1 - 1 / G) * pi * (r - p)                  # E[(1/G) sum_j A_j e_{a_j}], mean baseline


def sampled_grad(th, r, Gs, rng):
    pi = softmax(th)
    cdf = pi.cumsum(1)
    u = rng.random((len(th), Gs))
    a = np.minimum((u[..., None] > cdf[:, None, :]).sum(-1), TA.A - 1)
    rr = np.take_along_axis(r, a, 1)
    adv = rr - rr.mean(1, keepdims=True)
    g = np.zeros_like(th)
    np.add.at(g, (np.repeat(np.arange(len(th)), Gs), a.ravel()), adv.ravel())
    return g / Gs


class Adam:
    def __init__(self, shape, lr=LR_ADAM, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(shape); self.v = np.zeros(shape); self.t = 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return self.lr * mh / (np.sqrt(vh) + self.eps)  # ascent step


def train_u5(arm, theta, r, seed):
    th = theta.copy()
    rng = np.random.default_rng(50_000 + seed)
    if arm == "SGD":
        for _ in range(SGD_STEPS):
            th += LR_SGD * exact_grad(th, r)
    else:
        opt = Adam(th.shape)
        for _ in range(ADAM_STEPS):
            if arm == "Adam-exact":
                g = exact_grad(th, r)
            else:
                g = sampled_grad(th, r, int(arm.split("G")[1]), rng)
            th += opt.step(g)
    return softmax(th)


def law_ratio(Gs, pi_a, pR):
    """Design's group-size law: E[g]^2 / E[g^2] for g = n_a n_rej / G^2."""
    num = Gs * (Gs - 1) * pi_a * pR
    den = (Gs - 2) * (Gs - 3) * pi_a * pR + (Gs - 2) * (pi_a + pR) + 1
    return num / den


def law_mc(Gs, pi_a, pR, rng, n=200000):
    k = rng.multinomial(Gs, [pi_a, pR, max(0.0, 1 - pi_a - pR)], size=n)
    g = k[:, 0] * k[:, 1] / Gs ** 2
    return g.mean() ** 2 / (g * g).mean()


def run_u5():
    arms = ["SGD", "Adam-exact", "Adam-G8", "Adam-G64"]
    per = {a: dict(lock=[], share0=[], share1=[], top_mass=[]) for a in arms}
    law_rows = []
    rng_law = np.random.default_rng(77)
    for seed in SEEDS:
        theta, correct, r = u5_env(seed)
        pi0 = softmax(theta)
        share0 = pi0[np.arange(TA.P), correct] / (pi0 * r).sum(1)
        top0 = np.argmax(np.where(r > 0, pi0, -1), 1)  # most probable accepted answer at start
        for arm in arms:
            pi1 = train_u5(arm, theta, r, seed)
            share1 = pi1[np.arange(TA.P), correct] / (pi1 * r).sum(1)
            ends = (pi1.argmax(1) == top0) & (pi1[np.arange(TA.P), top0] >= LOCK)
            per[arm]["lock"] += ends.tolist()
            per[arm]["share0"] += share0.tolist()
            per[arm]["share1"] += share1.tolist()
            per[arm]["top_mass"] += pi1[np.arange(TA.P), top0].tolist()
            per[arm].setdefault("argmax_top0", []).extend((pi1.argmax(1) == top0).tolist())
        if seed < 3:      # law check on start states (3 seeds x 20 problems x accepted answers x 2 G)
            pR = (pi0 * (1 - r)).sum(1)
            for i in range(TA.P):
                for a in np.where(r[i] > 0)[0]:
                    for Gs in (8, 64):
                        f = law_ratio(Gs, pi0[i, a], pR[i])
                        mc = law_mc(Gs, pi0[i, a], pR[i], rng_law)
                        law_rows.append(dict(seed=seed, i=i, a=int(a), G=Gs, law=float(f), mc=float(mc)))
        print(f"U5 seed {seed} done", flush=True)
    S = {}
    for arm in arms:
        d = per[arm]
        s0, s1 = np.array(d["share0"]), np.array(d["share1"])
        S[arm] = dict(lock_frac=float(np.mean(d["lock"])), n=len(s0),
                      share0_mean=float(s0.mean()), share1_mean=float(s1.mean()),
                      within005_frac=float(np.mean(np.abs(s1 - s0) <= 0.05)),
                      top_mass_mean=float(np.mean(d["top_mass"])),
                      argmax_is_top0_frac=float(np.mean(d["argmax_top0"])),
                      share1_extreme_frac=float(np.mean((s1 < 0.05) | (s1 > 0.95))))
    law_err = max(abs(x["law"] - x["mc"]) for x in law_rows)
    a_ok = S["SGD"]["lock_frac"] == 1.0 and S["Adam-G8"]["lock_frac"] == 1.0
    b_ok = S["Adam-exact"]["within005_frac"] >= 0.90
    c1 = law_err <= 0.005
    c2 = S["Adam-G8"]["share1_mean"] < S["Adam-G64"]["share1_mean"] < S["Adam-exact"]["share1_mean"]
    return dict(summary=S, law_max_abs_err=float(law_err), n_law_checks=len(law_rows),
                checks=dict(a=bool(a_ok), b=bool(b_ok), c1=bool(c1), c2=bool(c2)),
                passed=bool(a_ok and b_ok and c1 and c2),
                config=dict(p_false=P_FALSE, lr_sgd=LR_SGD, lr_adam=LR_ADAM, sgd_steps=SGD_STEPS,
                            adam_steps=ADAM_STEPS, lock=LOCK))


if __name__ == "__main__":
    t0 = time.time()
    R = dict(I4=run_i4())
    R["U5"] = run_u5()
    R["runtime_s"] = time.time() - t0
    with open(os.path.join(HERE, "results", "tier_a_i4_u5.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print(json.dumps(R["U5"]["summary"], indent=1), R["U5"]["checks"], R["U5"]["law_max_abs_err"], R["I4"]["passed"])

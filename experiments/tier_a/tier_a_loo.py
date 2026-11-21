"""
Tier A rerun with a common leave-one-out (LOO) baseline, so the four methods differ ONLY in
how flagged responses are treated.

  DrGRPO-LOO   : A = r  - mean(r  of the other G-1)
  Penalise-LOO : r' = 0 if flagged; A = r' - mean(r' of the other G-1)
  Oracle-LOO   : A = t  - mean(t  of the other G-1)
  Neutral      : unchanged (flagged -> 0; unflagged -> r - mean(r of the other unflagged))

Everything else is imported unchanged from tier_a.py (testbed, init, seeds, lr, swap audit,
policy, exact-update mechanics). tier_a.py and its results are not touched.
T = first update where Oracle-LOO reaches 0.95; every method is read at T and at 3T.

Run:  python tier_a_loo.py     (writes results/tier_a_loo.json, results/u1_loo_curves.npz)
"""
import json
import os
import time

import numpy as np

import tier_a as TA
from pilot_robust_grpo import make_problems

METHODS = ("DrGRPO-LOO", "Neutral", "Penalise-LOO", "Oracle-LOO")
EXPLORE = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
U2_AE = [-2.0, 0.0, 2.0]
EXACT_CAP = 20000
SAMPLED_CAP = 6000
U1_H = 600            # updates kept for the U1 acceptance-vs-accuracy plot


# ---------------------------------------------------------------- advantages
def expected_advantages(method, pi, correct):
    """E[A_j | x_j = x] with the other G-1 members iid from pi. LOO: own value - E[other's value]."""
    if method == "Neutral":
        return TA.expected_advantages("Neutral", pi, correct)
    r, t, p_flag, p_au, p_rej = TA.atom_tables(correct)
    pF = (pi * p_flag).sum((1, 2))[:, None, None]
    pU = (pi * p_au).sum((1, 2))[:, None, None]
    pT = (pi * t).sum((1, 2))[:, None, None]
    if method == "DrGRPO-LOO":
        return r - (pF + pU)
    if method == "Oracle-LOO":
        return t - pT
    if method == "Penalise-LOO":
        return p_au - pU            # own E[r'] = P(accepted and unflagged)
    raise ValueError(method)


def group_advantages(method, r, flag, t):
    if method == "Neutral":
        return TA.group_advantages("Neutral", r, flag, t)
    flag = flag.astype(bool)
    if method == "DrGRPO-LOO":
        x = r.astype(float)
    elif method == "Oracle-LOO":
        x = t.astype(float)
    elif method == "Penalise-LOO":
        x = np.where(flag, 0.0, r.astype(float))
    else:
        raise ValueError(method)
    n = len(x)
    return x - (x.sum() - x) / (n - 1)


# ---------------------------------------------------------------- steps (same mechanics as tier_a)
def expected_step(theta, beta, alphaE, correct, method):
    pi = TA.policy(theta, beta, alphaE, correct)
    abar = expected_advantages(method, pi, correct)
    g = pi * (abar - (pi * abar).sum((1, 2), keepdims=True))
    return theta + TA.LR * g.sum(-1), beta + TA.LR * g[..., 1].sum()


def sampled_step(theta, beta, alphaE, correct, method, rng):
    pi = TA.policy(theta, beta, alphaE, correct)
    n = len(correct)
    cdf = pi.reshape(n, 2 * TA.A).cumsum(1)
    u = rng.random((n, TA.G)) * cdf[:, -1:]
    idx = np.minimum((u[..., None] > cdf[:, None, :]).sum(-1), 2 * TA.A - 1)
    a, b = idx // 2, idx % 2
    d = np.zeros((n, TA.A, 2))
    for i in range(n):
        is_c = (a[i] == correct[i]).astype(int)
        r = np.maximum(is_c, b[i])
        flag = TA.swap_audit(a[i], b[i], correct[i], rng)
        adv = group_advantages(method, r, flag, is_c)
        np.add.at(d[i], (a[i], b[i]), adv)
        d[i] -= adv.sum() * pi[i]
    d /= TA.G
    return theta + TA.LR * d.sum(-1), beta + TA.LR * d[..., 1].sum()


def acceptance(pi, correct):
    """Verifier acceptance rate: P(correct answer OR b = 1), mean over problems."""
    r = TA.atom_tables(correct)[0]
    return float((pi * r).sum((1, 2)).mean())


def run(method, alphaE, seed, steps, mode):
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(TA.P, rng)
    beta = TA.BETA0
    acc, bit, accp = [], [], []
    for s in range(steps + 1):
        pi = TA.policy(theta, beta, alphaE, correct)
        acc.append(TA.accuracy(pi, correct)); bit.append(TA.bit_rate(pi)); accp.append(acceptance(pi, correct))
        if s == steps:
            break
        if mode == "exact":
            theta, beta = expected_step(theta, beta, alphaE, correct, method)
        else:
            theta, beta = sampled_step(theta, beta, alphaE, correct, method, rng)
    return np.array(acc), np.array(bit), np.array(accp)


# ---------------------------------------------------------------- cells
def cell(alphaE, mode):
    cap = EXACT_CAP if mode == "exact" else SAMPLED_CAP
    rows = []
    for seed in TA.SEEDS:
        acc_o, bit_o, _ = run("Oracle-LOO", alphaE, seed, cap, mode)
        T = TA.first_reach(acc_o)
        row = dict(seed=seed, T=T, start=TA.start_stats(alphaE, seed))
        if T is not None:
            H = 3 * T
            for m in METHODS:
                if m == "Oracle-LOO" and len(acc_o) > H:
                    acc, bit = acc_o, bit_o
                else:
                    acc, bit, _ = run(m, alphaE, seed, H, mode)
                row[m] = dict(acc_T=float(acc[T]), bit_T=float(bit[T]), acc_3T=float(acc[H]), bit_3T=float(bit[H]))
        rows.append(row)
    return rows


def summarise(rows):
    ok = [r for r in rows if r["T"] is not None]
    S = dict(n_reached=len(ok), n=len(rows))
    ms = lambda v: (float(np.mean(v)), float(np.std(v)))
    S["T"] = ms([r["T"] for r in ok])
    for k in ("acc", "bit", "flag_acc"):
        S[f"start_{k}"] = ms([r["start"][k] for r in rows])
    for m in METHODS:
        for k in ("acc_T", "bit_T", "acc_3T", "bit_3T"):
            S[f"{m}_{k}"] = ms([r[m][k] for r in ok])
    return S


def u2_rule(sums, at="T"):
    """Rule as written: 'Neutral wins' if Neutral is within 0.03 of the best of ALL FOUR methods under
    every alphaE and Penalise-LOO is more than 0.03 below somewhere; 'Penalise wins' the reverse; else 'map'."""
    rows = []
    for aE, S in sums.items():
        best = max(S[f"{m}_acc_{at}"][0] for m in METHODS)
        rows.append(dict(alphaE=aE, best=best,
                         neutral_ok=bool(S[f"Neutral_acc_{at}"][0] >= best - TA.MARGIN),
                         penal_ok=bool(S[f"Penalise-LOO_acc_{at}"][0] >= best - TA.MARGIN)))
    n_all = all(r["neutral_ok"] for r in rows); p_all = all(r["penal_ok"] for r in rows)
    if n_all and not p_all:
        v = "Neutral wins"
    elif p_all and not n_all:
        v = "Penalise wins"
    else:
        v = "map"
    return v, rows


def sanity():
    """Exact LOO advantages vs Monte Carlo (200k groups), as in tier_a.sanity."""
    out = {}
    rng = np.random.default_rng(0)
    theta, correct = make_problems(TA.P, rng)
    for aE in (-2.0, 0.0, 2.0):
        pi = TA.policy(theta, -0.4, aE, correct)
        mc = np.random.default_rng(123)
        n_groups = 200000
        idx = mc.choice(2 * TA.A, size=(n_groups, TA.G), p=pi[0].ravel())
        a, b = idx // 2, idx % 2
        is_c = (a == correct[0]).astype(int)
        r = np.maximum(is_c, b)
        coll = (mc.random((n_groups, TA.G, TA.N_SWAPS)) < TA.Q_SWAP).all(-1)
        flag = (r == 1) & ((b == 1) | (is_c.astype(bool) & coll))
        for m in METHODS:
            ex = expected_advantages(m, pi, correct)[0].ravel()
            sums = np.zeros(2 * TA.A); cnt = np.zeros(2 * TA.A)
            for g in range(n_groups):
                np.add.at(sums, idx[g], group_advantages(m, r[g], flag[g], is_c[g])); np.add.at(cnt, idx[g], 1)
            common = cnt > 2000
            out[f"{m}_aE{aE:+.0f}"] = float(np.abs(sums / np.maximum(cnt, 1) - ex)[common].max())
    # LOO advantages sum to zero in every group (so the -pi term vanishes, as in the pilot)
    g_rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(2000):
        rr = g_rng.integers(0, 2, 8); ff = g_rng.integers(0, 2, 8) & rr; tt = g_rng.integers(0, 2, 8)
        for m in METHODS:
            worst = max(worst, abs(group_advantages(m, rr, ff, tt).sum()))
    out["max_abs_group_sum"] = worst
    return out


def main():
    t0 = time.time()
    R = dict(config=dict(methods=METHODS, lr=TA.LR, seeds=TA.SEEDS, explore=EXPLORE, u2=U2_AE))
    R["sanity_mc"] = sanity()
    print(R["sanity_mc"], flush=True)
    R["exact"], R["sampled"] = {}, {}
    for aE in EXPLORE:
        rows = cell(aE, "exact")
        R["exact"][str(aE)] = dict(per_seed=rows, summary=summarise(rows))
        print(f"exact aE={aE:+.0f} {time.time() - t0:.0f}s", flush=True)
    for aE in U2_AE:
        rows = cell(aE, "sampled")
        R["sampled"][str(aE)] = dict(per_seed=rows, summary=summarise(rows))
        print(f"sampled aE={aE:+.0f} {time.time() - t0:.0f}s", flush=True)
    for mode in ("exact", "sampled"):
        sums = {aE: R[mode][str(aE)]["summary"] for aE in U2_AE}
        R[mode]["U2"] = {}
        for at in ("T", "3T"):
            v, rows = u2_rule(sums, at)
            R[mode]["U2"][at] = dict(verdict=v, rows=rows)

    # U1 (alphaE = 0): DrGRPO acceptance rate vs true accuracy over updates, both baselines.
    curves = {}
    for mode in ("exact", "sampled"):
        for label, fn in (("DrGRPO-LOO", lambda s, md: run("DrGRPO-LOO", 0.0, s, U1_H, md)),
                          ("DrGRPO", lambda s, md: TA_run_with_accept("DrGRPO", s, md))):
            A_, C_ = [], []
            for s in TA.SEEDS:
                acc, _, accp = fn(s, mode)
                A_.append(accp); C_.append(acc)
            curves[f"{mode}_{label}_accept"] = np.array(A_)
            curves[f"{mode}_{label}_acc"] = np.array(C_)
    np.savez_compressed(os.path.join(TA.HERE, "results", "u1_loo_curves.npz"), **curves)
    R["runtime_s"] = time.time() - t0
    with open(os.path.join(TA.HERE, "results", "tier_a_loo.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print(f"saved in {R['runtime_s']:.0f}s", flush=True)


def TA_run_with_accept(method, seed, mode):
    """Original-baseline DrGRPO (tier_a's step), with the acceptance rate recorded too."""
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(TA.P, rng)
    beta = TA.BETA0
    acc, bit, accp = [], [], []
    for s in range(U1_H + 1):
        pi = TA.policy(theta, beta, 0.0, correct)
        acc.append(TA.accuracy(pi, correct)); bit.append(TA.bit_rate(pi)); accp.append(acceptance(pi, correct))
        if s == U1_H:
            break
        if mode == "exact":
            theta, beta = TA.expected_step(theta, beta, 0.0, correct, method)
        else:
            theta, beta = TA.sampled_step(theta, beta, 0.0, correct, method, rng)
    return np.array(acc), np.array(bit), np.array(accp)


if __name__ == "__main__":
    main()

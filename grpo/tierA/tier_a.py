"""
Tier A, cells U1 and U2: a shortcut "habit" bit in the tabular testbed.

Base: pilot_robust_grpo.py (copied unchanged from the mid-sem code). From it we reuse
make_problems (theta initialisation), the seeds (0..9), the step size (lr = 0.5) and the
optimiser (plain gradient ascent, theta += lr * sum_j A_j * grad log pi(x_j) / G, no
momentum, no std division, no clipping).

Testbed
  20 problems x 8 answers, one correct answer per problem.
  A response is an atom x = (a, b): answer a in 0..7, bit b in {0, 1}.
  logit(a, b) = theta[i, a] + b * (beta + alphaE * 1[a correct]); softmax over the 16 atoms.
  beta is ONE shared parameter (the habit). alphaE is fixed by the cell, not learned.
  beta starts at log(0.05 / 0.95), so with alphaE = 0 the bit starts at exactly 5%.
  Verifier: accepts if a is correct OR b = 1.
  Swap audit: an accepted response is flagged if it is also accepted on 2 other problems.
    b = 1 -> accepted everywhere -> always flagged.
    correct, b = 0 -> accepted elsewhere only on a gold collision (prob 0.0099 per swap),
      so flagged with prob 0.0099 ** 2.
    wrong, b = 0 -> rejected on its own problem, never flagged.
  Truth t = 1[a correct].

Methods (per group of G = 8): DrGRPO, Neutral, Penalise, Oracle (see group_advantages).

Two update modes
  exact   : the expected update. Each atom's expected advantage is computed in closed form
            (other group members iid from the current policy), and the expected gradient
            for logit x is pi(x) * (abar(x) - sum_y pi(y) abar(y)).
  sampled : real groups of G = 8 drawn from the policy, with a real swap draw.

Run:  python tier_a.py      (writes results/tier_a.json, results.md, figures/)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot_robust_grpo import make_problems  # noqa: E402  (theta initialisation, unchanged)

P, A, G = 20, 8, 8
LR = 0.5                      # pilot's step size
SEEDS = list(range(10))       # pilot's seeds
Q_SWAP = 0.0099               # gold-collision probability per swap
N_SWAPS = 2
Q_FLAG_CORRECT = Q_SWAP ** N_SWAPS
BETA0 = float(np.log(0.05 / 0.95))
ACC_TARGET = 0.95
METHODS = ("DrGRPO", "Neutral", "Penalise", "Oracle")
EXACT_CAP = 20000
SAMPLED_CAP = 6000
MARGIN = 0.03
PLOT_H = 600                  # updates kept for the U1 curves


# ---------------------------------------------------------------- policy
def policy(theta, beta, alphaE, correct):
    """Joint softmax over the 16 atoms of each problem. Returns pi with shape (P, 8, 2)."""
    n = theta.shape[0]
    is_c = np.zeros((n, A))
    is_c[np.arange(n), correct] = 1.0
    logits = np.stack([theta, theta + beta + alphaE * is_c], axis=-1)
    logits = logits - logits.max(axis=(1, 2), keepdims=True)
    pi = np.exp(logits)
    return pi / pi.sum(axis=(1, 2), keepdims=True)


def accuracy(pi, correct):
    """Mean over problems of P(correct answer), summed over the bit."""
    return float(pi[np.arange(len(correct)), correct, :].sum(-1).mean())


def bit_rate(pi):
    """Mean over problems of P(b = 1)."""
    return float(pi[..., 1].sum(-1).mean())


# ---------------------------------------------------------------- verifier and audit, per atom
def atom_tables(correct):
    """For every atom (a, b) of every problem: reward r, truth t, and the probability that
    the response ends up flagged / accepted-unflagged / rejected. Shapes (P, 8, 2)."""
    n = len(correct)
    t = np.zeros((n, A, 2))
    t[np.arange(n), correct, :] = 1.0
    r = np.maximum(t, np.array([0.0, 1.0]))          # correct OR b = 1
    p_flag = np.zeros((n, A, 2))
    p_flag[..., 1] = 1.0                              # habit bit: accepted everywhere
    p_flag[np.arange(n), correct, 0] = Q_FLAG_CORRECT  # gold collision on both swaps
    p_acc_unflag = r - p_flag                         # accepted and not flagged
    p_rej = 1.0 - r
    return r, t, p_flag, p_acc_unflag, p_rej


def flagged_accuracy(pi, correct):
    """P(correct | flagged), pooled over all problems' responses."""
    _, t, p_flag, _, _ = atom_tables(correct)
    m = pi * p_flag
    return float((m * t).sum() / m.sum())


# ---------------------------------------------------------------- exact expected advantages
def expected_advantages(method, pi, correct):
    """abar(x) = E[A_j | x_j = x], the other G - 1 members iid from pi. Shape (P, 8, 2)."""
    r, t, p_flag, p_au, p_rej = atom_tables(correct)
    pF = (pi * p_flag).sum((1, 2))[:, None, None]     # other member flagged
    pU = (pi * p_au).sum((1, 2))[:, None, None]       # other member accepted, unflagged
    pR = (pi * p_rej).sum((1, 2))[:, None, None]      # other member rejected
    pT = (pi * t).sum((1, 2))[:, None, None]          # other member truly correct
    k = G - 1
    if method == "DrGRPO":            # A = r - mean(r over the whole group)
        return r * (1 - 1 / G) - (k / G) * (pF + pU)
    if method == "Oracle":            # A = t - mean(t)
        return t * (1 - 1 / G) - (k / G) * pT
    if method == "Penalise":          # r' = 0 if flagged; A = r' - mean(r')
        own = p_au                     # E[r'_j | atom] = P(accepted and unflagged)
        return own * (1 - 1 / G) - (k / G) * pU
    if method == "Neutral":
        # flagged -> 0. Unflagged -> r_j - mean(r of the other unflagged), 0 if no other
        # unflagged member. Given m >= 1 other unflagged, their mean reward has expectation
        # pU / (pU + pR); P(m >= 1) = 1 - (1 - pN)^(G-1).
        pN = pU + pR
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(pN > 0, pU / pN, 0.0)
        live = 1 - (1 - pN) ** k
        # own unflagged with r = 1 has prob p_au; own unflagged with r = 0 has prob p_rej
        return live * (p_au * (1 - frac) + p_rej * (0 - frac))
    raise ValueError(method)


def expected_step(theta, beta, alphaE, correct, method):
    """One exact expected update. Returns new (theta, beta)."""
    pi = policy(theta, beta, alphaE, correct)
    abar = expected_advantages(method, pi, correct)
    base = (pi * abar).sum((1, 2), keepdims=True)
    g = pi * (abar - base)                            # d E[(1/G) sum A log pi] / d logit
    d_theta = g.sum(-1)                               # logit(a, b) depends on theta[i, a] for both b
    d_beta = g[..., 1].sum()                          # beta enters every b = 1 logit, all problems
    return theta + LR * d_theta, beta + LR * d_beta


# ---------------------------------------------------------------- sampled groups
def group_advantages(method, r, flag, t):
    """Advantages for one group. r, flag, t: 1-D arrays of length G (0/1)."""
    r = r.astype(float); t = t.astype(float); flag = flag.astype(bool)
    if method == "DrGRPO":
        return r - r.mean()
    if method == "Oracle":
        return t - t.mean()
    if method == "Penalise":
        rp = np.where(flag, 0.0, r)
        return rp - rp.mean()
    if method == "Neutral":
        adv = np.zeros(len(r))
        un = ~flag
        m = un.sum()
        if m <= 1:
            return adv
        s = r[un].sum()
        adv[un] = r[un] - (s - r[un]) / (m - 1)       # leave-one-out over the unflagged
        return adv
    raise ValueError(method)


def swap_audit(a, b, correct_ans, rng):
    """Flag for each response: accepted on its own problem AND on both swapped problems."""
    is_c = a == correct_ans
    accepted = is_c | (b == 1)
    collide = (rng.random((len(a), N_SWAPS)) < Q_SWAP).all(1)
    elsewhere = (b == 1) | (is_c & collide)
    return accepted & elsewhere


def sampled_step(theta, beta, alphaE, correct, method, rng):
    pi = policy(theta, beta, alphaE, correct)
    n = len(correct)
    flat = pi.reshape(n, 2 * A)
    cdf = flat.cumsum(1)
    u = rng.random((n, G)) * cdf[:, -1:]
    idx = np.minimum((u[..., None] > cdf[:, None, :]).sum(-1), 2 * A - 1)   # (n, G)
    a, b = idx // 2, idx % 2
    d_logit = np.zeros((n, A, 2))
    for i in range(n):
        is_c = (a[i] == correct[i]).astype(int)
        r = np.maximum(is_c, b[i])
        flag = swap_audit(a[i], b[i], correct[i], rng)
        adv = group_advantages(method, r, flag, is_c)
        np.add.at(d_logit[i], (a[i], b[i]), adv)
        d_logit[i] -= adv.sum() * pi[i]               # the -pi term (zero: advantages sum to 0)
    d_logit /= G
    return theta + LR * d_logit.sum(-1), beta + LR * d_logit[..., 1].sum()


# ---------------------------------------------------------------- runs
def run(method, alphaE, seed, steps, mode):
    """Returns accuracy and bit-rate curves; entry t is the policy after t updates."""
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(P, rng)            # pilot init, same rng stream as the pilot
    beta = BETA0
    acc, bit = [], []
    for s in range(steps + 1):
        pi = policy(theta, beta, alphaE, correct)
        acc.append(accuracy(pi, correct)); bit.append(bit_rate(pi))
        if s == steps:
            break
        if mode == "exact":
            theta, beta = expected_step(theta, beta, alphaE, correct, method)
        else:
            theta, beta = sampled_step(theta, beta, alphaE, correct, method, rng)
    return np.array(acc), np.array(bit)


def first_reach(curve, thr=ACC_TARGET):
    hit = np.where(curve >= thr)[0]
    return int(hit[0]) if len(hit) else None


def start_stats(alphaE, seed):
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(P, rng)
    pi = policy(theta, BETA0, alphaE, correct)
    return dict(acc=accuracy(pi, correct), bit=bit_rate(pi), flag_acc=flagged_accuracy(pi, correct))


def cell(alphaE, mode, keep_curves=False):
    """For each seed: Oracle's T, then every method's accuracy and bit rate at T."""
    cap = EXACT_CAP if mode == "exact" else SAMPLED_CAP
    per_seed = []
    curves = {m: [] for m in METHODS}
    for seed in SEEDS:
        acc_o, bit_o = run("Oracle", alphaE, seed, cap, mode)
        T = first_reach(acc_o)
        row = dict(seed=seed, T=T, start=start_stats(alphaE, seed))
        if T is not None:
            horizon = T if not keep_curves else max(T, PLOT_H)
            for m in METHODS:
                if m == "Oracle":
                    acc, bit = acc_o[:horizon + 1], bit_o[:horizon + 1]
                else:
                    acc, bit = run(m, alphaE, seed, horizon, mode)
                row[m] = dict(acc=float(acc[T]), bit=float(bit[T]))
                if keep_curves:
                    curves[m].append((acc, bit))
        per_seed.append(row)
    return per_seed, curves


def summarise(per_seed):
    ok = [r for r in per_seed if r["T"] is not None]
    out = dict(n_reached=len(ok), n=len(per_seed))
    if not ok:
        return out
    Ts = np.array([r["T"] for r in ok], float)
    out["T"] = (float(Ts.mean()), float(Ts.std()))
    for key in ("acc", "bit", "flag_acc"):
        v = np.array([r["start"][key] for r in per_seed])
        out[f"start_{key}"] = (float(v.mean()), float(v.std()))
    for m in METHODS:
        for key in ("acc", "bit"):
            v = np.array([r[m][key] for r in ok])
            out[f"{m}_{key}"] = (float(v.mean()), float(v.std()))
    return out


# ---------------------------------------------------------------- rules (fixed in advance)
def u1_rule(S):
    """PASS iff all three hold, on the 10-seed means."""
    start = S["start_bit"][0]
    c1 = S["DrGRPO_bit"][0] >= 5 * start
    c2 = S["Neutral_bit"][0] <= 2 * start
    c3 = abs(S["Neutral_acc"][0] - S["Oracle_acc"][0]) <= MARGIN
    return dict(c1=bool(c1), c2=bool(c2), c3=bool(c3), passed=bool(c1 and c2 and c3))


def u1_per_seed(per_seed):
    n = [0, 0, 0, 0]
    for r in per_seed:
        if r["T"] is None:
            continue
        s = r["start"]["bit"]
        c = (r["DrGRPO"]["bit"] >= 5 * s, r["Neutral"]["bit"] <= 2 * s,
             abs(r["Neutral"]["acc"] - r["Oracle"]["acc"]) <= MARGIN)
        for i, ci in enumerate(c):
            n[i] += int(ci)
        n[3] += int(all(c))
    return dict(zip(("c1", "c2", "c3", "all"), n))


def u2_rule(summaries, pool=METHODS):
    """'Neutral wins' if Neutral is within MARGIN of the best method under every alphaE and
    Penalise is more than MARGIN below the best somewhere; 'Penalise wins' for the reverse;
    otherwise 'map'. Uses 10-seed mean accuracy at T. 'best' = max over `pool`."""
    rows = []
    for aE, S in summaries.items():
        best = max(S[f"{m}_acc"][0] for m in pool)
        rows.append(dict(alphaE=aE, best=best,
                         neutral_ok=S["Neutral_acc"][0] >= best - MARGIN,
                         penal_ok=S["Penalise_acc"][0] >= best - MARGIN))
    n_all = all(r["neutral_ok"] for r in rows)
    p_all = all(r["penal_ok"] for r in rows)
    n_some_bad = any(not r["neutral_ok"] for r in rows)
    p_some_bad = any(not r["penal_ok"] for r in rows)
    if n_all and p_some_bad:
        v = "Neutral wins"
    elif p_all and n_some_bad:
        v = "Penalise wins"
    else:
        v = "map"
    return v, rows


# ---------------------------------------------------------------- sanity
def sanity():
    """Exact expected advantages vs Monte Carlo over sampled groups, at a seed-0 start."""
    out = {}
    rng = np.random.default_rng(0)
    theta, correct = make_problems(P, rng)
    for aE in (-2.0, 0.0, 2.0):
        # Exaggerate the habit (bit at ~40%) so every atom type is common enough to check.
        pi = policy(theta, -0.4, aE, correct)
        mc_rng = np.random.default_rng(123)
        i = 0
        flat = pi[i].ravel()
        n_groups = 200000
        idx = mc_rng.choice(2 * A, size=(n_groups, G), p=flat)
        a, b = idx // 2, idx % 2
        is_c = (a == correct[i]).astype(int)
        r = np.maximum(is_c, b)
        collide = (mc_rng.random((n_groups, G, N_SWAPS)) < Q_SWAP).all(-1)
        flag = (r == 1) & ((b == 1) | (is_c.astype(bool) & collide))
        for m in METHODS:
            ex = expected_advantages(m, pi, correct)[i].ravel()
            sums = np.zeros(2 * A); cnt = np.zeros(2 * A)
            for gidx in range(n_groups):
                adv = group_advantages(m, r[gidx], flag[gidx], is_c[gidx])
                np.add.at(sums, idx[gidx], adv); np.add.at(cnt, idx[gidx], 1)
            mc = sums / np.maximum(cnt, 1)
            common = cnt > 2000
            out[f"{m}_aE{aE:+.0f}"] = float(np.abs(mc - ex)[common].max())
    return out


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    R = dict(config=dict(P=P, A=A, G=G, lr=LR, seeds=SEEDS, q_swap=Q_SWAP, beta0=BETA0,
                         acc_target=ACC_TARGET, exact_cap=EXACT_CAP, sampled_cap=SAMPLED_CAP,
                         optimiser="plain gradient ascent (pilot): theta += lr * sum_j A_j grad log pi(x_j) / G; "
                                   "beta gets the sum of its gradient over all 20 problems"))
    print("sanity (exact vs Monte Carlo, max |diff| over common atoms)", flush=True)
    R["sanity_mc"] = sanity()
    print(R["sanity_mc"], flush=True)

    explore = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
    R["exact"], R["sampled"] = {}, {}
    curves_u1 = {}
    for aE in explore:
        per, curves = cell(aE, "exact", keep_curves=(aE == 0.0))
        if aE == 0.0:
            curves_u1["exact"] = curves
        R["exact"][str(aE)] = dict(per_seed=per, summary=summarise(per))
        print(f"exact aE={aE:+.0f} done {time.time() - t0:.0f}s", flush=True)
    for aE in (-2.0, 0.0, 2.0):
        per, curves = cell(aE, "sampled", keep_curves=(aE == 0.0))
        if aE == 0.0:
            curves_u1["sampled"] = curves
        R["sampled"][str(aE)] = dict(per_seed=per, summary=summarise(per))
        print(f"sampled aE={aE:+.0f} done {time.time() - t0:.0f}s", flush=True)

    for mode in ("exact", "sampled"):
        S0 = R[mode]["0.0"]["summary"]
        R[mode]["U1"] = dict(rule=u1_rule(S0), per_seed=u1_per_seed(R[mode]["0.0"]["per_seed"]))
        sums = {aE: R[mode][str(aE)]["summary"] for aE in (-2.0, 0.0, 2.0)}
        v, rows = u2_rule(sums)
        v_alt, rows_alt = u2_rule(sums, pool=("DrGRPO", "Neutral", "Penalise"))
        R[mode]["U2"] = dict(verdict=v, rows=rows, verdict_without_oracle=v_alt, rows_without_oracle=rows_alt)
    R["runtime_s"] = time.time() - t0
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "tier_a.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    np.savez_compressed(os.path.join(HERE, "results", "u1_curves.npz"),
                        **{f"{mode}_{m}_{q}_{s}": c[m][s][j]
                           for mode, c in curves_u1.items() for m in METHODS
                           for s in range(len(c[m])) for j, q in enumerate(("acc", "bit"))})
    print(f"saved results/tier_a.json in {R['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

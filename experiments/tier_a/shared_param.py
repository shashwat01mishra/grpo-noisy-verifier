"""
Shared-parameter test: does Adam's cancellation of the rich-get-richer drift survive when Adam's coordinates are not
the answer logits? (Threat from arXiv 2611.13218, which sees lr-dependent drift under exact-gradient Adam in a shared
transformer.)

Testbed: U5b's (tier_a_i4_u5.u5_env): seeds 0-9 x 20 problems x 8 answers, the correct answer plus fixed false
accepts (p = 0.25, at least one per problem), FN = 0, reward = verdict, full-mean baseline. Same stop rule as the
step-size sweep: accepted mass >= 0.99 on every problem of the seed, or CAP sampled batches. Mode "step" only
(Adam steps even on all-zero batches, the tabular default).

Parameterisations (all start at exactly the tabular logits theta, so the start-share distribution is identical):
  tabular  logits = theta                                  (control; Adam coordinates = logits)
  embed    logits = E @ Wr^T, E (20 x 8) per prompt, Wr (8 x 8) shared readout; init by SVD of theta
  mlp      logits = tanh(X @ U^T) @ Wr^T, X (20 x 32) fixed random prompt features, U (32 x 32) and Wr (8 x 32)
           trainable and shared by all 20 problems of a seed; U ~ N(0, 1/32), Wr = least-squares fit to theta
Gradients: exact = (1 - 1/G) pi (r - J) per problem (tier_a_i4_u5.exact_grad); sampled = tier_a_i4_u5.sampled_grad
on the same stream default_rng(50_000 + seed). Both are back-propagated to the parameters.
Optimisers: Adam (0.9, 0.999, eps 1e-8), ascent. SGD: theta += lr g, lr matched per parameterisation to Adam's speed
(median batches to the stop at G = 8, sampled; tabular reuses results/mechanism/step3_optim.json's matched lrs).
Learning-rate levels are SPEED levels: tabular Adam lr 0.005 / 0.05 / 0.5 (G = 8 sampled median batches 2174 / 249 / 12);
for embed and mlp the Adam lr is bisected to the same median batches. (Decided after `time` showed that at equal lr the
shared policies stop 7-13x sooner; no slope statistic had been computed. Decision rules below unchanged.)

Statistic: as results/mechanism step 1: OLS slope of (final - start) correct share on start share over the 200
problems, minus the slope of the zero-drift logit-walk null matched on E[(final - start)^2] (mechanism.Null, seed
9001). CIs: percentile bootstrap over the 10 seeds (whole seeds resampled, B = 10000), because within a seed the
shared parameterisations couple the 20 problems; tabular is also reported with mechanism's two-stage bootstrap.

DECISION RULES (fixed before any run of this script):
  Q1 exact Adam cancels in parameterisation X  iff at all 3 lrs the observed slope CI contains 0 and |slope| < 0.05.
     Does NOT cancel iff the slope CI excludes 0 at >= 2 of 3 lrs. Otherwise: mixed.
  Q2 sampled-Adam excess falls with G in X  iff diff(G=4) > diff(G=8) > diff(G=16) at all 3 lrs (P1's rule).
  Reference: sampled SGD diff CI > 0 is expected in every cell of every parameterisation.

Usage (repo root):  experiments/l1/.venv/bin/python -I experiments/tier_a/shared_param.py check|time|run
Outputs: notes/shared_param_test.json (and the tables printed for notes/shared_param_test.md).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mechanism as M                 # noqa: E402  (Null, cell_stats, ci, boot_weights, envs, correct_share)
import tier_a_i4_u5 as U              # noqa: E402

ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(ROOT, "notes", "shared_param_test.json")
P, A = U.TA.P, U.TA.A
SEEDS = list(range(10))
S = len(SEEDS)
GS = [4, 8, 16]
ADAM_LRS = [0.005, 0.05, 0.5]
TAB_SGD = {0.005: 0.0871815852859533, 0.05: 0.794651348551568, 0.5: 52.023903542615244}   # step3_optim.json
CAP = 20000
MASS = 0.99
B1, B2, EPS = 0.9, 0.999, 1e-8
D_EMB, K_IN, H_MLP = 8, 32, 32
PARAMS = ["tabular", "embed", "mlp"]


# ----------------------------------------------------------------------------- environments and parameterisations
def env_stack():
    th, cor, r = zip(*(U.u5_env(s) for s in SEEDS))
    return np.stack(th).astype(float), np.stack(cor), np.stack(r)        # (S, P, A), (S, P), (S, P, A)


def init_params(kind, theta):
    """Parameters (dict of (S, ...) arrays) and fixed inputs whose logits equal theta."""
    if kind == "tabular":
        return dict(th=theta.copy()), {}
    if kind == "embed":
        E, Wr = [], []
        for s in range(S):
            u, sv, vt = np.linalg.svd(theta[s], full_matrices=False)       # theta = u diag(sv) vt, rank <= 8
            E.append(u * np.sqrt(sv)); Wr.append(vt.T * np.sqrt(sv))
        return dict(E=np.stack(E), Wr=np.stack(Wr)), {}
    if kind == "mlp":
        X, Uw, Wr = [], [], []
        for s, sd in enumerate(SEEDS):
            g = np.random.default_rng(70_000 + sd)
            x = g.standard_normal((P, K_IN))
            u = g.standard_normal((H_MLP, K_IN)) / np.sqrt(K_IN)
            h = np.tanh(x @ u.T)                                            # (P, H), rank P
            w = np.linalg.lstsq(h, theta[s], rcond=None)[0].T              # (A, H)
            X.append(x); Uw.append(u); Wr.append(w)
        return dict(U=np.stack(Uw), Wr=np.stack(Wr)), dict(X=np.stack(X))
    raise ValueError(kind)


def logits(kind, p, fx):
    if kind == "tabular":
        return p["th"]
    if kind == "embed":
        return p["E"] @ np.swapaxes(p["Wr"], 1, 2)
    return np.tanh(fx["X"] @ np.swapaxes(p["U"], 1, 2)) @ np.swapaxes(p["Wr"], 1, 2)


def backprop(kind, p, fx, gL):
    """gL: ascent direction on the logits (S, P, A) -> same on the parameters."""
    if kind == "tabular":
        return dict(th=gL)
    if kind == "embed":
        return dict(E=gL @ p["Wr"], Wr=np.swapaxes(gL, 1, 2) @ p["E"])
    h = np.tanh(fx["X"] @ np.swapaxes(p["U"], 1, 2))                      # (S, P, H)
    dW = np.swapaxes(gL, 1, 2) @ h                                         # (S, A, H)
    dZ = (gL @ p["Wr"]) * (1 - h * h)                                      # (S, P, H)
    return dict(U=np.swapaxes(dZ, 1, 2) @ fx["X"], Wr=dW)                  # (S, H, K)


def softmax(L):
    e = np.exp(L - L.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def share(pi, r, correct):
    return np.take_along_axis(pi, correct[..., None], -1)[..., 0] / (pi * r).sum(-1)


# ----------------------------------------------------------------------------- one cell (all 10 seeds at once)
def run_cell(kind, grad, opt, lr, Gs, env, cap=CAP):
    theta, correct, r = env
    p, fx = init_params(kind, theta)
    L0 = logits(kind, p, fx)
    init_err = float(np.abs(L0 - theta).max())
    s0 = share(softmax(L0), r, correct)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    gens = [np.random.default_rng(50_000 + sd) for sd in SEEDS]
    n = np.zeros(S, int)
    active = np.ones(S, bool)
    nan = False
    while True:
        pi = softmax(logits(kind, p, fx))
        if not np.isfinite(pi).all():
            nan = True
            break
        done = ((pi * r).sum(-1) >= MASS).all(-1) | (n >= cap)
        active &= ~done
        if not active.any():
            break
        if grad == "exact":
            J = (pi * r).sum(-1, keepdims=True)
            gL = (1 - 1 / Gs) * pi * (r - J)
        else:                                                              # = U.sampled_grad, per seed
            gL = np.zeros_like(pi)
            for s in np.flatnonzero(active):
                u = gens[s].random((P, Gs))
                cdf = pi[s].cumsum(1)
                a = np.minimum((u[..., None] > cdf[:, None, :]).sum(-1), A - 1)
                rr = np.take_along_axis(r[s], a, 1)
                adv = rr - rr.mean(1, keepdims=True)
                np.add.at(gL[s], (np.repeat(np.arange(P), Gs), a.ravel()), adv.ravel())
            gL /= Gs
        gL[~active] = 0.0
        gP = backprop(kind, p, fx, gL)
        n[active] += 1
        msk = active.reshape(-1, *([1] * (theta.ndim - 1)))
        if opt == "sgd":
            for k in p:
                p[k] = p[k] + lr * gP[k] * msk
        else:
            # Adam state is per seed; seeds stop at different batches, so keep a per-seed step count
            t = t + active.astype(int) if isinstance(t, np.ndarray) else active.astype(int)
            for k in p:
                g = gP[k]
                mk = msk if g.ndim == 3 else msk
                m[k] = np.where(mk, B1 * m[k] + (1 - B1) * g, m[k])
                v2[k] = np.where(mk, B2 * v2[k] + (1 - B2) * g * g, v2[k])
                tt = np.maximum(t, 1).reshape(-1, 1, 1).astype(float)
                mh = m[k] / (1 - B1 ** tt)
                vh = v2[k] / (1 - B2 ** tt)
                p[k] = p[k] + mk * lr * mh / (np.sqrt(vh) + EPS)
    pi1 = softmax(logits(kind, p, fx))
    s1 = share(pi1, r, correct)
    return dict(s0=s0, s1=s1, n=n, capped=n >= cap, nan=nan, init_err=init_err)


# ----------------------------------------------------------------------------- statistics
_NULL = {}


def null_and_weights():
    if not _NULL:
        th, cor, r = M.envs()
        _NULL["null"] = M.Null(th, r, cor, 9001)
        _NULL["s0"] = M.correct_share(th, r, cor)
        Wc = M.boot_weights(np.random.default_rng(2024), two_stage=False)   # whole seeds
        W2 = M.boot_weights(np.random.default_rng(2024), two_stage=True)
        _NULL["Wc"], _NULL["pjc"] = Wc, _NULL["null"].project(Wc)
        _NULL["W2"], _NULL["pj2"] = W2, _NULL["null"].project(W2)
    return _NULL


def stats(res, two_stage=False):
    nl = null_and_weights()
    s0, s1 = res["s0"].ravel(), res["s1"].ravel()
    assert np.allclose(s0, nl["s0"], atol=1e-9), "start shares differ from the mechanism testbed"
    W, pj = (nl["W2"], nl["pj2"]) if two_stage else (nl["Wc"], nl["pjc"])
    st = M.cell_stats(nl["s0"], s1, W, pj)
    return dict(slope=M.ci(st["slope"]), null=M.ci(st["null"]), diff=M.ci(st["diff"]), drift=M.ci(st["drift"]),
                max_abs_change=float(np.abs(s1 - nl["s0"]).max()), null_clamped=bool(st["clamped"][0]),
                median_batches=float(np.median(res["n"])), cap_frac=float(res["capped"].mean()), nan=res["nan"],
                init_err=res["init_err"])


# ----------------------------------------------------------------------------- SGD speed matching
def match_lr(kind, opt, target, env, lo, hi, iters=16, log=print):
    """Bisection on log(lr): sampled `opt` median batches to the stop (G = 8) vs target.
    A run is unstable if any final share is NaN or any seed hits the cap; unstable counts as overshoot (too large lr).
    If the bisection does not end on a stable lr within 10% of the target, fall back to a log-grid scan and take the
    stable lr with the fewest median batches (flagged matched=False)."""
    ev = {}

    def evaluate(lr):
        res = run_cell(kind, "sampled", opt, lr, 8, env)
        bad = res["nan"] or (not np.isfinite(res["s1"]).all()) or bool(res["capped"].any())
        med = float(np.median(res["n"]))
        ev[f"{lr:.6g}"] = dict(median=med, unstable=bool(bad))
        return med, bad
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        med, bad = evaluate(np.exp(mid))
        if bad or med <= target:
            b = mid                                   # too fast or unstable: smaller lr
        else:
            a = mid
    lr = float(np.exp(0.5 * (a + b)))
    med, bad = evaluate(lr)
    matched = (not bad) and abs(med - target) <= 0.1 * target + 1
    if not matched:
        grid = np.exp(np.linspace(np.log(lo), np.log(hi), 41))
        ok = []
        for g in grid:
            m_, b_ = evaluate(float(g))
            if not b_:
                ok.append((abs(m_ - target), m_, float(g)))
        if ok:
            _, med, lr = min(ok)
            bad = False
    log(f"  match {kind} {opt}: target median {target} -> lr {lr:.4g} (median {med}, matched {matched}, unstable {bad})")
    return lr, dict(evaluations=ev, matched=bool(matched), achieved_median=med, unstable=bool(bad))


# ----------------------------------------------------------------------------- entry points
def check():
    env = env_stack()
    for kind in PARAMS:
        p, fx = init_params(kind, env[0])
        print(f"{kind}: max |logits0 - theta| = {np.abs(logits(kind, p, fx) - env[0]).max():.2e}, "
              f"params {sum(v[0].size for v in p.values())} per seed")
    # reproduction: tabular sampled Adam (step mode) must equal stepsize_sweep per_problem.npz
    pp = np.load(os.path.join(ROOT, "results", "stepsize_sweep", "per_problem.npz"))
    from stepsize_sweep import LRS, GS as SGS, MODES
    worst = 0.0
    for Gs in GS:
        for lr in ADAM_LRS:
            res = run_cell("tabular", "sampled", "adam", lr, Gs, env)
            ref = pp["share1"][MODES.index("step"), SGS.index(Gs), LRS.index(lr)]
            worst = max(worst, float(np.abs(res["s1"] - ref).max()))
    print(f"reproduction vs per_problem.npz (tabular, sampled Adam, step): max |s1 diff| = {worst:.2e}")
    # gradient check of backprop on a random direction
    rng = np.random.default_rng(0)
    for kind in ("embed", "mlp"):
        p, fx = init_params(kind, env[0])
        gL = rng.standard_normal((S, P, A))
        gP = backprop(kind, p, fx, gL)
        k = "Wr"
        dirn = rng.standard_normal(p[k].shape)
        h = 1e-6
        q = dict(p); q[k] = p[k] + h * dirn
        fd = ((logits(kind, q, fx) - logits(kind, p, fx)) / h * gL).sum()
        an = (gP[k] * dirn).sum()
        k2 = "E" if kind == "embed" else "U"
        dirn2 = rng.standard_normal(p[k2].shape)
        q2 = dict(p); q2[k2] = p[k2] + h * dirn2
        fd2 = ((logits(kind, q2, fx) - logits(kind, p, fx)) / h * gL).sum()
        an2 = (gP[k2] * dirn2).sum()
        print(f"backprop {kind}: {k} rel err {abs(fd - an) / abs(an):.1e}, {k2} rel err {abs(fd2 - an2) / abs(an2):.1e}")


def timing():
    env = env_stack()
    for kind in PARAMS:
        t0 = time.time()
        res = run_cell(kind, "sampled", "adam", 0.05, 16, env)
        dt = time.time() - t0
        print(f"{kind}: sampled Adam lr 0.05 G 16: {dt:.1f}s, {res['n'].max()} batches "
              f"({1e3 * dt / max(1, res['n'].max()):.2f} ms/batch), median {np.median(res['n'])}, nan {res['nan']}")


def run():
    t_all = time.time()
    env = env_stack()
    cells, matched, targets = [], {}, {}
    for kind in PARAMS:
        for level in ADAM_LRS:
            if kind == "tabular":
                lr, aev = level, {}
            else:
                lr, aev = match_lr(kind, "adam", targets[level], env, 1e-5, 10.0)
            adam = {}
            for Gs in GS:
                for grad in ("exact", "sampled"):
                    t0 = time.time()
                    res = run_cell(kind, grad, "adam", lr, Gs, env)
                    st = stats(res)
                    if kind == "tabular":
                        st["two_stage"] = {k: v for k, v in stats(res, True).items() if k in ("slope", "null", "diff")}
                    cells.append(dict(param=kind, opt=f"{grad} Adam", level=level, lr=lr, G=Gs, seconds=time.time() - t0, **st))
                    if grad == "sampled":
                        adam[Gs] = res
                    print(f"{kind:7s} {grad:7s} Adam lr {lr:<5} G {Gs:2d}: slope {st['slope'][0]:+.3f} "
                          f"diff {st['diff'][0]:+.3f} [{st['diff'][1]:+.3f}, {st['diff'][2]:+.3f}] "
                          f"median n {st['median_batches']:.0f} cap {st['cap_frac']:.1f} nan {st['nan']}", flush=True)
            target = float(np.median(adam[8]["n"]))
            if kind == "tabular":
                targets[level] = target
                slr, ev = TAB_SGD[lr], {}
            else:
                slr, ev = match_lr(kind, "sgd", target, env, 1e-4, 1e4)
            matched[f"{kind} {level}"] = dict(level=level, adam_lr=lr, adam_median_G8=target, sgd_lr=slr,
                                             adam_evaluations=aev, sgd_evaluations=ev)
            for Gs in GS:
                t0 = time.time()
                res = run_cell(kind, "sampled", "sgd", slr, Gs, env)
                st = stats(res)
                cells.append(dict(param=kind, opt="sampled SGD", level=level, lr=slr, G=Gs, seconds=time.time() - t0, **st))
                print(f"{kind:7s} sampled SGD lr {slr:<9.4g} G {Gs:2d}: slope {st['slope'][0]:+.3f} "
                      f"diff {st['diff'][0]:+.3f} [{st['diff'][1]:+.3f}, {st['diff'][2]:+.3f}] "
                      f"median n {st['median_batches']:.0f} cap {st['cap_frac']:.1f} nan {st['nan']}", flush=True)
    verdicts = {}
    for kind in PARAMS:
        ex = [c for c in cells if c["param"] == kind and c["opt"] == "exact Adam" and c["G"] == 8]
        contains = [c["slope"][1] <= 0 <= c["slope"][2] and abs(c["slope"][0]) < 0.05 for c in ex]
        excl = [not (c["slope"][1] <= 0 <= c["slope"][2]) for c in ex]
        q1 = "cancels" if all(contains) else ("does not cancel" if sum(excl) >= 2 else "mixed")
        q2 = []
        for lr in ADAM_LRS:
            d = [next(c for c in cells if c["param"] == kind and c["opt"] == "sampled Adam" and c["level"] == lr
                      and c["G"] == g)["diff"][0] for g in GS]
            q2.append(dict(level=lr, diffs=d, decreasing=bool(d[0] > d[1] > d[2])))
        sgd_pos = sum(c["diff"][1] > 0 for c in cells if c["param"] == kind and c["opt"] == "sampled SGD")
        q1_mag = [dict(level=c["level"], slope=c["slope"], max_abs_change=c["max_abs_change"], diff=c["diff"]) for c in ex]
        verdicts[kind] = dict(Q1=q1, Q1_exact_adam=q1_mag, Q1_basis="exact Adam at G = 8 (exact Adam is scale-invariant in G up to eps)",
                              Q2=dict(pairs=q2, result="PASS" if all(x["decreasing"] for x in q2) else "FAIL"),
                              sgd_diff_ci_gt0=f"{sgd_pos}/{len(GS) * len(ADAM_LRS)}")
    out = dict(config=dict(seeds=SEEDS, P=P, A=A, GS=GS, adam_lrs=ADAM_LRS, cap=CAP, mass=MASS, mode="step",
                           adam=[B1, B2, EPS], d_emb=D_EMB, k_in=K_IN, h_mlp=H_MLP, null_seed=9001, boot_seed=2024,
                           n_boot=M.B, bootstrap="whole seeds (two-stage also given for tabular)"),
               matched_sgd=matched, cells=cells, verdicts=verdicts, seconds=time.time() - t_all)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(verdicts, indent=1))
    print(f"total {out['seconds']:.0f}s")


if __name__ == "__main__":
    {"check": check, "time": timing, "run": run}[sys.argv[1]]()

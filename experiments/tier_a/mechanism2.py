"""
Mechanism, part 2. Predictions and decision rules: results/mechanism2/PREDICTIONS.md (committed before any run).

  step1  null recalibrated on early per-batch increments of theta_c - theta_w (Q1)
  step2  RESOLVE crossing point: P(lock correct | start), logistic fit, start distributions, decomposition (Q2)
  step3  closed-loop check of the logit-gap change from logged m-hat, sqrt(v-hat) (Q3)
  step4  knee of slope vs eps against the minority's median sqrt(v-hat) (Q4)
  step5  revised observed - null numbers for every mechanism/ magnitude
  readme rebuild results/mechanism2/README.md from the saved JSON files

Every re-run here is a per-seed replay of an existing code path (stepsize_sweep.run, the mechanism.simulate SGD /
eps runs, stepsize_resolve.run_stack) with logging added, and is checked against the stored results.
Run from experiments/tier_a:  ../l1/.venv/bin/python mechanism2.py step1
"""
import json
import os
import sys
import time

import numpy as np

import tier_a_i4_u5 as U
import mechanism as M
from stepsize_sweep import LRS, GS, MODES, SEEDS, COLORS, MARKERS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "mechanism2")
OLD = M.OUT
SWEEP = M.SWEEP
P, A, N, NS = M.P, M.A, M.N, M.NS
TAUS = M.TAUS
ci, fci, f3 = M.ci, M.fci, M.f3
SECTION = {}


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name, d=OUT):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


# ----------------------------------------------------------------------------- logged replay
def run(seed, Gs, lr, mode, opt="adam", eps=1e-8, cap=20000, adam_log=False):
    """Replay of stepsize_sweep.run (opt adam) or mechanism.simulate's SGD (theta += lr * g), to the 0.99 stop.
    Logs theta_c - theta_w (w = accepted wrong answer with the largest start probability) and the correct share
    after every batch; with adam_log, m-hat and sqrt(v-hat) of c, w and the current minority after every batch."""
    theta, correct, r = U.u5_env(seed)
    th = theta.copy()
    rng = np.random.default_rng(50_000 + seed)
    o = U.Adam(th.shape, lr=lr, eps=eps) if opt == "adam" else None
    acc = r > 0
    idx = np.arange(P)
    pi0 = U.softmax(theta)
    wrong_acc = acc.copy(); wrong_acc[idx, correct] = False
    w = np.argmax(np.where(wrong_acc, pi0, -1), 1)
    sh = lambda t: (lambda p: p[idx, correct] / (p * r).sum(1))(U.softmax(t))
    gaps, shares = [th[idx, correct] - th[idx, w]], [sh(th)]
    L = {k: [] for k in ("mh_c", "sv_c", "mh_w", "sv_w", "sv_min")} if adam_log else None
    n = 0
    while n < cap:
        pi = U.softmax(th)
        if ((pi * r).sum(1) >= 0.99).all():
            break
        g = U.sampled_grad(th, r, Gs, rng)
        n += 1
        if not (mode == "skip" and not g.any()):
            th += o.step(g) if o is not None else lr * g
        gaps.append(th[idx, correct] - th[idx, w]); shares.append(sh(th))
        if adam_log:
            t = max(o.t, 1)
            mh, sv = o.m / (1 - o.b1 ** t), np.sqrt(o.v / (1 - o.b2 ** t))
            mi = np.argmin(np.where(acc, U.softmax(th), np.inf), 1)
            L["mh_c"].append(mh[idx, correct]); L["sv_c"].append(sv[idx, correct])
            L["mh_w"].append(mh[idx, w]); L["sv_w"].append(sv[idx, w]); L["sv_min"].append(sv[idx, mi])
    d = dict(n=n, gap=np.array(gaps), share=np.array(shares), s1=shares[-1], w=w, correct=correct)
    if adam_log:
        d.update({k: np.array(v) for k, v in L.items()})
    return d


def early_stats(d):
    """Per problem: k_p, SS and df of the early increments of theta_c - theta_w (see PREDICTIONS.md)."""
    dg = np.diff(d["gap"], axis=0)                                   # (n, 20)
    moved = np.abs(d["share"][1:] - d["share"][0]) > 0.02            # (n, 20), after batch t
    kp = np.where(moved.any(0), moved.argmax(0), d["n"])
    SS, df = np.zeros(P), np.zeros(P)
    for i in range(P):
        x = dg[:kp[i], i]
        if len(x) >= 2:
            SS[i], df[i] = ((x - x.mean()) ** 2).sum(), len(x) - 1
    return kp, SS, df


def cell_traj(Gs, lr, mode, opt="adam", eps=1e-8, cap=20000):
    out = dict(s1=[], kp=[], SS=[], df=[], nrun=[], n=[])
    for seed in SEEDS:
        d = run(seed, Gs, lr, mode, opt, eps, cap)
        kp, SS, df = early_stats(d)
        out["s1"].append(d["s1"]); out["kp"].append(kp); out["SS"].append(SS); out["df"].append(df)
        out["nrun"].append(np.full(P, d["n"])); out["n"].append(d["n"])
    return {k: np.concatenate(v) if k != "n" else np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- recalibrated null
def new_null(s0, s1, tr, W, mu):
    """Observed slope, null slope with per-batch variance from early increments, and their difference, per row."""
    d = s1 - s0
    Ex, Exx = W @ s0, W @ (s0 * s0)
    var = Exx - Ex * Ex
    slope = (W @ (s0 * d) - Ex * (W @ d)) / var
    sig2 = (W @ tr["SS"]) / (W @ tr["df"])                           # per-batch variance of d(theta_c - theta_w)
    tau = np.sqrt(sig2[:, None] * tr["nrun"][None, :] / 2.0)         # per accepted logit, whole run
    clamped = tau > TAUS[-1]
    tau = np.minimum(tau, TAUS[-1])
    j = np.clip(np.searchsorted(TAUS, tau), 1, len(TAUS) - 1)
    f = (tau - TAUS[j - 1]) / (TAUS[j] - TAUS[j - 1])
    pidx = np.arange(N)[None, :]
    m = mu[pidx, j - 1] + f * (mu[pidx, j] - mu[pidx, j - 1])
    null = ((W * m) @ s0 - Ex * (W * m).sum(1)) / var
    return dict(slope=slope, null=null, diff=slope - null, sig2=sig2, clamped_frac=clamped.mean(1))


_W = {}


def weights():
    if "W" not in _W:
        _W["W"] = M.boot_weights(np.random.default_rng(2024), True)
    return _W["W"]


def null_cell(key, s0, tr, old):
    W = weights()
    n1, n2 = M.nulls()
    st = new_null(s0, tr["s1"], tr, W, n1.mu)
    st2 = new_null(s0, tr["s1"], tr, W[:1], n2.mu)
    return dict(**key, K_median=float(np.median(tr["kp"])), K_min=int(tr["kp"].min()), K_max=int(tr["kp"].max()),
                sigma2=float(st["sig2"][0]), batches_median=float(np.median(tr["n"])),
                slope=ci(st["slope"]), null_new=ci(st["null"]), diff_new=ci(st["diff"]),
                null_new_seed9002=float(st2["null"][0]), n_problems_in_sigma2=int((tr["df"] > 0).sum()),
                tau_clamped_frac=float(st["clamped_frac"][0]),
                null_old=old["null"][0], diff_old=old["diff"])


def step1():
    t0 = time.time()
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    s0 = pp["share0"].ravel()
    old = {(c["mode"], c["G"], c["lr"]): c for c in load("step1_null.json", OLD)["cells"]}
    cells, repro = [], 0.0
    for mi, mode in enumerate(MODES):
        for gi, Gs in enumerate(GS):
            for li, lr in enumerate(LRS):
                tr = cell_traj(Gs, lr, mode)
                repro = max(repro, float(np.abs(tr["s1"] - pp["share1"][mi, gi, li].ravel()).max()))
                c = null_cell(dict(mode=mode, G=Gs, lr=lr), s0, tr, old[(mode, Gs, lr)])
                cells.append(c)
                print(f"{mode} G={Gs} lr={lr}: K {c['K_median']:.0f} null old {c['null_old']:+.3f} new {c['null_new'][0]:+.3f} "
                      f"diff old {c['diff_old'][0]:+.3f} new {fci(c['diff_new'])}", flush=True)
    n54 = len(cells)
    cnt = dict(null_neg=int(sum(c["null_new"][0] < 0 for c in cells)),
               diff_ci_gt0=int(sum(c["diff_new"][1] > 0 for c in cells)),
               null_mag_shrinks=int(sum(abs(c["null_new"][0]) < abs(c["null_old"]) for c in cells)),
               diff_shrinks=int(sum(c["diff_new"][0] < c["diff_old"][0] for c in cells)),
               slope_ci_gt0=int(sum(c["slope"][1] > 0 for c in cells)))
    info = dict(null_sign_agrees_across_draw_sets=int(sum(np.sign(c["null_new"][0]) == np.sign(c["null_new_seed9002"]) for c in cells)),
                null_abs_below_mc_error=int(sum(abs(c["null_new"][0]) < abs(c["null_new"][0] - c["null_new_seed9002"]) for c in cells)),
                null_new_abs_max=float(max(abs(c["null_new"][0]) for c in cells)),
                cells_K_median_below_2=int(sum(c["K_median"] < 2 for c in cells)))
    ok = all(v >= 50 for k, v in cnt.items() if k != "slope_ci_gt0")
    out = dict(description="Step 1: Gaussian logit-walk null with per-batch variance from early increments of "
                           "theta_c - theta_w (stepsize_sweep cells, replayed with logging).",
               reproduction_max_abs_share_diff=repro, cells=cells, counts=cnt, n_cells=n54, null_size=info,
               null_mc_error_max=float(max(abs(c["null_new"][0] - c["null_new_seed9002"]) for c in cells)),
               Q1=dict(result="PASS" if ok else "FAIL"), seconds=time.time() - t0)
    save("step1_null.json", out)
    plot_step1(out)
    print(f"step1: {cnt}, repro {repro}, Q1 {out['Q1']['result']}, {out['seconds']:.0f}s")


def plot_step1(o):
    plt = M._mpl()
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for mi, m in enumerate(MODES):
        for g in GS:
            cs = [c for c in o["cells"] if c["mode"] == m and c["G"] == g]
            x = [c["lr"] for c in cs]
            kw = dict(color=COLORS[g], marker=MARKERS[g], ms=5)
            ax[mi, 0].plot(x, [c["null_old"] for c in cs], ls=":", lw=1.5, mfc="white", label=f"G = {g} old null", **kw)
            ax[mi, 0].plot(x, [c["null_new"][0] for c in cs], lw=2, label=f"G = {g} new null", **kw)
            ax[mi, 1].plot(x, [c["diff_old"][0] for c in cs], ls=":", lw=1.5, mfc="white", label=f"G = {g} old", **kw)
            ax[mi, 1].plot(x, [c["diff_new"][0] for c in cs], lw=2, label=f"G = {g} new", **kw)
            ax[mi, 1].fill_between(x, [c["diff_new"][1] for c in cs], [c["diff_new"][2] for c in cs], color=COLORS[g], alpha=0.12, lw=0)
        ax[mi, 0].set_title(f"{m}: null slope, old (spread-matched) vs new (early-noise)", loc="left", fontsize=8)
        ax[mi, 1].set_title(f"{m}: observed − null (new: 95% CI band)", loc="left", fontsize=8)
        for a in ax[mi]:
            a.axhline(0, color="#888888", lw=0.8); a.set_xscale("log")
    for a in ax[1]:
        a.set_xlabel("Adam learning rate")
    ax[0, 0].legend(fontsize=6, ncol=2, frameon=False); ax[0, 1].legend(fontsize=6, ncol=2, frameon=False)
    fig.suptitle("Step 1: recalibrated null (source: mechanism2/step1_null.json)", x=0.01, ha="left")
    _savefig(fig, "step1_null")
    plt.close(fig)


def _savefig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=160, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)


def sec_q1(o):
    c = o["counts"]
    L = [f"**{o['Q1']['result']}.** Rule: out of 54 cells, new null slope < 0 in ≥ 50 ({c['null_neg']}), observed − null CI > 0 in "
         f"≥ 50 ({c['diff_ci_gt0']}), |new null| < |old null| in ≥ 50 ({c['null_mag_shrinks']}), new observed − null < old in ≥ 50 "
         f"({c['diff_shrinks']}). Source: `mechanism2/step1_null.json` → `counts`.", "",
         f"Headline, unchanged by any null: the raw observed slope's CI is above 0 in {c['slope_ci_gt0']}/54 cells (same file).", "",
         "![step 1](step1_null.png)", "",
         f"How small the new null is (`step1_null.json` → `null_size`): largest |new null slope| over the 54 cells = "
         f"{o['null_size']['null_new_abs_max']:.4f}; its sign agrees between the two independent draw sets in "
         f"{o['null_size']['null_sign_agrees_across_draw_sets']}/54 cells; |new null| is smaller than the gap between the two draw sets in "
         f"{o['null_size']['null_abs_below_mc_error']}/54. So the new null is small but its sign is not Monte Carlo noise; "
         "with a null this small, the new observed − null is close to the raw observed slope. "
         f"Cells where the median problem moves by > 0.02 within its first batch (median K < 2): {o['null_size']['cells_K_median_below_2']}/54; "
         "there σ² comes only from the problems that stayed put longer (count per cell in `n_problems_in_sigma2`).", "",
         f"Replay check: largest |final share − `stepsize_sweep/per_problem.npz`| = {o['reproduction_max_abs_share_diff']} "
         f"(`step1_null.json` → `reproduction_max_abs_share_diff`). Null Monte Carlo error (draw set 9001 vs 9002, largest over cells): "
         f"{o['null_mc_error_max']:.4f}.", "",
         "K = median over the cell's 200 problems of the batches before the correct share first moves by > 0.02 (min–max in brackets); "
         "σ² = pooled within-problem variance of Δ(θ_c − θ_w) per batch in that window. Old values from `mechanism/step1_null.json`.", "",
         "| mode | G | lr | K (min–max) | σ² per batch | median batches | observed slope [95% CI] | old null | new null | old observed − null | new observed − null [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in o["cells"]:
        L.append(f"| {x['mode']} | {x['G']} | {x['lr']} | {x['K_median']:.0f} ({x['K_min']}–{x['K_max']}) | {x['sigma2']:.3g} | "
                 f"{x['batches_median']:.0f} | {fci(x['slope'])} | {f3(x['null_old'])} | {f3(x['null_new'][0])} | "
                 f"{f3(x['diff_old'][0])} | {fci(x['diff_new'])} |")
    return L


SECTION["Q1"] = ("Q1 (null recalibrated)", "step1_null.json", sec_q1)


# ----------------------------------------------------------------------------- step 2
B1, B2, EPS, BLOCK, CAP_RES = 0.9, 0.999, 1e-8, 500, 200_000


def simulate_resolve(runs, Gs, mode, cap=CAP_RES, log=None):
    """stepsize_resolve.run_stack's dynamics (Adam, eps 1e-8, modes step / skip) for an arbitrary list of
    (lr, seed) runs, to full resolution or the cap. Also tracks, per problem, the largest number of accepted
    answers that at the same batch have probability > 0.01."""
    R = len(runs)
    E = {s: U.u5_env(s) for _, s in runs}
    th = np.stack([E[s][0] for _, s in runs]).astype(float)
    correct = np.stack([E[s][1] for _, s in runs])
    r = np.stack([E[s][2] for _, s in runs])
    lr = np.array([l for l, _ in runs])
    gens = [np.random.default_rng(50_000 + s) for _, s in runs]
    m = np.zeros_like(th); v = np.zeros_like(th); t = np.zeros(R)
    n = np.zeros(R, int)
    active = np.ones(R, bool)
    ever = np.zeros((R, P), int)
    pr = np.arange(P)
    share = lambda pi, ix: pi[np.arange(len(ix))[:, None], pr[None], correct[ix]] / (pi * r[ix]).sum(-1)
    s0 = share(U.softmax(th.reshape(-1, A)).reshape(R, P, A), np.arange(R))
    it, t0 = 0, time.time()
    while True:
        k = it % BLOCK
        if k == 0:
            ub = np.stack([g.random((BLOCK, P, Gs)) for g in gens], 1)
        idx = np.flatnonzero(active)
        pi = U.softmax(th[idx].reshape(-1, A)).reshape(len(idx), P, A)
        ever[idx] = np.maximum(ever[idx], ((pi > 0.01) & (r[idx] > 0)).sum(-1))
        sh = share(pi, idx)
        done = ((sh > 0.99) | (sh < 0.01)).all(1) | (n[idx] >= cap)
        active[idx[done]] = False
        idx, pi = idx[~done], pi[~done]
        if len(idx) == 0:
            break
        u = ub[k][idx]
        cdf = pi.cumsum(-1)
        a = np.minimum((u[..., None] > cdf[..., None, :]).sum(-1), A - 1)
        rr = np.take_along_axis(r[idx], a, -1)
        adv = rr - rr.mean(-1, keepdims=True)
        g = (np.eye(A)[a] * adv[..., None]).sum(-2) / Gs
        n[idx] += 1
        if mode == "skip":
            upd = g.reshape(len(idx), -1).any(1)
            idx, g = idx[upd], g[upd]
        t[idx] += 1
        m[idx] = B1 * m[idx] + (1 - B1) * g
        v[idx] = B2 * v[idx] + (1 - B2) * g * g
        tt = t[idx][:, None, None]
        th[idx] += lr[idx, None, None] * (m[idx] / (1 - B1 ** tt)) / (np.sqrt(v[idx] / (1 - B2 ** tt)) + EPS)
        it += 1
        if log and it % 20000 == 0:
            log(f"    G={Gs} {mode}: batch {it:,}, active {active.sum()}/{R}, {time.time() - t0:.0f}s")
    pi = U.softmax(th.reshape(-1, A)).reshape(R, P, A)
    se = share(pi, np.arange(R))
    return dict(s0=s0, s_end=se, n=n, ever=ever, capped=~((se > 0.99) | (se < 0.01)).all(1), seconds=time.time() - t0)


def resolve_data(log=print):
    """Per-problem outcomes of the qualifying RESOLVE cells (cached in resolve_cells.npz after the first run)."""
    path = os.path.join(OUT, "resolve_cells.npz")
    sw = json.load(open(os.path.join(SWEEP, "resolve.json")))
    qual = [c for c in sw["cells"] if c["resolved_frac"] >= 0.9]
    if os.path.exists(path):
        z = np.load(path)
        return qual, {(c["mode"], c["G"], c["lr"]): {k: z[f"{c['mode']}_{c['G']}_{c['lr']}_{k}"] for k in ("s0", "se", "ever", "n")}
                      for c in qual}, load("resolve_cells_checks.json")
    data, checks, save_kw = {}, [], {}
    for mode, Gs in sorted({(c["mode"], c["G"]) for c in qual}):
        lrs = [c["lr"] for c in qual if c["mode"] == mode and c["G"] == Gs]
        runs = [(lr, s) for lr in lrs for s in SEEDS]
        d = simulate_resolve(runs, Gs, mode, log=log)
        log(f"  resolve {mode} G={Gs}: lrs {lrs}, {d['seconds']:.0f}s")
        for li, lr in enumerate(lrs):
            k = slice(li * NS, (li + 1) * NS)
            x = dict(s0=d["s0"][k].ravel(), se=d["s_end"][k].ravel(), ever=d["ever"][k].ravel(), n=d["n"][k])
            c = next(c for c in qual if c["mode"] == mode and c["G"] == Gs and c["lr"] == lr)
            res = (x["se"] > 0.99) | (x["se"] < 0.01)
            checks.append(dict(mode=mode, G=Gs, lr=lr,
                               resolved_frac_equal=bool(float(res.mean()) == c["resolved_frac"]),
                               n_resolved_equal=bool(int(res.sum()) == c["n_resolved"]),
                               cap_frac_equal=bool(float(d["capped"][k].mean()) == c["cap_frac"]),
                               lc_minus_start_abs_diff=abs(float(((x["se"] > 0.99) - x["s0"])[res].mean()) - c["lc_given_res_minus_start"][0])))
            data[(mode, Gs, lr)] = x
            for kk, vv in x.items():
                save_kw[f"{mode}_{Gs}_{lr}_{kk}"] = vv
    np.savez_compressed(path, **save_kw)
    save("resolve_cells_checks.json", checks)
    return qual, data, checks


def logistic_rows(Wr, s, y, iters=100):
    """Weighted ML logistic fit y ~ sigmoid(a + b s), one fit per weight row (Newton, logit clipped to +-50,
    step capped at 5 per parameter, ridge 1e-9 on the Hessian for rows with near-separation). Returns a, b."""
    a = np.zeros(len(Wr)); b = np.zeros(len(Wr))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(a[:, None] + b[:, None] * s[None], -50, 50)))
        r_ = Wr * (y[None] - p); h = Wr * p * (1 - p)
        g0, g1 = r_.sum(1), (r_ * s).sum(1)
        h00, h01, h11 = h.sum(1) + 1e-9, (h * s).sum(1), (h * s * s).sum(1) + 1e-9
        det = h00 * h11 - h01 * h01
        a = a + np.clip((h11 * g0 - h01 * g1) / det, -5, 5)
        b = b + np.clip((-h01 * g0 + h00 * g1) / det, -5, 5)
    return a, b


XS = np.linspace(0.02, 0.98, 961)


def crossing_rows(a, b):
    x0 = -a / b
    h = 1 / (1 + np.exp(-np.clip(a[:, None] + b[:, None] * XS[None], -50, 50))) - XS[None]
    up = (h[:, :-1] < 0) & (h[:, 1:] >= 0)
    root = XS[:-1] + (XS[1] - XS[0]) * (-h[:, :-1]) / np.where(up, h[:, 1:] - h[:, :-1], 1)
    dist = np.where(up, np.abs(root - x0[:, None]), np.inf)
    j = dist.argmin(1)
    xs = np.where(up.any(1), root[np.arange(len(a)), j], np.nan)
    f = 1 / (1 + np.exp(-np.clip(a + b * xs, -50, 50)))
    return xs, b * f * (1 - f), x0


def bin_rows(Wr, s0, lc, edges):
    b = np.clip(np.searchsorted(edges[1:-1], s0, side="right"), 0, len(edges) - 2)
    oh = (b[:, None] == np.arange(len(edges) - 1)[None]).astype(float)       # (200, nb)
    n_ = Wr @ oh
    with np.errstate(invalid="ignore", divide="ignore"):
        P_ = (Wr * lc) @ oh / n_
        x_ = (Wr * s0) @ oh / n_
    return n_, P_, x_


def analyse_cell(s0, se, W, mask=None):
    res = (se > 0.99) | (se < 0.01)
    if mask is not None:
        res = res & mask
    lc = (se > 0.99).astype(float)
    Wr = W * res
    edges = np.quantile(s0[res], np.linspace(0, 1, 11)); edges[0], edges[-1] = -1e-9, 1 + 1e-9
    n_, P_, x_ = bin_rows(Wr, s0, lc, edges)
    a, b = logistic_rows(Wr, s0, lc)
    xs, steep, x0 = crossing_rows(a, b)
    # cubic in (x - 0.5) on the 10 bins, count-weighted
    xc = np.nan_to_num(x_ - 0.5); yv = np.nan_to_num(P_); wv = np.nan_to_num(n_)
    X = np.stack([np.ones_like(xc), xc, xc ** 2, xc ** 3], -1)
    XtWX = np.einsum("rbi,rb,rbj->rij", X, wv, X) + 1e-12 * np.eye(4)
    beta = np.linalg.solve(XtWX, np.einsum("rbi,rb,rb->ri", X, wv, yv)[..., None])[..., 0]
    tot = Wr.sum(1)
    contrib = n_ / tot[:, None] * (P_ - x_)
    nanci = lambda z: [float(z[0]), float(np.nanpercentile(z[1:], 2.5)), float(np.nanpercentile(z[1:], 97.5))]
    q2, q3 = nanci(beta[:, 2]), nanci(beta[:, 3])
    return dict(n_resolved=int(res.sum()), edges=[float(e) for e in edges],
                bins=[dict(n=int(round(n_[0, i] * N)), mean_start=float(x_[0, i]), p_lc=nanci(P_[:, i]),
                           contribution=nanci(contrib[:, i])) for i in range(10)],
                mean_excess=nanci(np.nansum(contrib, 1)),
                logistic_k=nanci(b), logistic_x0=nanci(x0), crossing=nanci(xs), crossing_undefined_frac_boot=float(np.isnan(xs[1:]).mean()),
                steepness=nanci(steep), cubic_x2=q2, cubic_x3=q3,
                nonlinear=bool(not (q2[1] <= 0 <= q2[2]) or not (q3[1] <= 0 <= q3[2])),
                mean_start_all=float(s0.mean()), mean_start_resolved=float(s0[res].mean()))


def step2():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    qual, data, checks = resolve_data(log)
    t_sim = time.time() - t0
    W = weights()
    cells = []
    for c in qual:
        x = data[(c["mode"], c["G"], c["lr"])]
        A_ = analyse_cell(x["s0"], x["se"], W)
        multi = x["ever"] > 2
        A_.update(mode=c["mode"], G=c["G"], lr=c["lr"], n_problems_ever_gt2=int(multi.sum()),
                  n_problems_ever_eq2=int((x["ever"] == 2).sum()))
        A_["ok"] = bool(A_["crossing"][0] == A_["crossing"][0] and 0.4 <= A_["crossing"][0] <= 0.6 and not A_["nonlinear"])
        if multi.any():
            R2 = analyse_cell(x["s0"], x["se"], W, mask=(x["ever"] == 2))
            A_["exactly2"] = {k: R2[k] for k in ("n_resolved", "crossing", "steepness", "logistic_x0", "nonlinear", "mean_excess")}
        cells.append(A_)
        log(f"  {c['mode']} G={c['G']} lr={c['lr']}: crossing {fci(A_['crossing'])} steep {A_['steepness'][0]:.2f} "
            f"nonlinear {A_['nonlinear']} ever>2 {A_['n_problems_ever_gt2']}")
    n_ok = sum(c["ok"] for c in cells)
    out = dict(description="Step 2: P(lock correct | start) at resolution in RESOLVE cells with >= 90% resolved "
                           "(re-run, per-problem data in resolve_cells.npz).",
               checks=checks, cells=cells, n_ok=n_ok, n=len(cells),
               counts=dict(crossing_in_04_06=int(sum(c["crossing"][0] == c["crossing"][0] and 0.4 <= c["crossing"][0] <= 0.6 for c in cells)),
                           crossing_below_04=int(sum(c["crossing"][0] < 0.4 for c in cells)),
                           nonlinear=int(sum(c["nonlinear"] for c in cells)),
                           cells_with_ever_gt2=int(sum(c["n_problems_ever_gt2"] > 0 for c in cells))),
               Q2=dict(result="PASS" if n_ok == len(cells) else "FAIL"),
               seconds=dict(simulation=t_sim, total=time.time() - t0))
    save("step2_crossing.json", out)
    plot_step2(out, data)
    log(f"step2: ok {n_ok}/{len(cells)} counts {out['counts']} -> {out['Q2']['result']}, {out['seconds']['total']:.0f}s")


def plot_step2(o, data):
    plt = M._mpl()
    cs = o["cells"]
    nc = 6; nr = int(np.ceil(len(cs) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.5 * nr), sharex=True, sharey=True)
    xx = np.linspace(0, 1, 200)
    for a, c in zip(ax.ravel(), cs):
        g = c["G"]
        a.plot([0, 1], [0, 1], color="#888888", lw=0.8)
        xb = [b["mean_start"] for b in c["bins"]]; yb = [b["p_lc"] for b in c["bins"]]
        a.errorbar(xb, [y[0] for y in yb], yerr=[[y[0] - y[1] for y in yb], [y[2] - y[0] for y in yb]], fmt=MARKERS[g],
                   color=COLORS[g], ms=3.5, capsize=1.5, lw=1)
        k, x0 = c["logistic_k"][0], c["logistic_x0"][0]
        a.plot(xx, 1 / (1 + np.exp(-k * (xx - x0))), color=COLORS[g], lw=1.5)
        if c["crossing"][0] == c["crossing"][0]:
            a.axvline(c["crossing"][0], color="#333333", lw=0.8, ls=":")
        a.set_title(f"{c['mode']} G={g} lr={c['lr']}\nx* {c['crossing'][0]:.2f}", fontsize=7, loc="left")
        a.tick_params(labelsize=6)
    for a in ax.ravel()[len(cs):]:
        a.axis("off")
    fig.suptitle("Step 2a: P(lock correct | start), 10 equal-count bins (95% CI), logistic fit, identity line "
                 "(source: mechanism2/step2_crossing.json)", x=0.01, ha="left", fontsize=9)
    _savefig(fig, "step2_crossing")
    plt.close(fig)
    fig, ax = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.2 * nr), sharex=True)
    bins = np.linspace(0, 1, 21)
    for a, c in zip(ax.ravel(), cs):
        x = data[(c["mode"], c["G"], c["lr"])]
        res = (x["se"] > 0.99) | (x["se"] < 0.01)
        a.hist(x["s0"], bins=bins, color="#c9c9c9", label="all")
        a.hist(x["s0"][res], bins=bins, histtype="step", color=COLORS[c["G"]], lw=1.5, label="resolved")
        a.set_title(f"{c['mode']} G={c['G']} lr={c['lr']}\nmean all {c['mean_start_all']:.3f}, resolved {c['mean_start_resolved']:.3f}",
                    fontsize=7, loc="left")
        a.tick_params(labelsize=6)
    ax.ravel()[0].legend(fontsize=6, frameon=False)
    for a in ax.ravel()[len(cs):]:
        a.axis("off")
    fig.suptitle("Step 2b: start-share distribution, all problems vs resolved (source: mechanism2/step2_crossing.json, "
                 "resolve_cells.npz)", x=0.01, ha="left", fontsize=9)
    _savefig(fig, "step2_start_dist")
    plt.close(fig)


def sec_q2(o):
    c = o["counts"]
    L = [f"**{o['Q2']['result']}.** Rule: in every qualifying cell, crossing x* ∈ [0.4, 0.6] and not clearly non-linear (x² and x³ "
         f"coefficient CIs both contain 0). Cells meeting both: {o['n_ok']}/{o['n']}; x* in [0.4, 0.6]: {c['crossing_in_04_06']}; "
         f"x* < 0.4: {c['crossing_below_04']}; clearly non-linear: {c['nonlinear']}. Source: `step2_crossing.json` → `counts`.", "",
         "![step 2a](step2_crossing.png)", "",
         "### 2a: crossing point and steepness (source: `step2_crossing.json` → `cells`)", "",
         "| mode | G | lr | resolved | logistic x0 [95% CI] | crossing x* [95% CI] | steepness f'(x*) [95% CI] | x² coef [CI] | x³ coef [CI] | non-linear |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in o["cells"]:
        L.append(f"| {x['mode']} | {x['G']} | {x['lr']} | {x['n_resolved']} | {fci(x['logistic_x0'])} | {fci(x['crossing'])} | "
                 f"{x['steepness'][0]:.2f} [{x['steepness'][1]:.2f}, {x['steepness'][2]:.2f}] | {fci(x['cubic_x2'])} | {fci(x['cubic_x3'])} | "
                 f"{'yes' if x['nonlinear'] else 'no'} |")
    L += ["", "### 2b: start-share distribution, all vs resolved", "", "![step 2b](step2_start_dist.png)", "",
          "| mode | G | lr | mean start, all 200 | mean start, resolved |", "|---|---|---|---|---|"]
    for x in o["cells"]:
        L.append(f"| {x['mode']} | {x['G']} | {x['lr']} | {x['mean_start_all']:.4f} | {x['mean_start_resolved']:.4f} |")
    L += ["", "### 2c: problems with more than 2 accepted answers of non-trivial mass (> 0.01 at some batch)", "",
          f"Cells with any such problem: {c['cells_with_ever_gt2']}/{o['n']} (source: `step2_crossing.json`).", "",
          "| mode | G | lr | problems ever > 2 | problems ever = 2 | exactly-2 subset: resolved | crossing [95% CI] | non-linear |",
          "|---|---|---|---|---|---|---|---|"]
    for x in o["cells"]:
        e = x.get("exactly2")
        L.append(f"| {x['mode']} | {x['G']} | {x['lr']} | {x['n_problems_ever_gt2']} | {x['n_problems_ever_eq2']} | "
                 + (f"{e['n_resolved']} | {fci(e['crossing'])} | {'yes' if e['nonlinear'] else 'no'} |" if e else "— | — | — |"))
    L += ["", "### 2d: decomposition of the mean excess P(lock correct) − start", "",
          "Contribution of bin b = (share of resolved problems in b) × (P(lock correct) − mean start in b); the ten add up to the mean "
          "excess. Bins are the cell's start-share deciles, lowest first (source: `step2_crossing.json` → `cells[].bins`).", "",
          "| mode | G | lr | total [95% CI] | " + " | ".join(f"d{i + 1}" for i in range(10)) + " |", "|---|---|---|---|" + "---|" * 10]
    for x in o["cells"]:
        L.append(f"| {x['mode']} | {x['G']} | {x['lr']} | {fci(x['mean_excess'])} | " +
                 " | ".join(f"{b['contribution'][0]:+.3f}" for b in x["bins"]) + " |")
    ok = all(x["resolved_frac_equal"] and x["n_resolved_equal"] and x["cap_frac_equal"] for x in o["checks"]) if o["checks"] else None
    L += ["", f"Re-run check against `stepsize_sweep/resolve.json` (resolved fraction, resolved count and cap fraction equal in every cell): "
          f"{'yes' if ok else 'no'}; largest |P(LC | resolved) − start difference| = "
          f"{max(x['lc_minus_start_abs_diff'] for x in o['checks']):.3g} (`step2_crossing.json` → `checks`)."]
    return L


SECTION["Q2"] = ("Q2 (crossing)", "step2_crossing.json", sec_q2)


# ----------------------------------------------------------------------------- step 3
def r2_fit(x, y):
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    return float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()), float(b), float(a)


def step3():
    t0 = time.time()
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    lr, eps = M.LR2, 1e-8
    cells, store = [], {}
    for gi, Gs in enumerate(GS):
        pred, act, repro = [], [], 0.0
        for si, seed in enumerate(SEEDS):
            d = run(seed, Gs, lr, "step", adam_log=True)
            repro = max(repro, float(np.abs(d["s1"] - pp["share1"][MODES.index("step"), gi, LRS.index(lr), si]).max()))
            pred.append((lr * (d["mh_c"] / (d["sv_c"] + eps) - d["mh_w"] / (d["sv_w"] + eps))).sum(0))
            act.append(d["gap"][-1] - d["gap"][0])
        pred, act = np.concatenate(pred), np.concatenate(act)
        r2, slope, icpt = r2_fit(pred, act)
        store[f"G{Gs}_pred"], store[f"G{Gs}_act"] = pred, act
        cells.append(dict(G=Gs, lr=lr, mode="step", r2=r2, fit_slope=slope, fit_intercept=icpt,
                          max_abs_pred_minus_actual=float(np.abs(pred - act).max()),
                          actual_sd=float(act.std()), repro_max_abs_share_diff=repro))
        print(f"G={Gs}: R2 {r2!r} slope {slope!r} max|pred-act| {cells[-1]['max_abs_pred_minus_actual']:.3g} repro {repro}", flush=True)
    np.savez_compressed(os.path.join(OUT, "step3_closed_loop.npz"), **store)
    ok = all(c["r2"] >= 0.8 for c in cells)
    out = dict(description="Step 3: predicted change of theta_c - theta_w from logged Adam m-hat, sqrt(v-hat) vs actual "
                           "(lr 0.05, step mode, the mechanism/ step-2 cells, replayed).",
               cells=cells, Q3=dict(result="PASS" if ok else "FAIL"),
               decomposition="not needed (R2 >= 0.8 at every G)" if ok else "see cells", seconds=time.time() - t0)
    save("step3_closed_loop.json", out)
    plt = M._mpl()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, c in zip(ax, cells):
        g = c["G"]
        x, y = store[f"G{g}_pred"], store[f"G{g}_act"]
        a.plot([x.min(), x.max()], [x.min(), x.max()], color="#888888", lw=0.8)
        a.scatter(x, y, s=10, color=COLORS[g], marker=MARKERS[g], edgecolor="white", linewidth=0.4)
        a.set_title(f"G = {g}: R² = {c['r2']:.6f}, fit slope {c['fit_slope']:.6f}", loc="left", fontsize=8)
        a.set_xlabel("predicted Δ(θ_c − θ_w)"); a.set_ylabel("actual Δ(θ_c − θ_w)")
    fig.suptitle("Step 3: closed loop, lr 0.05, step mode (source: mechanism2/step3_closed_loop.json, .npz)", x=0.01, ha="left")
    _savefig(fig, "step3_closed_loop")
    plt.close(fig)
    print(f"step3: {out['Q3']}, {out['seconds']:.0f}s")


def sec_q3(o):
    L = [f"**{o['Q3']['result']}.** Rule: R² ≥ 0.8 at every G. Source: `step3_closed_loop.json` → `cells`.", "",
         "As stated in `PREDICTIONS.md` before running: in step mode Adam moves θ by exactly lr·m̂/(√v̂+ε) on every batch, so the "
         "prediction is the actual change up to floating-point rounding. This PASS checks the bookkeeping (the logged m̂ and √v̂ "
         "are the ones used), not a mechanism. The split into mean-step and noise parts was only to be done if R² < 0.8.", "",
         "![step 3](step3_closed_loop.png)", "",
         "| G | R² | fit slope | fit intercept | largest |predicted − actual| | sd of actual | replay check (largest |share − per_problem.npz|) |",
         "|---|---|---|---|---|---|---|"]
    for c in o["cells"]:
        L.append(f"| {c['G']} | {c['r2']!r} | {c['fit_slope']!r} | {c['fit_intercept']:.3g} | {c['max_abs_pred_minus_actual']:.3g} | "
                 f"{c['actual_sd']:.3f} | {c['repro_max_abs_share_diff']} |")
    return L


SECTION["Q3"] = ("Q3 (closed loop)", "step3_closed_loop.json", sec_q3)


# ----------------------------------------------------------------------------- step 4
EPSS = M.EPSS
LRS3 = M.ADAM_LRS3


def eps_traj(cache=True):
    """Replay the mechanism/ step-3 eps sweep (G = 4) per seed, with early-increment stats for every cell and the
    minority sqrt(v-hat) at eps = 1e-8. Cached in eps_cells.npz."""
    path = os.path.join(OUT, "eps_cells.npz")
    if cache and os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z}
    store = {}
    for mode in MODES:
        for lr in LRS3:
            for e in EPSS:
                acc = dict(s1=[], kp=[], SS=[], df=[], nrun=[], n=[], sv_min=[])
                for seed in SEEDS:
                    d = run(seed, 4, lr, mode, eps=e, cap=M.CAP3, adam_log=(e == 1e-8))
                    kp, SS, df = early_stats(d)
                    acc["s1"].append(d["s1"]); acc["kp"].append(kp); acc["SS"].append(SS); acc["df"].append(df)
                    acc["nrun"].append(np.full(P, d["n"])); acc["n"].append([d["n"]])
                    if e == 1e-8:
                        acc["sv_min"].append(d["sv_min"].ravel())
                for k, v in acc.items():
                    if v:
                        store[f"{mode}_{lr}_{e}_{k}"] = np.concatenate(v)
                print(f"  eps replay {mode} lr={lr} eps={e}: median batches {np.median(store[f'{mode}_{lr}_{e}_n']):.0f}", flush=True)
    np.savez_compressed(path, **store)
    return store


def step4():
    t0 = time.time()
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    s0 = pp["share0"].ravel()
    z = eps_traj()
    t_sim = time.time() - t0
    old = load("step3_optim.json", OLD)
    oldc = {(c["mode"], c["lr"], c["eps"]): c for c in old["eps_cells"]}
    W = weights()
    n1, _ = M.nulls()
    pj = n1.project(W)
    curves, repro = [], dict(slope_point_equal=0, slope_ci_equal=0, max_abs_slope_diff=0.0, n=0)
    for mode in MODES:
        for lr in LRS3:
            rows = {}
            for e in EPSS:
                st = M.cell_stats(s0, z[f"{mode}_{lr}_{e}_s1"], W, pj)
                rows[e] = st["slope"]
                oc = oldc[(mode, lr, e)]["slope"]
                repro["n"] += 1
                repro["slope_point_equal"] += int(float(st["slope"][0]) == oc[0])
                repro["slope_ci_equal"] += int(ci(st["slope"]) == oc)
                repro["max_abs_slope_diff"] = max(repro["max_abs_slope_diff"], abs(float(st["slope"][0]) - oc[0]))
            diffs = {e: ci(rows[e] - rows[1e-8]) for e in EPSS[1:]}
            knee = next((e for e in EPSS[1:] if diffs[e][1] > 0), None)
            sv = z[f"{mode}_{lr}_1e-08_sv_min"]
            pos = sv[sv > 0]
            med = float(np.median(pos))
            ratio = None if knee is None else float(knee / med)
            curves.append(dict(mode=mode, lr=lr, slopes={f"{e:g}": float(rows[e][0]) for e in EPSS},
                               diff_vs_1e8={f"{e:g}": diffs[e] for e in EPSS[1:]}, knee=knee,
                               median_sqrt_vhat_w=med, zero_frac=float((sv == 0).mean()), n_entries=int(sv.size),
                               sqrt_vhat_w_quartiles=[float(np.percentile(pos, q)) for q in (25, 75)],
                               ratio=ratio, log10_ratio=None if ratio is None else float(np.log10(ratio)),
                               ok=bool(ratio is not None and abs(np.log10(ratio)) <= 1)))
            c = curves[-1]
            print(f"  {mode} lr={lr}: knee {knee} median sqrt(vhat_w) {med:.3g} ratio {ratio} ok {c['ok']}", flush=True)
    repro["max_abs_slope_diff"] = float(repro["max_abs_slope_diff"])
    n_ok = sum(c["ok"] for c in curves)
    out = dict(description="Step 4: knee of slope vs eps (paired bootstrap vs eps = 1e-8) against the minority's median "
                           "sqrt(v-hat) at eps = 1e-8 (G = 4, replayed eps sweep).",
               reproduction_vs_mechanism_step3=repro, curves=curves, n_ok=n_ok, n=len(curves),
               Q4=dict(result="PASS" if n_ok == len(curves) else "FAIL"),
               seconds=dict(simulation=t_sim, total=time.time() - t0))
    save("step4_knee.json", out)
    plot_step4(out)
    print(f"step4: {n_ok}/6 -> {out['Q4']['result']}; repro {repro}; {out['seconds']['total']:.0f}s")


def plot_step4(o):
    plt = M._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    cols = dict(zip(LRS3, ["#257de0", "#f47230", "#00b894"])); mks = dict(zip(LRS3, ["o", "s", "^"]))
    for mi, mode in enumerate(MODES):
        a = ax[mi]
        for c in [c for c in o["curves"] if c["mode"] == mode]:
            x = [float(k) for k in c["slopes"]]
            a.plot(x, list(c["slopes"].values()), color=cols[c["lr"]], marker=mks[c["lr"]], ms=5, lw=2, label=f"lr {c['lr']}")
            a.axvline(c["median_sqrt_vhat_w"], color=cols[c["lr"]], ls=":", lw=1.2)
            if c["knee"] is not None:
                a.plot([c["knee"]], [c["slopes"][f"{c['knee']:g}"]], marker="o", ms=11, mfc="none", mec=cols[c["lr"]], mew=1.5)
        a.set_xscale("log"); a.set_xlabel("Adam ε")
        a.set_title(f"{mode}, G = 4: slope vs ε; circle = knee, dotted = median √v̂_w at ε = 1e-8", loc="left", fontsize=8)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("Step 4: knee vs minority √v̂ (source: mechanism2/step4_knee.json)", x=0.01, ha="left")
    _savefig(fig, "step4_knee")
    plt.close(fig)


def sec_q4(o):
    r = o["reproduction_vs_mechanism_step3"]
    L = [f"**{o['Q4']['result']}.** Rule: |log10(knee / median √v̂_w)| ≤ 1 for all 6 curves; met by {o['n_ok']}/{o['n']}. "
         "Source: `step4_knee.json` → `curves`.", "", "![step 4](step4_knee.png)", "",
         "Knee = smallest ε on the grid whose paired-bootstrap CI of slope(ε) − slope(1e-8) is above 0. Median √v̂_w over (seed, "
         "problem, batch) at ε = 1e-8, w = the accepted answer with the smallest current probability, entries with √v̂_w = 0 excluded.", "",
         "| mode | lr | knee ε | median √v̂_w | √v̂_w quartiles | share of entries with √v̂_w = 0 | knee / median | log10 |",
         "|---|---|---|---|---|---|---|---|"]
    for c in o["curves"]:
        knee = "none" if c["knee"] is None else f"{c['knee']:g}"
        ratio = "—" if c["ratio"] is None else f"{c['ratio']:.3g}"
        lg = "—" if c["log10_ratio"] is None else f"{c['log10_ratio']:+.2f}"
        L.append(f"| {c['mode']} | {c['lr']} | {knee} | {c['median_sqrt_vhat_w']:.3g} | {c['sqrt_vhat_w_quartiles'][0]:.3g}–"
                 f"{c['sqrt_vhat_w_quartiles'][1]:.3g} | {c['zero_frac']:.3f} | {ratio} | {lg} |")
    L += ["", "Paired difference slope(ε) − slope(1e-8) [95% CI] (source: `step4_knee.json` → `curves[].diff_vs_1e8`):", "",
          "| mode | lr | " + " | ".join(f"ε {e:g}" for e in EPSS[1:]) + " |", "|---|---|" + "---|" * (len(EPSS) - 1)]
    for c in o["curves"]:
        L.append(f"| {c['mode']} | {c['lr']} | " + " | ".join(fci(v) for v in c["diff_vs_1e8"].values()) + " |")
    L += ["", f"Replay check against `mechanism/step3_optim.json`: slope point estimate identical in {r['slope_point_equal']}/{r['n']} "
          f"cells, whole CI identical in {r['slope_ci_equal']}/{r['n']}, largest |slope difference| {r['max_abs_slope_diff']:.3g} "
          "(`step4_knee.json` → `reproduction_vs_mechanism_step3`)."]
    return L


SECTION["Q4"] = ("Q4 (knee)", "step4_knee.json", sec_q4)


# ----------------------------------------------------------------------------- step 5
def nci(x):
    """ci() ignoring bootstrap rows where sigma^2 is undefined (no resampled problem with an early window >= 2)."""
    return [float(x[0]), float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))]


def step5():
    t0 = time.time()
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    s0 = pp["share0"].ravel()
    o3 = load("step3_optim.json", OLD)
    s1n = load("step1_null.json")
    W = weights()
    n1, _ = M.nulls()
    # SGD cells (mechanism/ step 3a), replayed per seed
    sgd, repro_sgd = [], 0.0
    for c in o3["sgd_cells"]:
        tr = cell_traj(c["G"], c["sgd_lr"], c["mode"], opt="sgd", cap=M.CAP3)
        st = new_null(s0, tr["s1"], tr, W, n1.mu)
        oldslope = c["slope"]
        repro_sgd = max(repro_sgd, abs(float(st["slope"][0]) - oldslope[0]))
        und = float(np.isnan(st["sig2"][1:]).mean())
        npb = int((tr["df"] > 0).sum())
        sgd.append(dict(mode=c["mode"], G=c["G"], adam_lr=c["adam_lr"], sgd_lr=c["sgd_lr"], slope=ci(st["slope"]),
                        null_old=c["null"][0], null_new=nci(st["null"]), diff_old=c["diff"], diff_new=nci(st["diff"]),
                        K_median=float(np.median(tr["kp"])), n_problems_in_sigma2=npb, undefined_boot_frac=und,
                        estimable=bool(npb >= 20 and und == 0)))
    # eps cells (mechanism/ step 3b)
    z = eps_traj()
    eps_rows = []
    for c in o3["eps_cells"]:
        k = f"{c['mode']}_{c['lr']}_{c['eps']}"
        tr = {q: z[f"{k}_{q}"] for q in ("s1", "kp", "SS", "df", "nrun")}
        st = new_null(s0, tr["s1"], tr, W, n1.mu)
        eps_rows.append(dict(mode=c["mode"], lr=c["lr"], eps=c["eps"], slope=ci(st["slope"]), null_old=c["null"][0],
                             null_new=ci(st["null"]), diff_old=c["diff"], diff_new=ci(st["diff"])))
    # P1 and P3 re-evaluated with the new null
    new1 = {(c["mode"], c["G"], c["lr"]): c for c in s1n["cells"]}
    p1 = []
    for mode in MODES:
        for lr in LRS:
            d = [new1[(mode, g, lr)]["diff_new"][0] for g in GS]
            do = [new1[(mode, g, lr)]["diff_old"][0] for g in GS]
            p1.append(dict(mode=mode, lr=lr, old=do, new=d, decreasing_old=bool(do[0] > do[1] > do[2]),
                           decreasing_new=bool(d[0] > d[1] > d[2])))
    p3 = []
    for c in sgd:
        ad = new1[(c["mode"], c["G"], c["adam_lr"])]
        p3.append(dict(mode=c["mode"], G=c["G"], adam_lr=c["adam_lr"], estimable=c["estimable"],
                       sgd_ci_gt0_new=bool(c["estimable"] and c["diff_new"][1] > 0),
                       sgd_ge_adam_new=bool(c["estimable"] and c["diff_new"][0] >= ad["diff_new"][0]),
                       sgd_ci_gt0_old=bool(c["diff_old"][1] > 0), sgd_ge_adam_old=bool(c["diff_old"][0] >= ad["diff_old"][0])))
    out = dict(description="Step 5: every observed - null magnitude from mechanism/README.md, old (spread-matched) vs new "
                           "(early-noise) null.",
               sgd_cells=sgd, eps_cells=eps_rows, sgd_replay_max_abs_slope_diff=repro_sgd,
               P1_under_new_null=dict(pairs=p1, n_decreasing_old=sum(x["decreasing_old"] for x in p1),
                                      n_decreasing_new=sum(x["decreasing_new"] for x in p1)),
               P3_under_new_null=dict(cells=p3, n_estimable=sum(x["estimable"] for x in p3), sgd_ci_gt0_new=sum(x["sgd_ci_gt0_new"] for x in p3),
                                      sgd_ge_adam_new=sum(x["sgd_ge_adam_new"] for x in p3),
                                      sgd_ci_gt0_old=sum(x["sgd_ci_gt0_old"] for x in p3),
                                      sgd_ge_adam_old=sum(x["sgd_ge_adam_old"] for x in p3)),
               step1_counts=dict(old_diff_ci_gt0=int(sum(c["diff_old"][1] > 0 for c in s1n["cells"])),
                                 new_diff_ci_gt0=s1n["counts"]["diff_ci_gt0"],
                                 old_null_neg=int(sum(c["null_old"] < 0 for c in s1n["cells"])),
                                 new_null_neg=s1n["counts"]["null_neg"]),
               seconds=time.time() - t0)
    save("step5_revised.json", out)
    print(f"step5: P1 new {out['P1_under_new_null']['n_decreasing_new']}/18, P3 new ci {out['P3_under_new_null']['sgd_ci_gt0_new']}/18 "
          f"ge {out['P3_under_new_null']['sgd_ge_adam_new']}/18, sgd replay {repro_sgd}, {out['seconds']:.0f}s")


def sec_rev(o):
    sc, p1, p3 = o["step1_counts"], o["P1_under_new_null"], o["P3_under_new_null"]
    L = ["Old = spread-matched null of `mechanism/` (values from `mechanism/step1_null.json` and `mechanism/step3_optim.json`); "
         "new = early-noise null (this folder). The mechanism/ verdicts stand as decided; the 'under the new null' columns show "
         "what each rule would give now. Source of every new number: `step5_revised.json` unless named.", "",
         "| quantity (mechanism/README.md) | old | new |", "|---|---|---|",
         f"| step 1: cells with null slope < 0 | {sc['old_null_neg']}/54 | {sc['new_null_neg']}/54 |",
         f"| step 1: cells with observed − null CI > 0 | {sc['old_diff_ci_gt0']}/54 | {sc['new_diff_ci_gt0']}/54 |",
         f"| P1: (lr, mode) pairs with diff_4 > diff_8 > diff_16 | {p1['n_decreasing_old']}/18 | {p1['n_decreasing_new']}/18 |",
         f"| P3: SGD observed − null CI > 0 | {p3['sgd_ci_gt0_old']}/18 | {p3['sgd_ci_gt0_new']}/{p3['n_estimable']} estimable |",
         f"| P3: SGD observed − null ≥ Adam's | {p3['sgd_ge_adam_old']}/18 | {p3['sgd_ge_adam_new']}/{p3['n_estimable']} estimable |", "",
         f"A cell's new null is called estimable when at least 20 of its 200 problems have an early window of ≥ 2 batches and every "
         f"bootstrap replicate has σ² defined. {18 - p3['n_estimable']}/18 SGD cells are not: all are the SGD lr matched to Adam lr 0.5, "
         "where almost every problem moves by > 0.02 within its first batch (median K = 0), so the early-noise null cannot be measured "
         "there. Those cells are excluded from the new counts, not counted as fails. The 20-problem threshold was chosen after seeing "
         "these cells; it is not in `PREDICTIONS.md`.", "",
         "Step 1 per-cell null slopes and observed − null, old vs new: the Q1 table above (`step1_null.json`).", "",
         "P1 pairs, observed − null by G (old → new):", "", "| mode | lr | G = 4 | G = 8 | G = 16 | decreasing old / new |", "|---|---|---|---|---|---|"]
    for x in p1["pairs"]:
        L.append(f"| {x['mode']} | {x['lr']} | " + " | ".join(f"{a:+.3f} → {b:+.3f}" for a, b in zip(x["old"], x["new"])) +
                 f" | {'yes' if x['decreasing_old'] else 'no'} / {'yes' if x['decreasing_new'] else 'no'} |")
    L += ["", f"P3 SGD cells (replay check: largest |SGD slope − mechanism/step3_optim.json| = {o['sgd_replay_max_abs_slope_diff']:.3g}):", "",
          "| mode | G | Adam lr | SGD lr | median K | problems in σ² | estimable | SGD slope | null old → new | SGD observed − null old | new [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in o["sgd_cells"]:
        L.append(f"| {c['mode']} | {c['G']} | {c['adam_lr']} | {c['sgd_lr']:.6g} | {c['K_median']:.0f} | {c['n_problems_in_sigma2']} | "
                 f"{'yes' if c['estimable'] else 'no'} | {f3(c['slope'][0])} | {f3(c['null_old'])} → "
                 f"{f3(c['null_new'][0])} | {fci(c['diff_old'])} | {fci(c['diff_new'])} |")
    L += ["", "P4 ε cells, G = 4:", "", "| mode | lr | ε | slope | null old → new | observed − null old | new [95% CI] |", "|---|---|---|---|---|---|---|"]
    for c in o["eps_cells"]:
        L.append(f"| {c['mode']} | {c['lr']} | {c['eps']:g} | {f3(c['slope'][0])} | {f3(c['null_old'])} → {f3(c['null_new'][0])} | "
                 f"{fci(c['diff_old'])} | {fci(c['diff_new'])} |")
    return L


SECTION["REV"] = ("Revised numbers", "step5_revised.json", sec_rev)


# ----------------------------------------------------------------------------- README
def write_readme():
    L = ["# Mechanism, part 2", "",
         "Generated by `experiments/tier_a/mechanism2.py readme` from the JSON files in this folder. Predictions and decision "
         "rules: `PREDICTIONS.md` (committed before any run, not edited since). Every number names its source file; "
         "`mechanism/…` means `results/mechanism/…`, otherwise the file is in this folder.", ""]
    for q in ("Q1", "Q2", "Q3", "Q4"):
        title, fname, fn = SECTION.get(q, (q, None, None))
        L += [f"## {title}", ""]
        o = load(fname) if fname else None
        L += (fn(o) if o is not None else ["**NOT RUN.**"]) + [""]
    if "REV" in SECTION:
        o = load(SECTION["REV"][1])
        L += ["## Revised numbers", ""] + (SECTION["REV"][2](o) if o is not None else ["Not built yet."]) + [""]
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "readme"
    fns = {k: v for k, v in globals().items() if k.startswith("step") and callable(v)}
    if cmd != "readme":
        fns[cmd]()
    write_readme()

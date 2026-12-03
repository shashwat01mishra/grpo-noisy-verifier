"""
Mechanism study: why sampled Adam shows rich-get-richer drift of the correct share.
Predictions and decision rules: results/mechanism/PREDICTIONS.md (committed before any run).

Steps (each writes results/mechanism/<step>.json and rebuilds results/mechanism/README.md):
  step1    zero-drift logit-walk null per sweep cell, two-stage bootstrap, P1 (no new sims except the null)
  step2    Adam m-hat / sqrt(v-hat) logging, lr 0.05, step mode, G in {4, 8, 16}; P2
  step3    sampled SGD at matched speed and sampled-Adam eps sweep at G = 4; P3, P4   (--time first)
  step4    RESOLVE per-problem outcomes (P6) and U5b exact-Adam replay (P5)
  readme   rebuild README.md from the saved JSONs

The existing sweep code paths (stepsize_sweep.py, stepsize_resolve.py, tier_a_u5b.py) are only imported.
Run from experiments/tier_a:  ../l1/.venv/bin/python mechanism.py step1
"""
import json
import os
import sys
import time

import numpy as np

import tier_a_i4_u5 as U
from stepsize_sweep import LRS, GS, MODES, SEEDS, COLORS, MARKERS

HERE = os.path.dirname(os.path.abspath(__file__))
SWEEP = os.path.join(HERE, "..", "..", "results", "stepsize_sweep")
OUT = os.path.join(HERE, "..", "..", "results", "mechanism")
REL = "results/mechanism/"
P, A = U.TA.P, U.TA.A
NS = len(SEEDS)
N = NS * P                       # 200 problems, seed-major
B = 10_000                       # bootstrap replicates
K_NULL = 2000                    # null draws per problem
TAUS = np.concatenate([[0.0], np.logspace(-3, np.log10(50.0), 300)])


# ----------------------------------------------------------------------------- shared pieces
def envs():
    th, cor, r = zip(*(U.u5_env(s) for s in SEEDS))
    return np.concatenate(th), np.concatenate(cor), np.concatenate(r)       # (200, 8), (200,), (200, 8)


def correct_share(theta, r, correct):
    pi = U.softmax(theta)
    return pi[np.arange(len(theta)), correct] / (pi * r).sum(1)


def boot_weights(rng, two_stage=True, b=B):
    """(b + 1, 200) weight rows summing to 1; row 0 = the point estimate (all problems once)."""
    si = rng.integers(0, NS, (b, NS))
    if two_stage:
        flat = si[..., None] * P + rng.integers(0, P, (b, NS, P))
    else:
        flat = si[..., None] * P + np.arange(P)
    C = np.zeros((b, N))
    np.add.at(C, (np.repeat(np.arange(b), NS * P), flat.ravel()), 1.0)
    return np.vstack([np.ones(N), C]) / N


def ci(x):
    """x: (b + 1,) with row 0 the point estimate -> [point, lo, hi]."""
    return [float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))]


class Null:
    """Zero-drift logit walk: each accepted logit gets an independent N(0, tau^2) increment."""

    def __init__(self, theta, r, correct, seed, k=K_NULL):
        rng = np.random.default_rng(seed)
        self.s0 = correct_share(theta, r, correct)
        acc = r > 0
        idx = np.arange(len(theta))
        self.mu = np.zeros((len(theta), len(TAUS)))
        self.msd = np.zeros_like(self.mu)
        for c0 in range(0, len(theta), 50):                        # chunks of 50 problems
            sl = slice(c0, c0 + 50)
            Z = rng.standard_normal((len(idx[sl]), k, A))
            for j, tau in enumerate(TAUS):
                L = np.where(acc[sl, None, :], theta[sl, None, :] + tau * Z, -np.inf)
                L = L - L.max(-1, keepdims=True)
                E = np.exp(L)
                s = E[np.arange(len(idx[sl])), :, correct[sl]] / E.sum(-1)
                d = s - self.s0[sl, None]
                self.mu[sl, j] = d.mean(1)
                self.msd[sl, j] = (d * d).mean(1)

    def project(self, W):
        """Bootstrap-row moments of the null tables (independent of the cell)."""
        x = self.s0
        Ex, Exx = W @ x, W @ (x * x)
        M = np.maximum.accumulate(W @ self.msd, axis=1)
        slope_t = (W @ (x[:, None] * self.mu) - Ex[:, None] * (W @ self.mu)) / (Exx - Ex * Ex)[:, None]
        return dict(Ex=Ex, Exx=Exx, M=M, slope_t=slope_t)


def cell_stats(s0, s1, W, pj):
    """Observed slope, matched null slope and their difference, for every bootstrap row."""
    d = s1 - s0
    Ex, Exx = pj["Ex"], pj["Exx"]
    slope = (W @ (s0 * d) - Ex * (W @ d)) / (Exx - Ex * Ex)
    target = W @ (d * d)
    M, St = pj["M"], pj["slope_t"]
    j = (M < target[:, None]).sum(1)
    clamped = j >= M.shape[1]
    j = np.clip(j, 1, M.shape[1] - 1)
    rows = np.arange(len(W))
    lo, hi = M[rows, j - 1], M[rows, j]
    f = np.clip(np.where(hi > lo, (target - lo) / np.where(hi > lo, hi - lo, 1), 1.0), 0, 1)
    f = np.where(clamped, 1.0, f)
    null = St[rows, j - 1] + f * (St[rows, j] - St[rows, j - 1])
    tau = TAUS[j - 1] + f * (TAUS[j] - TAUS[j - 1])
    s1m = W @ s1
    return dict(slope=slope, null=null, diff=slope - null, tau=tau, clamped=clamped,
                drift=W @ d, var1=W @ (s1 * s1) - s1m * s1m)


def slope_cells(s0, s1_by_cell, W, pj):
    """s1_by_cell: list of (key-dict, s1 (200,)). Returns list of dicts with CIs."""
    out = []
    for key, s1 in s1_by_cell:
        st = cell_stats(s0, s1, W, pj)
        out.append(dict(**key, slope=ci(st["slope"]), null=ci(st["null"]), diff=ci(st["diff"]),
                        tau=float(st["tau"][0]), null_clamped=bool(st["clamped"][0]),
                        clamped_frac_boot=float(st["clamped"][1:].mean()),
                        drift=ci(st["drift"]), var1=ci(st["var1"])))
    return out


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


_NULLS = {}
SECTION = {}


def nulls():
    """The two independent null tables (seed 9001 decides; 9002 measures Monte Carlo error)."""
    if not _NULLS:
        theta, correct, r = envs()
        for sd in (9001, 9002):
            _NULLS[sd] = Null(theta, r, correct, sd)
    return _NULLS[9001], _NULLS[9002]


# ----------------------------------------------------------------------------- step 1
def step1():
    t0 = time.time()
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    theta, correct, r = envs()
    s0 = pp["share0"].ravel()
    assert np.array_equal(s0, correct_share(theta, r, correct)), "start shares differ from per_problem.npz"
    n1, n2 = nulls()
    t_null = time.time() - t0
    cells = [(dict(mode=m, G=g, lr=lr), pp["share1"][mi, gi, li].ravel())
             for mi, m in enumerate(MODES) for gi, g in enumerate(GS) for li, lr in enumerate(LRS)]
    W_new = boot_weights(np.random.default_rng(2024), True)
    W_old = boot_weights(np.random.default_rng(2024), False)
    new = slope_cells(s0, cells, W_new, n1.project(W_new))
    old = slope_cells(s0, cells, W_old, n1.project(W_old))
    W0 = np.ones((1, N)) / N
    pj2 = n2.project(W0)
    for c, (key, s1) in zip(new, cells):
        c["null_seed9002"] = float(cell_stats(s0, s1, W0, pj2)["null"][0])
    for c, o in zip(new, old):
        c["old_ci"] = {k: o[k] for k in ("drift", "var1", "slope", "diff")}
    width = lambda x: x[2] - x[1]
    widths = {}
    for k in ("drift", "var1", "slope", "diff"):
        rat = np.array([width(c[k]) / width(c["old_ci"][k]) for c in new])
        widths[k] = dict(ratio_median=float(np.median(rat)), ratio_min=float(rat.min()), ratio_max=float(rat.max()),
                         new_width_median=float(np.median([width(c[k]) for c in new])),
                         old_width_median=float(np.median([width(c["old_ci"][k]) for c in new])))
    # P1
    pairs = []
    for m in MODES:
        for lr in LRS:
            d = [next(c for c in new if c["mode"] == m and c["G"] == g and c["lr"] == lr)["diff"][0] for g in GS]
            pairs.append(dict(mode=m, lr=lr, diff_G4=d[0], diff_G8=d[1], diff_G16=d[2],
                              decreasing=bool(d[0] > d[1] > d[2])))
    n_dec = sum(p["decreasing"] for p in pairs)
    out = dict(
        description="Step 1: observed slope vs zero-drift logit-walk null per sweep cell (stepsize_sweep "
                    "per_problem.npz), two-stage bootstrap (seeds, then problems within seed).",
        config=dict(n_boot=B, k_null=K_NULL, taus=[float(TAUS[1]), float(TAUS[-1]), len(TAUS)],
                    null_seed=9001, null_check_seed=9002, boot_seed=2024),
        cells=new, widths=widths,
        counts=dict(diff_ci_gt0_new=sum(c["diff"][1] > 0 for c in new),
                    diff_ci_gt0_old=sum(c["old_ci"]["diff"][1] > 0 for c in new),
                    null_negative=sum(c["null"][0] < 0 for c in new),
                    null_positive=sum(c["null"][0] > 0 for c in new),
                    slope_ci_gt0_new=sum(c["slope"][1] > 0 for c in new),
                    null_clamped=sum(c["null_clamped"] for c in new), n_cells=len(new)),
        null_mc_error_max=float(max(abs(c["null"][0] - c["null_seed9002"]) for c in new)),
        P1=dict(pairs=pairs, n_decreasing=n_dec, n_pairs=len(pairs), result="PASS" if n_dec == len(pairs) else "FAIL"),
        seconds=dict(null_tables=t_null, total=time.time() - t0))
    save("step1_null.json", out)
    plot_step1(out)
    print(f"step1: diff CI>0 {out['counts']['diff_ci_gt0_new']}/54 (old {out['counts']['diff_ci_gt0_old']}), "
          f"P1 {n_dec}/18 -> {out['P1']['result']}, {out['seconds']['total']:.0f}s")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    return plt


def _savefig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=160, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)


def plot_step1(o):
    plt = _mpl()
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for mi, m in enumerate(MODES):
        for g in GS:
            cs = [c for c in o["cells"] if c["mode"] == m and c["G"] == g]
            x = [c["lr"] for c in cs]
            kw = dict(color=COLORS[g], marker=MARKERS[g], ms=5, lw=2)
            ax[mi, 0].plot(x, [c["slope"][0] for c in cs], label=f"G = {g} observed", **kw)
            ax[mi, 0].plot(x, [c["null"][0] for c in cs], ls="--", color=COLORS[g], lw=1.5, marker=MARKERS[g],
                           ms=4, mfc="white", label=f"G = {g} null")
            ax[mi, 1].plot(x, [c["diff"][0] for c in cs], label=f"G = {g}", **kw)
            ax[mi, 1].fill_between(x, [c["diff"][1] for c in cs], [c["diff"][2] for c in cs], color=COLORS[g], alpha=0.15, lw=0)
        ax[mi, 0].set_title(f"{m} mode: slope of (final − start) on start", loc="left")
        ax[mi, 1].set_title(f"{m} mode: observed − null, 95% CI", loc="left")
        for a in ax[mi]:
            a.axhline(0, color="#888888", lw=0.8)
            a.set_xscale("log")
    for a in ax[1]:
        a.set_xlabel("Adam learning rate")
    ax[0, 0].legend(fontsize=7, ncol=2, frameon=False)
    ax[0, 1].legend(fontsize=7, frameon=False)
    fig.suptitle("Step 1: observed slope vs zero-drift logit-walk null (source: step1_null.json)", x=0.01, ha="left")
    _savefig(fig, "step1_null")
    plt.close(fig)


# ----------------------------------------------------------------------------- step 2
LR2 = 0.05
SHARE_BINS = np.linspace(0, 1, 11)


def run_logged(lr, Gs, seed, cap=20000, mass=0.99):
    """stepsize_sweep.run (step mode), logging per step the policy that produced the batch and Adam's
    m-hat and sqrt(v-hat) after that batch's update."""
    theta, correct, r = U.u5_env(seed)
    th = theta.copy()
    rng = np.random.default_rng(50_000 + seed)
    opt = U.Adam(th.shape, lr=lr)
    pis, mh, sv = [], [], []
    n = 0
    while n < cap:
        pi = U.softmax(th)
        if ((pi * r).sum(1) >= mass).all():
            break
        g = U.sampled_grad(th, r, Gs, rng)
        n += 1
        th += opt.step(g)
        pis.append(pi)
        mh.append(opt.m / (1 - opt.b1 ** opt.t))
        sv.append(np.sqrt(opt.v / (1 - opt.b2 ** opt.t)))
    share1 = correct_share(th, r, correct)
    return dict(pi=np.array(pis), mh=np.array(mh), sv=np.array(sv), r=r, correct=correct, n=n, share1=share1)


def step2():
    t0 = time.time()
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    eps = 1e-8
    W = boot_weights(np.random.default_rng(2025), True)
    res, logs = [], {}
    for Gs in GS:
        S = {k: np.zeros(N) for k in ("qmaj", "nmaj", "qmin", "nmin", "smaj", "smin")}
        bins_q = np.zeros(len(SHARE_BINS) - 1); bins_n = np.zeros_like(bins_q)
        cq = {k: np.zeros(len(SHARE_BINS) - 1) for k in ("cor", "fp", "ncor", "nfp")}
        repro = 0.0
        steps = []
        for si, seed in enumerate(SEEDS):
            d = run_logged(LR2, Gs, seed)
            ref = pp["share1"][MODES.index("step"), GS.index(Gs), LRS.index(LR2), si]
            repro = max(repro, float(np.abs(d["share1"] - ref).max()))
            steps.append(d["n"])
            acc = d["r"] > 0                                            # (20, 8)
            q = np.abs(d["mh"]) / (d["sv"] + eps)                        # (T, 20, 8)
            qs = d["mh"] / (d["sv"] + eps)
            ash = d["pi"] * acc / (d["pi"] * acc).sum(-1, keepdims=True)  # share within accepted mass
            top = np.argmax(np.where(acc, d["pi"], -1), -1)              # (T, 20) majority accepted answer
            maj = np.zeros_like(acc[None].repeat(len(q), 0)); np.put_along_axis(maj, top[..., None], True, -1)
            mino = acc[None] & ~maj
            sl = slice(si * P, (si + 1) * P)
            S["qmaj"][sl] += (q * maj).sum((0, 2)); S["nmaj"][sl] += maj.sum((0, 2))
            S["qmin"][sl] += (q * mino).sum((0, 2)); S["nmin"][sl] += mino.sum((0, 2))
            S["smaj"][sl] += (qs * maj).sum((0, 2)); S["smin"][sl] += (qs * mino).sum((0, 2))
            b = np.clip(np.digitize(ash, SHARE_BINS) - 1, 0, len(SHARE_BINS) - 2)
            accT = np.broadcast_to(acc, q.shape)
            np.add.at(bins_q, b[accT], q[accT]); np.add.at(bins_n, b[accT], 1)
            cor = np.zeros_like(acc); cor[np.arange(P), d["correct"]] = True
            fp = acc & ~cor
            cs = ash[:, np.arange(P), d["correct"]]                      # (T, 20) correct share
            cb = np.clip(np.digitize(cs, SHARE_BINS) - 1, 0, len(SHARE_BINS) - 2)
            qc = q[:, np.arange(P), d["correct"]]
            qf = (q * fp).sum(-1) / fp.sum(-1)                           # mean over FP coordinates
            np.add.at(cq["cor"], cb, qc); np.add.at(cq["ncor"], cb, 1)
            np.add.at(cq["fp"], cb, qf); np.add.at(cq["nfp"], cb, 1)
        has2 = S["nmin"] > 0                                             # problems with >= 2 accepted answers
        Wm = W * has2
        maj_b = (Wm @ S["qmaj"]) / (Wm @ S["nmaj"])
        min_b = (Wm @ S["qmin"]) / (Wm @ S["nmin"])
        res.append(dict(
            G=Gs, lr=LR2, mode="step", steps_median=float(np.median(steps)), steps_min=int(min(steps)),
            steps_max=int(max(steps)), repro_max_abs_share_diff=repro, n_problems_2plus_accepted=int(has2.sum()),
            q_majority=ci(maj_b), q_minority=ci(min_b), gap=ci(maj_b - min_b), ratio=ci(maj_b / min_b),
            signed_majority=ci((Wm @ S["smaj"]) / (Wm @ S["nmaj"])),
            signed_minority=ci((Wm @ S["smin"]) / (Wm @ S["nmin"])),
            q_by_own_share=[None if n_ == 0 else float(a / n_) for a, n_ in zip(bins_q, bins_n)],
            n_by_own_share=bins_n.astype(int).tolist(),
            q_correct_by_correct_share=[None if n_ == 0 else float(a / n_) for a, n_ in zip(cq["cor"], cq["ncor"])],
            q_fp_by_correct_share=[None if n_ == 0 else float(a / n_) for a, n_ in zip(cq["fp"], cq["nfp"])],
            n_by_correct_share=cq["ncor"].astype(int).tolist()))
        x = res[-1]
        print(f"G={Gs}: maj {x['q_majority'][0]:.3f} min {x['q_minority'][0]:.3f} gap {fci(x['gap'])} repro {repro}", flush=True)
    gaps = [x["gap"] for x in res]
    ok_ci = all(g[1] > 0 for g in gaps)
    ok_order = gaps[0][0] > gaps[1][0] > gaps[2][0]
    out = dict(description="Step 2: Adam |m-hat|/(sqrt(v-hat)+eps) for majority vs minority accepted answers, "
                           "sampled Adam lr 0.05, step mode, seeds 0-9, to the 0.99 stop.",
               config=dict(lr=LR2, mode="step", eps=eps, n_boot=B, boot_seed=2025, share_bins=SHARE_BINS.tolist()),
               cells=res, P2=dict(gap_ci_gt0_all_G=ok_ci, gap_decreasing=ok_order,
                                   result="PASS" if ok_ci and ok_order else "FAIL"),
               seconds=time.time() - t0)
    save("step2_snr.json", out)
    plot_step2(out)
    print(f"step2: P2 {out['P2']} {out['seconds']:.0f}s")


def plot_step2(o):
    plt = _mpl()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    mids = (SHARE_BINS[:-1] + SHARE_BINS[1:]) / 2
    for c in o["cells"]:
        g = c["G"]
        kw = dict(color=COLORS[g], marker=MARKERS[g], ms=5, lw=2)
        y = [np.nan if v is None else v for v in c["q_by_own_share"]]
        ax[0].plot(mids, y, label=f"G = {g}", **kw)
        yc = [np.nan if v is None else v for v in c["q_correct_by_correct_share"]]
        yf = [np.nan if v is None else v for v in c["q_fp_by_correct_share"]]
        ax[1].plot(mids, yc, label=f"G = {g} correct", **kw)
        ax[1].plot(mids, yf, ls="--", color=COLORS[g], lw=1.5, marker=MARKERS[g], ms=4, mfc="white",
                   label=f"G = {g} false positives")
    Gx = [c["G"] for c in o["cells"]]
    for key, ls, lab in (("q_majority", "-", "majority"), ("q_minority", "--", "minority")):
        y = [c[key] for c in o["cells"]]
        ax[2].errorbar(Gx, [v[0] for v in y], yerr=[[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]],
                       ls=ls, color="#333333", marker="o", ms=5, capsize=3, label=lab)
    r = [c["ratio"] for c in o["cells"]]
    a2 = ax[2].twinx() if False else None
    ax[2].set_xscale("log", base=2); ax[2].set_xticks(Gx); ax[2].set_xticklabels(Gx)
    ax[2].set_title("mean |m̂|/√v̂ by G (95% CI)\nratio maj/min: " +
                    ", ".join(f"G={g}: {v[0]:.2f}" for g, v in zip(Gx, r)), loc="left", fontsize=8)
    ax[0].set_title("|m̂|/√v̂ vs the answer's own share of accepted mass", loc="left", fontsize=8)
    ax[1].set_title("|m̂|/√v̂: correct vs false-positive coordinates,\nby correct share", loc="left", fontsize=8)
    ax[0].set_xlabel("own share of accepted mass"); ax[1].set_xlabel("correct share"); ax[2].set_xlabel("G")
    for a in ax:
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("Step 2: Adam normalised step size, lr 0.05, step mode (source: step2_snr.json)", x=0.01, ha="left", y=1.04)
    _savefig(fig, "step2_snr")
    plt.close(fig)


def sec_p2(o):
    c = o["cells"]
    L = [f"**{o['P2']['result']}.** Rule: gap (majority − minority mean |m̂|/(√v̂+ε)) CI > 0 at every G, and gap_4 > gap_8 > gap_16. "
         f"CI > 0 at every G: {'yes' if o['P2']['gap_ci_gt0_all_G'] else 'no'}; decreasing in G: "
         f"{'yes' if o['P2']['gap_decreasing'] else 'no'}. Source: `step2_snr.json`.", "",
         "![step 2](step2_snr.png)", "",
         "| G | batches to 0.99 (median, min–max) | majority | minority | gap [95% CI] | ratio maj/min [95% CI] | signed m̂/√v̂ majority | signed minority |",
         "|---|---|---|---|---|---|---|---|"]
    for x in c:
        L.append(f"| {x['G']} | {x['steps_median']:.0f} ({x['steps_min']}–{x['steps_max']}) | {x['q_majority'][0]:.3f} | "
                 f"{x['q_minority'][0]:.3f} | {fci(x['gap'])} | {x['ratio'][0]:.3f} [{x['ratio'][1]:.3f}, {x['ratio'][2]:.3f}] | "
                 f"{x['signed_majority'][0]:+.3f} | {x['signed_minority'][0]:+.3f} |")
    L += ["", f"Reproduction check (source: `step2_snr.json` → `repro_max_abs_share_diff`): largest |final share − "
          f"`per_problem.npz`| over the three G = {max(x['repro_max_abs_share_diff'] for x in c)}. Problems with ≥ 2 accepted "
          f"answers (the only ones with a minority): {c[0]['n_problems_2plus_accepted']}/200."]
    return L


SECTION["P2"] = sec_p2


# ----------------------------------------------------------------------------- step 3
ADAM_LRS3 = [0.005, 0.05, 0.5]
EPSS = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
CAP3 = 200_000
BLOCK = 500
B1, B2 = 0.9, 0.999


def simulate(runs, Gs, mode, cap=CAP3, log=None):
    """Stacked runs to the 0.99 accepted-mass stop. runs: list of dicts (seed, opt in {adam, sgd}, lr, eps).
    Each run keeps its own generator default_rng(50_000 + seed), drawn in blocks (identical to batch by
    batch). mode step: every batch updates; skip: a run whose whole batch has zero advantage does not
    update (Adam t, m, v untouched). SGD: theta += lr * g."""
    R = len(runs)
    E = {s: U.u5_env(s) for s in {x["seed"] for x in runs}}
    th = np.stack([E[x["seed"]][0] for x in runs]).astype(float)
    correct = np.stack([E[x["seed"]][1] for x in runs])
    r = np.stack([E[x["seed"]][2] for x in runs])
    lr = np.array([x["lr"] for x in runs])
    eps = np.array([x.get("eps", 1e-8) for x in runs])
    adam = np.array([x["opt"] == "adam" for x in runs])
    gens = [np.random.default_rng(50_000 + x["seed"]) for x in runs]
    m = np.zeros_like(th); v = np.zeros_like(th); t = np.zeros(R)
    n = np.zeros(R, int); skipped = np.zeros(R, int)
    active = np.ones(R, bool)
    ub = None
    it = 0
    t0 = time.time()
    while True:
        k = it % BLOCK
        if k == 0:
            ub = np.stack([g.random((BLOCK, P, Gs)) for g in gens], 1)          # (BLOCK, R, P, Gs)
        idx = np.flatnonzero(active)
        pi = U.softmax(th[idx].reshape(-1, A)).reshape(len(idx), P, A)
        done = ((pi * r[idx]).sum(-1) >= 0.99).all(1) | (n[idx] >= cap)
        active[idx[done]] = False
        keep = ~done
        idx, pi = idx[keep], pi[keep]
        if len(idx) == 0:
            break
        u = ub[k][idx]
        cdf = pi.cumsum(-1)
        a = np.minimum((u[..., None] > cdf[..., None, :]).sum(-1), A - 1)
        rr = np.take_along_axis(r[idx], a, -1)
        adv = rr - rr.mean(-1, keepdims=True)
        g = (np.eye(A)[a] * adv[..., None]).sum(-2) / Gs
        n[idx] += 1
        upd = np.ones(len(idx), bool) if mode == "step" else g.reshape(len(idx), -1).any(1)
        skipped[idx[~upd]] += 1
        idx, g = idx[upd], g[upd]
        ad, sg = adam[idx], ~adam[idx]
        ia, isg = idx[ad], idx[sg]
        if len(isg):
            th[isg] += lr[isg, None, None] * g[sg]
        if len(ia):
            ga = g[ad]
            t[ia] += 1
            m[ia] = B1 * m[ia] + (1 - B1) * ga
            v[ia] = B2 * v[ia] + (1 - B2) * ga * ga
            tt = t[ia][:, None, None]
            mh = m[ia] / (1 - B1 ** tt)
            vh = v[ia] / (1 - B2 ** tt)
            th[ia] += lr[ia, None, None] * mh / (np.sqrt(vh) + eps[ia, None, None])
        it += 1
        if log and it % 20000 == 0:
            log(f"    G={Gs} {mode}: batch {it:,}, active {active.sum()}/{R}, {time.time() - t0:.0f}s")
    pi = U.softmax(th.reshape(-1, A)).reshape(R, P, A)
    s1 = pi[np.arange(R)[:, None], np.arange(P)[None], correct] / (pi * r).sum(-1)
    return dict(s1=s1, n=n, skipped=skipped, capped=n >= cap, iters=it, seconds=time.time() - t0)


def match_sgd(target, log=print):
    """Bisection on log(lr): sampled SGD median batches to 0.99 (G = 8, step, seeds 0-9) vs target."""
    cache = {}

    def med(lr):
        if lr not in cache:
            d = simulate([dict(seed=s, opt="sgd", lr=lr) for s in SEEDS], 8, "step")
            cache[lr] = float(np.median(d["n"]))
        return cache[lr]
    lo, hi = 1e-2, 1e-2
    while med(lo) < target:
        lo /= 4
    while med(hi) > target:
        hi *= 4
    for _ in range(30):
        mid = float(np.sqrt(lo * hi))
        if med(mid) > target:
            lo = mid
        else:
            hi = mid
    best = min(cache, key=lambda x: (abs(cache[x] - target), x))
    log(f"  target {target}: SGD lr {best:.6g} median {cache[best]} ({len(cache)} evaluations)")
    return best, cache[best], {f"{k:.6g}": v for k, v in sorted(cache.items())}


def step3_time():
    """Per group, time 2000 batches with all its runs active; worst case = every run to the 200k cap."""
    groups = [("sgd", Gs, mode) for Gs in GS for mode in MODES] + [("eps", 4, mode) for mode in MODES]
    tot = 0.0
    rows = []
    for kind, Gs, mode in groups:
        runs = ([dict(seed=s, opt="sgd", lr=1e-6) for _ in ADAM_LRS3 for s in SEEDS] if kind == "sgd" else
                [dict(seed=s, opt="adam", lr=1e-6, eps=e) for _ in ADAM_LRS3 for e in EPSS for s in SEEDS])
        d = simulate(runs, Gs, mode, cap=2000)
        per = d["seconds"] / 2000
        tot += per * CAP3
        rows.append(dict(kind=kind, G=Gs, mode=mode, runs=len(runs), s_per_batch_all_active=per,
                         worst_case_s=per * CAP3))
        print(f"  {kind} G={Gs} {mode}: {len(runs)} runs, {per * 1e3:.2f} ms/batch all active, worst case {per * CAP3 / 60:.1f} min")
    print(f"  worst case total (every run to the cap): {tot / 60:.1f} min")
    return dict(groups=rows, worst_case_total_s=tot)


def step3():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    timing = step3_time()
    eps_used = EPSS
    if timing["worst_case_total_s"] > 90 * 60:
        log("  worst case over 90 min; measuring the realistic time before cutting")
    sw = json.load(open(os.path.join(SWEEP, "resolve.json")))
    targets = {lr: float(np.median(next(c for c in sw["cells"] if c["mode"] == "step" and c["G"] == 8 and c["lr"] == lr)["n99"]))
               for lr in ADAM_LRS3}
    matched = {}
    for lr in ADAM_LRS3:
        sl, med, tried = match_sgd(targets[lr], log)
        matched[lr] = dict(adam_lr=lr, adam_median_batches_G8_step=targets[lr], sgd_lr=sl,
                           sgd_median_batches_G8_step=med, evaluations=tried)
    t_match = time.time() - t0
    pp = np.load(os.path.join(SWEEP, "per_problem.npz"))
    s0 = pp["share0"].ravel()
    n1, _ = nulls()
    W = boot_weights(np.random.default_rng(2024), True)
    pj = n1.project(W)
    sgd_cells, eps_cells, raw, checks = [], [], {}, []
    for Gs in GS:
        for mode in MODES:
            runs = [dict(seed=s, opt="sgd", lr=matched[lr]["sgd_lr"], adam_lr=lr) for lr in ADAM_LRS3 for s in SEEDS]
            d = simulate(runs, Gs, mode, log=log)
            for li, lr in enumerate(ADAM_LRS3):
                k = slice(li * NS, (li + 1) * NS)
                st = cell_stats(s0, d["s1"][k].ravel(), W, pj)
                raw[("sgd", Gs, mode, lr)] = st
                sgd_cells.append(dict(mode=mode, G=Gs, adam_lr=lr, sgd_lr=matched[lr]["sgd_lr"],
                                      batches_median=float(np.median(d["n"][k])), cap_frac=float(d["capped"][k].mean()),
                                      skipped_frac=float(d["skipped"][k].sum() / d["n"][k].sum()),
                                      **{q: ci(st[q]) for q in ("slope", "null", "diff", "drift", "var1")},
                                      tau=float(st["tau"][0]), null_clamped=bool(st["clamped"][0])))
            log(f"  SGD G={Gs} {mode}: {d['iters']:,} batches, {d['seconds']:.0f}s")
    for mode in MODES:
        runs = [dict(seed=s, opt="adam", lr=lr, eps=e) for lr in ADAM_LRS3 for e in EPSS for s in SEEDS]
        d = simulate(runs, 4, mode, log=log)
        for li, lr in enumerate(ADAM_LRS3):
            for ei, e in enumerate(eps_used):
                k = slice((li * len(EPSS) + ei) * NS, (li * len(EPSS) + ei + 1) * NS)
                s1 = d["s1"][k]
                if e == 1e-8:                                  # identical to the sweep's cell
                    ref = pp["share1"][MODES.index(mode), GS.index(4), LRS.index(lr)]
                    checks.append(dict(mode=mode, lr=lr, max_abs_diff_vs_sweep=float(np.abs(s1 - ref).max())))
                st = cell_stats(s0, s1.ravel(), W, pj)
                raw[("eps", mode, lr, e)] = st
                eps_cells.append(dict(mode=mode, G=4, lr=lr, eps=e, batches_median=float(np.median(d["n"][k])),
                                      cap_frac=float(d["capped"][k].mean()),
                                      **{q: ci(st[q]) for q in ("slope", "null", "diff", "drift", "var1")},
                                      tau=float(st["tau"][0]), null_clamped=bool(st["clamped"][0])))
        log(f"  eps G=4 {mode}: {d['iters']:,} batches, {d['seconds']:.0f}s")
    # P3
    s1j = load("step1_null.json")
    adam_diff = {(c["mode"], c["G"], c["lr"]): c["diff"] for c in s1j["cells"]}
    p3 = []
    for c in sgd_cells:
        ad = adam_diff[(c["mode"], c["G"], c["adam_lr"])]
        p3.append(dict(mode=c["mode"], G=c["G"], adam_lr=c["adam_lr"], sgd_diff=c["diff"], adam_diff=ad,
                       sgd_ci_gt0=bool(c["diff"][1] > 0), sgd_ge_adam=bool(c["diff"][0] >= ad[0])))
    n_ci, n_ge = sum(x["sgd_ci_gt0"] for x in p3), sum(x["sgd_ge_adam"] for x in p3)
    # P4
    p4 = []
    for mode in MODES:
        for lr in ADAM_LRS3:
            sl = [next(c for c in eps_cells if c["mode"] == mode and c["lr"] == lr and c["eps"] == e)["slope"][0] for e in eps_used]
            nondec = all(b >= a for a, b in zip(sl, sl[1:]))
            dd = raw[("eps", mode, lr, eps_used[-1])]["slope"] - raw[("sgd", 4, mode, lr)]["slope"]
            p4.append(dict(mode=mode, lr=lr, slopes=sl, non_decreasing=bool(nondec),
                           sgd_slope=ci(raw[("sgd", 4, mode, lr)]["slope"]),
                           largest_eps_minus_sgd=ci(dd), contains0=bool(dd_ci_contains0(dd))))
    n_nd, n_c0 = sum(x["non_decreasing"] for x in p4), sum(x["contains0"] for x in p4)
    out = dict(description="Step 3: sampled SGD at matched speed (P3) and sampled Adam eps sweep at G = 4 (P4).",
               config=dict(adam_lrs=ADAM_LRS3, eps=eps_used, eps_cut=[e for e in EPSS if e not in eps_used],
                           cap=CAP3, n_boot=B, boot_seed=2024,
                           matching="bisection on log(lr), SGD median batches to 0.99 at G = 8 step mode vs Adam's "
                                    "(resolve.json n99), seeds 0-9"),
               timing_estimate=timing, matched=list(matched.values()), sgd_cells=sgd_cells, eps_cells=eps_cells,
               eps1e8_reproduction=checks,
               P3=dict(cells=p3, n_sgd_ci_gt0=n_ci, n_sgd_ge_adam=n_ge, n=len(p3),
                       result="PASS" if n_ci == len(p3) and n_ge == len(p3) else "FAIL"),
               P4=dict(curves=p4, n_non_decreasing=n_nd, n_contains0=n_c0, n=len(p4),
                       result="PASS" if n_nd == len(p4) and n_c0 == len(p4) else "FAIL"),
               seconds=dict(matching=t_match, total=time.time() - t0))
    save("step3_optim.json", out)
    plot_step3(out)
    log(f"step3: P3 ci>0 {n_ci}/18, sgd>=adam {n_ge}/18 -> {out['P3']['result']}; "
        f"P4 nondec {n_nd}/6, contains0 {n_c0}/6 -> {out['P4']['result']}; {out['seconds']['total']:.0f}s")


def dd_ci_contains0(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return lo <= 0 <= hi


def plot_step3(o):
    plt = _mpl()
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for mi, mode in enumerate(MODES):
        for li, lr in enumerate(ADAM_LRS3):
            a = ax[mi, li]
            sg = [c for c in o["P3"]["cells"] if c["mode"] == mode and c["adam_lr"] == lr]
            x = np.array([c["G"] for c in sg], float)
            for key, lab, col, mk, dx in (("adam_diff", f"Adam lr {lr}", "#257de0", "o", 0.96),
                                          ("sgd_diff", "SGD at matched speed", "#f47230", "s", 1.04)):
                y = [c[key] for c in sg]
                a.errorbar(x * dx, [v[0] for v in y], yerr=[[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]],
                           color=col, marker=mk, ms=5, capsize=3, lw=2, label=lab)
            a.axhline(0, color="#888888", lw=0.8)
            a.set_xscale("log", base=2); a.set_xticks(GS); a.set_xticklabels(GS)
            a.set_title(f"{mode}: observed − null, Adam lr {lr}", loc="left", fontsize=8)
            a.legend(fontsize=7, frameon=False)
            if mi == 1:
                a.set_xlabel("G")
    fig.suptitle("Step 3a: sampled SGD vs sampled Adam at matched speed (source: step3_optim.json)", x=0.01, ha="left")
    _savefig(fig, "step3_sgd")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    cols = dict(zip(ADAM_LRS3, ["#257de0", "#f47230", "#00b894"]))
    mks = dict(zip(ADAM_LRS3, ["o", "s", "^"]))
    for mi, mode in enumerate(MODES):
        a = ax[mi]
        for c in o["P4"]["curves"]:
            if c["mode"] != mode:
                continue
            cs = [e for e in o["eps_cells"] if e["mode"] == mode and e["lr"] == c["lr"]]
            x = [e["eps"] for e in cs]
            a.plot(x, [e["slope"][0] for e in cs], color=cols[c["lr"]], marker=mks[c["lr"]], ms=5, lw=2,
                   label=f"Adam lr {c['lr']}")
            a.fill_between(x, [e["slope"][1] for e in cs], [e["slope"][2] for e in cs], color=cols[c["lr"]], alpha=0.12, lw=0)
            a.plot(x, [e["diff"][0] for e in cs], color=cols[c["lr"]], ls=":", lw=1.5)
            a.axhline(c["sgd_slope"][0], color=cols[c["lr"]], ls="--", lw=1.2, label=f"SGD matched to lr {c['lr']}")
        a.set_xscale("log"); a.set_xlabel("Adam ε")
        a.set_title(f"{mode}: slope vs ε, G = 4 (dotted: observed − null)", loc="left", fontsize=8)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("Step 3b: sampled Adam ε sweep, G = 4 (source: step3_optim.json)", x=0.01, ha="left")
    _savefig(fig, "step3_eps")
    plt.close(fig)


def sec_p3(o):
    L = [f"**{o['P3']['result']}.** Rule: in all 18 matched cells, SGD (observed − null) CI > 0 and SGD (observed − null) ≥ "
         f"Adam's. SGD CI > 0 in {o['P3']['n_sgd_ci_gt0']}/{o['P3']['n']}; SGD ≥ Adam in {o['P3']['n_sgd_ge_adam']}/{o['P3']['n']}. "
         "Source: `step3_optim.json` → `P3`.", "", "![step 3a](step3_sgd.png)", "",
         f"Speed matching ({o['config']['matching']}; source: `step3_optim.json` → `matched`):", "",
         "| Adam lr | Adam median batches | SGD lr | SGD median batches |", "|---|---|---|---|"]
    for x in o["matched"]:
        L.append(f"| {x['adam_lr']} | {x['adam_median_batches_G8_step']:.1f} | {x['sgd_lr']:.6g} | {x['sgd_median_batches_G8_step']:.1f} |")
    L += ["", "| mode | G | Adam lr | SGD median batches | SGD cap frac | SGD slope | SGD observed − null [95% CI] | Adam observed − null [95% CI] |",
          "|---|---|---|---|---|---|---|---|"]
    for c, p in zip(o["sgd_cells"], o["P3"]["cells"]):
        L.append(f"| {c['mode']} | {c['G']} | {c['adam_lr']} | {c['batches_median']:.1f} | {c['cap_frac']:.2f} | {f3(c['slope'][0])} | "
                 f"{fci(p['sgd_diff'])} | {fci(p['adam_diff'])} |")
    L += ["", "Adam's observed − null is from `step1_null.json` (same bootstrap seed and null draws)."]
    return L


def sec_p4(o):
    L = [f"**{o['P4']['result']}.** Rule: for each (lr, mode), slope non-decreasing in ε, and the CI of (slope at ε = "
         f"{o['config']['eps'][-1]:g} − matched SGD slope, G = 4) contains 0. Non-decreasing: {o['P4']['n_non_decreasing']}/{o['P4']['n']}; "
         f"CI contains 0: {o['P4']['n_contains0']}/{o['P4']['n']}. Source: `step3_optim.json` → `P4`.", "",
         "![step 3b](step3_eps.png)", "",
         f"ε points run: {', '.join(f'{e:g}' for e in o['config']['eps'])}; cut: "
         f"{', '.join(f'{e:g}' for e in o['config']['eps_cut']) or 'none'} (worst-case time estimate "
         f"{o['timing_estimate']['worst_case_total_s'] / 60:.1f} min, source: `step3_optim.json` → `timing_estimate`).", "",
         "| mode | Adam lr | ε | median batches | cap frac | slope [95% CI] | observed − null [95% CI] |", "|---|---|---|---|---|---|---|"]
    for c in o["eps_cells"]:
        L.append(f"| {c['mode']} | {c['lr']} | {c['eps']:g} | {c['batches_median']:.1f} | {c['cap_frac']:.2f} | {fci(c['slope'])} | {fci(c['diff'])} |")
    L += ["", "| mode | Adam lr | slope at largest ε − SGD slope [95% CI] | SGD slope (G = 4) |", "|---|---|---|---|"]
    for c in o["P4"]["curves"]:
        L.append(f"| {c['mode']} | {c['lr']} | {fci(c['largest_eps_minus_sgd'])} | {fci(c['sgd_slope'])} |")
    L += ["", "ε = 1e-8 reproduces the sweep's G = 4 cells: largest |share − `per_problem.npz`| = "
          f"{max(x['max_abs_diff_vs_sweep'] for x in o['eps1e8_reproduction'])} (source: `step3_optim.json` → `eps1e8_reproduction`)."]
    return L


SECTION["P3"] = sec_p3
SECTION["P4"] = sec_p4


# ----------------------------------------------------------------------------- step 4
RES_BINS = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0001]


def binned_slope(s0, se, W):
    """Among resolved problems (se > 0.99 or < 0.01): per start bin, P(locked-correct) - mean start share;
    count-weighted LS slope of that excess on the bin's mean start share, for every bootstrap row."""
    res = ((se > 0.99) | (se < 0.01)).astype(float)
    lc = (se > 0.99).astype(float)
    nb, xb, yb = [], [], []
    for lo, hi in zip(RES_BINS[:-1], RES_BINS[1:]):
        m = res * ((s0 >= lo) & (s0 < hi))
        n_ = W @ m
        with np.errstate(invalid="ignore", divide="ignore"):
            xb.append(np.where(n_ > 0, (W @ (m * s0)) / n_, 0)); yb.append(np.where(n_ > 0, (W @ (m * (lc - s0))) / n_, 0))
        nb.append(n_)
    nb, xb, yb = (np.stack(z, 1) for z in (nb, xb, yb))
    xm = (nb * xb).sum(1) / nb.sum(1)
    ym = (nb * yb).sum(1) / nb.sum(1)
    slope = (nb * (xb - xm[:, None]) * (yb - ym[:, None])).sum(1) / (nb * (xb - xm[:, None]) ** 2).sum(1)
    wr = W * res
    Ex, Ey = (wr @ s0) / wr.sum(1), (wr @ (lc - s0)) / wr.sum(1)
    ols = ((wr @ (s0 * (lc - s0))) / wr.sum(1) - Ex * Ey) / ((wr @ (s0 * s0)) / wr.sum(1) - Ex * Ex)
    bins = [dict(lo=lo, hi=min(hi, 1.0), n=int(round(nb[0, i] * N)), mean_start=float(xb[0, i]),
                 lc_minus_start=float(yb[0, i])) for i, (lo, hi) in enumerate(zip(RES_BINS[:-1], RES_BINS[1:]))]
    return slope, ols, bins


def step4a(log):
    import stepsize_resolve as SR
    t0 = time.time()
    sw = json.load(open(os.path.join(SWEEP, "resolve.json")))
    qual = [c for c in sw["cells"] if c["resolved_frac"] >= 0.9]
    W = boot_weights(np.random.default_rng(2024), True)
    cells, checks = [], []
    for mode, Gs in sorted({(c["mode"], c["G"]) for c in qual}, key=lambda x: (x[0] != "step", x[1])):
        d = SR.run_stack(Gs, mode, log=log)
        for c in [c for c in qual if c["mode"] == mode and c["G"] == Gs]:
            k = [i for i, (l, _) in enumerate(d["runs"]) if l == c["lr"]]
            s0, se = d["s0"][k].ravel(), d["s_end"][k].ravel()
            res = (se > 0.99) | (se < 0.01)
            chk = dict(mode=mode, G=Gs, lr=c["lr"],
                       resolved_frac_equal=bool(float(res.mean()) == c["resolved_frac"]),
                       n_resolved_equal=bool(int(res.sum()) == c["n_resolved"]),
                       cap_frac_equal=bool(float(np.mean(d["n_res"][k] < 0)) == c["cap_frac"]),
                       lc_minus_start_abs_diff=abs(float(((se > 0.99) - s0)[res].mean()) - c["lc_given_res_minus_start"][0]))
            checks.append(chk)
            sl, ols, bins = binned_slope(s0, se, W)
            cells.append(dict(mode=mode, G=Gs, lr=c["lr"], resolved_frac=float(res.mean()), cap_frac=c["cap_frac"],
                              binned_slope=ci(sl), ols_slope=ci(ols), bins=bins, ci_gt0=bool(ci(sl)[1] > 0)))
            log(f"  {mode} G={Gs} lr={c['lr']}: binned slope {fci(ci(sl))}, check {chk}")
    n_pos = sum(c["ci_gt0"] for c in cells)
    return dict(cells=cells, checks=checks, n_ci_gt0=n_pos, n=len(cells),
                result="PASS" if n_pos == len(cells) else "FAIL", seconds=time.time() - t0)


def step4b(log):
    import tier_a_u5b as U5B
    t0 = time.time()
    ref = json.load(open(os.path.join(HERE, "results", "tier_a_u5b.json")))["summary"]["Adam-exact"]
    eps = 1e-8
    per, s0a, s1a, lens = [], [], [], []
    crossings, crossings_lit = [], []
    min_sv_over_eps, min_lit_over_eps = np.inf, np.inf
    drift_before = []
    for seed in SEEDS:
        theta, correct, r = U.u5_env(seed)
        th = theta.copy()
        opt = U.Adam(th.shape)
        acc = r > 0
        idx = np.arange(P)
        sv_w, lit_w, shares = [], [], []
        n = 0
        while n < U5B.MAX_UPDATES:
            pi = U.softmax(th)
            if ((pi * r).sum(1) >= U5B.MASS).all():
                break
            th += opt.step(U.exact_grad(th, r))
            n += 1
            pi_now = U.softmax(th)
            ash = pi_now * acc / (pi_now * acc).sum(1, keepdims=True)
            w = np.argmin(np.where(acc, pi_now, np.inf), 1)                       # minority accepted answer
            sv = np.sqrt(opt.v / (1 - opt.b2 ** opt.t))[idx, w]
            sv_w.append(sv); lit_w.append(ash[idx, w] * sv); shares.append(ash)
        sv_w, lit_w = np.array(sv_w), np.array(lit_w)
        min_sv_over_eps = min(min_sv_over_eps, float(sv_w.min() / eps))
        min_lit_over_eps = min(min_lit_over_eps, float(lit_w.min() / eps))
        for i in range(P):
            c1 = np.flatnonzero(sv_w[:, i] < 10 * eps); c2 = np.flatnonzero(lit_w[:, i] < 10 * eps)
            if len(c1):
                crossings.append(dict(seed=seed, problem=i, step=int(c1[0]) + 1))
            if len(c2):
                crossings_lit.append(dict(seed=seed, problem=i, step=int(c2[0]) + 1))
        s0a.append(correct_share(theta, r, correct)); s1a.append(correct_share(th, r, correct)); lens.append(n)
    s0a, s1a = np.concatenate(s0a), np.concatenate(s1a)
    d = s1a - s0a
    repro = dict(updates_equal=lens == ref["updates"], share1_mean_equal=float(s1a.mean()) == ref["share1_mean"],
                 share0_mean_equal=float(s0a.mean()) == ref["share0_mean"])
    if not crossings:
        p5 = dict(result="NOT RUN", reason="no problem's minority sqrt(v-hat) fell below 10 eps within the run")
    else:
        p5 = dict(result="UNDECIDED", reason="crossings occurred; drift test not implemented for this case")
    return dict(run_lengths=lens, mean_final_minus_start=repr(float(d.mean())), max_abs_final_minus_start=repr(float(np.abs(d).max())),
                share0_mean=repr(float(s0a.mean())), share1_mean=repr(float(s1a.mean())), reproduction=repro,
                threshold=10 * eps, n_problems_crossing=len(crossings), first_crossings=crossings[:20],
                n_problems_crossing_literal_product=len(crossings_lit), first_crossings_literal=crossings_lit[:20],
                min_sqrt_vhat_w_over_eps=min_sv_over_eps, min_literal_product_over_eps=min_lit_over_eps,
                P5=p5, seconds=time.time() - t0)


def step4():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    b = step4b(log)
    log(f"  U5b exact Adam: lengths {b['run_lengths']}, mean d {b['mean_final_minus_start']}, crossings {b['n_problems_crossing']}, "
        f"literal {b['n_problems_crossing_literal_product']}, min sqrt(vhat_w)/eps {b['min_sqrt_vhat_w_over_eps']:.4g}, repro {b['reproduction']}")
    a = step4a(log)
    out = dict(description="Step 4: P(locked-correct | start bin) at resolution from re-run RESOLVE cells (P6); "
                           "U5b exact-Adam replay with sqrt(v-hat) of the minority accepted answer (P5).",
               config=dict(res_bins=RES_BINS, n_boot=B, boot_seed=2024, qualifying="resolve.json resolved_frac >= 0.9"),
               P6=a, P5=b, seconds=time.time() - t0)
    save("step4_resolve_exact.json", out)
    plot_step4(out)
    log(f"step4: P6 {a['n_ci_gt0']}/{a['n']} -> {a['result']}; P5 {b['P5']['result']}; {out['seconds']:.0f}s")


def plot_step4(o):
    plt = _mpl()
    cs = o["P6"]["cells"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mi, mode in enumerate(MODES):
        a = ax[mi]
        for g in GS:
            sub = [c for c in cs if c["mode"] == mode and c["G"] == g]
            if not sub:
                continue
            x = np.array([c["lr"] for c in sub])
            y = [c["binned_slope"] for c in sub]
            a.errorbar(x * {4: 0.94, 8: 1.0, 16: 1.06}[g], [v[0] for v in y], yerr=[[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]],
                       color=COLORS[g], marker=MARKERS[g], ms=5, capsize=3, lw=0, elinewidth=1.5, label=f"G = {g}")
        a.axhline(0, color="#888888", lw=0.8)
        a.set_xscale("log"); a.set_xlabel("Adam learning rate")
        a.set_title(f"{mode}: binned slope of P(locked-correct) − start, at resolution", loc="left", fontsize=8)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("Step 4a: cells with ≥ 90% of problems resolved (source: step4_resolve_exact.json)", x=0.01, ha="left")
    _savefig(fig, "step4_resolution")
    plt.close(fig)


def sec_p5(o):
    b = o["P5"]
    L = [f"**{b['P5']['result']}.** {b['P5']['reason']}. Source: `step4_resolve_exact.json` → `P5`.", "",
         f"- U5b exact-Adam replay reproduces `experiments/tier_a/results/tier_a_u5b.json`: {b['reproduction']}.",
         f"- Run lengths per seed: {b['run_lengths']}.",
         f"- Mean correct share start {b['share0_mean']} → end {b['share1_mean']}; mean (final − start) = {b['mean_final_minus_start']}; "
         f"largest |final − start| over the 200 problems = {b['max_abs_final_minus_start']}.",
         f"- Threshold 10·ε = {b['threshold']:g}. Problems whose minority √v̂_w fell below it: {b['n_problems_crossing']}/200 "
         f"(smallest √v̂_w / ε reached anywhere: {b['min_sqrt_vhat_w_over_eps']:.4g}). With the literal product s_w·√v̂_w: "
         f"{b['n_problems_crossing_literal_product']}/200 (smallest product / ε: {b['min_literal_product_over_eps']:.4g}).",
         "", "No figure: there is no post-crossing segment to plot."]
    return L


def sec_p6(o):
    a = o["P6"]
    L = [f"**{a['result']}.** Rule: binned-slope CI > 0 in every cell with ≥ 90% resolved. CI > 0 in {a['n_ci_gt0']}/{a['n']}. "
         "Source: `step4_resolve_exact.json` → `P6`.", "", "![step 4a](step4_resolution.png)", "",
         "Bins of start share: [0, 0.2), [0.2, 0.35), [0.35, 0.5), [0.5, 0.7), [0.7, 1]. Each bin cell is P(locked-correct) − mean start "
         "share among resolved problems in that bin (n).", "",
         "| mode | G | lr | resolved | binned slope [95% CI] | unbinned OLS slope [95% CI] | [0, .2) | [.2, .35) | [.35, .5) | [.5, .7) | [.7, 1] |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in a["cells"]:
        bs = " | ".join("—" if x["n"] == 0 else f"{x['lc_minus_start']:+.3f} ({x['n']})" for x in c["bins"])
        L.append(f"| {c['mode']} | {c['G']} | {c['lr']} | {c['resolved_frac']:.3f} | {fci(c['binned_slope'])} | {fci(c['ols_slope'])} | {bs} |")
    ok = all(x["resolved_frac_equal"] and x["n_resolved_equal"] and x["cap_frac_equal"] for x in a["checks"])
    L += ["", f"Reproduction of `results/stepsize_sweep/resolve.json` (resolved fraction, resolved count, cap fraction equal in every "
          f"cell: {'yes' if ok else 'no'}; largest |P(LC | resolved) − start difference| = "
          f"{max(x['lc_minus_start_abs_diff'] for x in a['checks']):.3g}). Source: `step4_resolve_exact.json` → `P6.checks`."]
    return L


SECTION["P5"] = sec_p5
SECTION["P6"] = sec_p6


# ----------------------------------------------------------------------------- README
def f3(x):
    return f"{x:+.3f}"


def fci(c):
    return f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"


def write_readme():
    s1, s2, s3, s4 = (load(f) for f in ("step1_null.json", "step2_snr.json", "step3_optim.json", "step4_resolve_exact.json"))
    L = ["# Mechanism study: why sampled Adam drifts rich-get-richer", "",
         "Generated by `experiments/tier_a/mechanism.py readme` from the JSON files in this folder. "
         "Predictions and decision rules: `PREDICTIONS.md` (committed before any run, not edited since). "
         "Every number below names the file it comes from.", ""]
    stopped = s1 is not None and s1["P1"]["result"] == "FAIL"
    # ---- P1
    L += ["## P1 (SNR): (observed − null) slope shrinks monotonically as G goes 4 → 8 → 16 at every lr/mode", ""]
    if s1 is None:
        L += ["**NOT RUN.**", ""]
    else:
        c = s1["counts"]
        L += [f"**{s1['P1']['result']}.** Deciding number: {s1['P1']['n_decreasing']}/{s1['P1']['n_pairs']} (lr, mode) pairs "
              "have diff_4 > diff_8 > diff_16 (rule: all 18). Source: `step1_null.json` → `P1`.", "",
              "![step 1](step1_null.png)", "",
              "### Step 1a: null slope and observed − null per cell", "",
              f"Source: `step1_null.json`. Null slope sign: negative in {c['null_negative']}/{c['n_cells']} cells, positive in "
              f"{c['null_positive']}/{c['n_cells']}. **Difference CI > 0 in {c['diff_ci_gt0_new']}/{c['n_cells']}** "
              f"(new bootstrap; {c['diff_ci_gt0_old']}/{c['n_cells']} with the old seed-only bootstrap). Observed slope CI > 0 "
              f"in {c['slope_ci_gt0_new']}/{c['n_cells']}. Cells where the observed spread exceeded what the null can reach "
              f"(τ clamped): {c['null_clamped']}. Null Monte Carlo error (largest |null slope, draw set 9001 − set 9002| "
              f"over cells): {s1['null_mc_error_max']:.4f}.", "",
              "| mode | G | lr | τ (null) | observed slope [95% CI] | null slope | observed − null [95% CI] |",
              "|---|---|---|---|---|---|---|"]
        for x in s1["cells"]:
            L.append(f"| {x['mode']} | {x['G']} | {x['lr']} | {x['tau']:.3f} | {fci(x['slope'])} | {f3(x['null'][0])} | {fci(x['diff'])} |")
        L += ["", "Per (lr, mode), observed − null by G (source: `step1_null.json` → `P1.pairs`):", "",
              "| mode | lr | G = 4 | G = 8 | G = 16 | 4 > 8 > 16 |", "|---|---|---|---|---|---|"]
        for p in s1["P1"]["pairs"]:
            L.append(f"| {p['mode']} | {p['lr']} | {f3(p['diff_G4'])} | {f3(p['diff_G8'])} | {f3(p['diff_G16'])} | "
                     f"{'yes' if p['decreasing'] else 'no'} |")
        L += ["", "### Step 1b: bootstrap switched to problems clustered by seed", "",
              "Old: resample the 10 seeds (all 20 problems of each drawn seed). New: resample the 10 seeds, then the 20 "
              "problems within each drawn seed. CI width ratio new / old over the 54 cells (source: `step1_null.json` → `widths`):", "",
              "| statistic | median width old | median width new | ratio new/old: median (min–max) |", "|---|---|---|---|"]
        for k, w in s1["widths"].items():
            L.append(f"| {k} | {w['old_width_median']:.4f} | {w['new_width_median']:.4f} | "
                     f"{w['ratio_median']:.2f} ({w['ratio_min']:.2f}–{w['ratio_max']:.2f}) |")
        L.append("")
    for name, title, data in [("P2", "P2 (SNR, direct): |m̂|/√v̂ larger for the majority accepted answer, gap shrinks with G", s2),
                              ("P3", "P3 (SGD): sampled SGD slope above null, at least as large as sampled Adam's at matched speed", s3),
                              ("P4", "P4 (eps): at G = 4, slope rises smoothly with ε and saturates near the SGD slope", s3),
                              ("P5", "P5 (exact Adam + eps): shares constant until the minority's √v̂ reaches ~ε, then drift to majority", s4),
                              ("P6", "P6 (resolution): binned slope at resolution stays positive", s4)]:
        L += [f"## {title}", ""]
        if data is None or name not in data:
            why = " P1 failed, so steps 2–4 were not run (rule in `PREDICTIONS.md`)." if stopped else ""
            L += [f"**NOT RUN.**{why}", ""]
        else:
            L += SECTION[name](data) + [""]
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(L) + "\n")




if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "readme"
    {"step1": step1, "step2": step2, "step3": step3, "step3time": step3_time, "step4": step4, "readme": lambda: None}[cmd]()
    write_readme()

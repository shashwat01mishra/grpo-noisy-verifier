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
    {"step1": step1, "step2": step2, "readme": lambda: None}[cmd]()
    write_readme()

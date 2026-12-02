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

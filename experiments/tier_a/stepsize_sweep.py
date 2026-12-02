"""
Step-size sweep on the tabular GRPO testbed with fixed false accepts (U5/U5b's testbed), sampled Adam.

Grid: Adam lr in LRS x group size G in {4, 8, 16} x seeds 0-9, run twice:
  mode "step": Adam steps on every update, including when every advantage in the batch is 0
               (the tabular code's existing behaviour: momentum keeps moving the policy);
  mode "skip": if every advantage in the batch (all 20 problems' groups) is 0, the Adam step is
               skipped entirely (t, m, v untouched), as in experiments/pilot/core.py train_step
               (`if order and not nan: opt.step()`).

Everything else is U5b's (imported from tier_a_i4_u5.py): testbed and false-accept draw (u5_env),
reward = verdict, full-mean baseline (sampled_grad), Adam betas (0.9, 0.999), eps 1e-8, sampling
stream default_rng(50_000 + seed). Stop rule (U5b's): accepted mass >= 0.99 on every problem of
the seed, or CAP sampled batches. In "skip" mode a skipped batch still counts toward CAP.

Per problem, at the end of its run:
  correct share = P(correct) / P(accepted)
  locked-correct: share > 0.99; locked-wrong: share < 0.01; otherwise unresolved.
Panels (one line per G, 95% CI from a bootstrap over seeds, 20 problems per seed):
  A  mean final correct share
  B  P(locked-correct) - mean starting share  (0 = what a fair winner-take-all race gives)
  C  P(locked-wrong)

Check: mode "step", G = 8, lr = 0.05 is exactly U5b's Adam-G8 arm, so it must reproduce
results_u5b.md (updates 226-277, mean share 0.310 -> 0.294, 42.5% of shares < 0.05 or > 0.95).

Run:  ../l1/.venv/bin/python stepsize_sweep.py   (writes ../../results/stepsize_sweep/)
"""
import json
import os
import time

import numpy as np

import tier_a_i4_u5 as U

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "stepsize_sweep")
LRS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
GS = [4, 8, 16]
MODES = ["step", "skip"]
SEEDS = U.SEEDS
CAP = 20000
MASS = 0.99
LOCK_HI, LOCK_LO = 0.99, 0.01
N_BOOT = 10000


def run(lr, Gs, seed, mode):
    theta, correct, r = U.u5_env(seed)
    th = theta.copy()
    rng = np.random.default_rng(50_000 + seed)
    opt = U.Adam(th.shape, lr=lr)
    n = skipped = 0
    while n < CAP:
        if ((U.softmax(th) * r).sum(1) >= MASS).all():
            break
        g = U.sampled_grad(th, r, Gs, rng)
        n += 1
        if mode == "skip" and not g.any():
            skipped += 1
            continue
        th += opt.step(g)
    pi0, pi1 = U.softmax(theta), U.softmax(th)
    idx = np.arange(len(correct))
    share0 = pi0[idx, correct] / (pi0 * r).sum(1)
    share1 = pi1[idx, correct] / (pi1 * r).sum(1)
    return dict(share0=share0, share1=share1, acc_mass=(pi1 * r).sum(1), n=n, skipped=skipped, capped=n >= CAP)


def boot_ci(per_seed, rng):
    """per_seed: (n_seeds, n_problems). Mean over all problems; percentile CI resampling seeds."""
    x = np.asarray(per_seed, float)
    b = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean((1, 2))
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rng_b = np.random.default_rng(12345)
    cells = []
    share1_all = np.zeros((len(MODES), len(GS), len(LRS), len(SEEDS), U.TA.P))
    for mode in MODES:
        for Gs in GS:
            for lr in LRS:
                tc = time.time()
                runs = [run(lr, Gs, s, mode) for s in SEEDS]
                s0 = np.array([x["share0"] for x in runs])
                s1 = np.array([x["share1"] for x in runs])
                share1_all[MODES.index(mode), GS.index(Gs), LRS.index(lr)] = s1
                lc, lw = s1 > LOCK_HI, s1 < LOCK_LO
                ns = [x["n"] for x in runs]
                cells.append(dict(
                    mode=mode, G=Gs, lr=lr,
                    share0_mean=float(s0.mean()),
                    share1=boot_ci(s1, rng_b),
                    excess_locked_correct=boot_ci(lc.astype(float) - s0, rng_b),
                    locked_correct=boot_ci(lc, rng_b),
                    locked_wrong=boot_ci(lw, rng_b),
                    unresolved_frac=float((~lc & ~lw).mean()),
                    cap_frac=float(np.mean([x["capped"] for x in runs])),
                    updates_min=int(min(ns)), updates_max=int(max(ns)), updates_mean=float(np.mean(ns)),
                    skipped_frac=float(sum(x["skipped"] for x in runs) / sum(ns)),
                    min_acc_mass=float(min(x["acc_mass"].min() for x in runs)),
                    seconds=time.time() - tc))
                c = cells[-1]
                print(f"{mode:4s} G={Gs:2d} lr={lr:<6} share1={c['share1'][0]:.3f} "
                      f"excessLC={c['excess_locked_correct'][0]:+.3f} LW={c['locked_wrong'][0]:.3f} "
                      f"unres={c['unresolved_frac']:.3f} cap={c['cap_frac']:.1f} "
                      f"upd={c['updates_min']}-{c['updates_max']} skip={c['skipped_frac']:.3f} "
                      f"{c['seconds']:.1f}s", flush=True)
    out = dict(config=dict(lrs=LRS, Gs=GS, modes=MODES, seeds=SEEDS, cap=CAP, mass=MASS, lock_hi=LOCK_HI,
                           lock_lo=LOCK_LO, n_boot=N_BOOT, p_false=U.P_FALSE, adam_betas=[0.9, 0.999], adam_eps=1e-8),
               cells=cells, runtime_s=time.time() - t0)
    with open(os.path.join(OUT, "stepsize_sweep.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(os.path.join(OUT, "per_problem.npz"), share0=s0, share1=share1_all,
                        modes=np.array(MODES), Gs=np.array(GS), lrs=np.array(LRS))
    report(out)
    print(f"total {out['runtime_s']:.1f}s")


COLORS = {4: "#257de0", 8: "#f47230", 16: "#00b894"}   # reference palette slots 1-3
MARKERS = {4: "o", 8: "s", 16: "^"}


def plot(o):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("share1", "A  Mean final correct share\n(correct / accepted mass)"),
              ("excess_locked_correct", "B  P(locked-correct) − mean start share"),
              ("locked_wrong", "C  P(locked-wrong)")]
    titles = {"step": "Adam steps on all-zero batches (tabular default)",
              "skip": "Adam skips all-zero batches (as in pilot)"}
    fig, ax = plt.subplots(3, 2, figsize=(11, 10.5), sharex=True, sharey="row")
    for j, mode in enumerate(MODES):
        for i, (key, ylab) in enumerate(panels):
            a = ax[i, j]
            for Gs in GS:
                cs = sorted((c for c in o["cells"] if c["mode"] == mode and c["G"] == Gs), key=lambda c: c["lr"])
                x = [c["lr"] for c in cs]
                m = [c[key][0] for c in cs]
                lo = [c[key][1] for c in cs]
                hi = [c[key][2] for c in cs]
                a.fill_between(x, lo, hi, color=COLORS[Gs], alpha=0.15, linewidth=0)
                a.plot(x, m, color=COLORS[Gs], lw=2, marker=MARKERS[Gs], ms=6,
                       markeredgecolor="white", markeredgewidth=1, label=f"G = {Gs}")
            if key == "share1":
                s0 = o["cells"][0]["share0_mean"]
                a.axhline(s0, color="#888888", lw=1, ls="--")
                a.text(x[0], s0, " start", va="bottom", fontsize=8, color="#555555")
            if key == "excess_locked_correct":
                a.axhline(0, color="#888888", lw=1, ls="--")
            a.set_xscale("log")
            a.grid(True, color="#e6e6e6", lw=0.8)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color("#bbbbbb")
            a.tick_params(colors="#444444", labelsize=9)
            if j == 0:
                a.set_ylabel(ylab, fontsize=10, color="#222222")
            if i == 0:
                a.set_title(titles[mode], fontsize=11, color="#222222")
            if i == 2:
                a.set_xlabel("Adam learning rate (log scale)", fontsize=10, color="#222222")
    ax[0, 0].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle("Sampled Adam on the fixed-false-accept testbed: 20 problems × 10 seeds per point, "
                 "95% CI bootstrapped over seeds", fontsize=11, color="#222222")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"stepsize_sweep.{ext}"), dpi=160)
    plt.close(fig)


def write_md(o, D):
    c0 = o["config"]
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    f3s = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    L = ["# Step-size sweep: sampled Adam on the fixed-false-accept testbed", "",
         "Generated by `experiments/tier_a/stepsize_sweep.py`. Plot: `stepsize_sweep.png` / `.pdf`. Raw: `stepsize_sweep.json`.", "",
         "## Setting", "",
         f"- U5b's testbed: 20 problems × 8 answers, pilot theta init, seeds 0–9. Each wrong answer is a fixed false accept "
         f"with probability {c0['p_false']} (at least one per problem). Reward = verdict; full-mean baseline; sampled groups of G.",
         "- Adam betas (0.9, 0.999), eps 1e-8. Sampling stream `default_rng(50_000 + seed)`, the same for every lr, G and mode.",
         f"- Stop: accepted mass ≥ {c0['mass']} on every problem of the seed, or {c0['cap']:,} sampled batches (the cap).",
         "- **step**: Adam steps even when every advantage in the batch is 0 (momentum keeps moving the policy).",
         "- **skip**: when every advantage in the batch (all 20 groups) is 0, no Adam step (t, m, v untouched), "
         "as in `experiments/pilot/core.py` `train_step`. Skipped batches count toward the cap.",
         f"- Per problem at the end: correct share = P(correct) / P(accepted); locked-correct if > {c0['lock_hi']}, "
         f"locked-wrong if < {c0['lock_lo']}, else unresolved.",
         "- B = P(locked-correct) − mean starting share. 0 is what a fair race gives: each problem locks onto the correct answer "
         "with probability equal to its starting share.",
         f"- 95% CI: percentile bootstrap over the 10 seeds ({c0['n_boot']:,} resamples, problems kept together within a seed). "
         "With 10 clusters these intervals are somewhat too narrow.", "",
         "## Read this first", ""]
    cs = o["cells"]
    L += [f"- **The stop rule ends runs before the correct shares resolve.** Across all {len(cs)} cells, P(locked-correct) is at most "
          f"{max(c['locked_correct'][0] for c in cs):.3f} and the unresolved fraction is between {min(c['unresolved_frac'] for c in cs):.3f} "
          f"and {max(c['unresolved_frac'] for c in cs):.3f}. So panel B is about −(mean start share) in every cell by construction: it "
          "measures how far the race has got when false accepts reach 0.99 of the mass, not who wins it.",
          f"- Runs that hit the {c0['cap']:,} cap: at most {max(c['cap_frac'] for c in cs):.0%} in any cell (per-cell values in the tables).",
          panel_c_text(o, D), "",
          ""]
    L += drift_md(D)
    L += ["## Classification at the 0.99 stop (panels B, C)", ""]
    for mode in MODES:
        L += [f"### Mode: {mode}", "",
              "| G | lr | A: mean final share | B: P(locked-correct) − start share | C: P(locked-wrong) | unresolved | runs at cap | updates (min–max) | skipped batches |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in o["cells"]:
            if c["mode"] != mode:
                continue
            L.append(f"| {c['G']} | {c['lr']} | {f3(c['share1'])} | {f3s(c['excess_locked_correct'])} | {f3(c['locked_wrong'])} | "
                     f"{c['unresolved_frac']:.3f} | {c['cap_frac']:.0%} | {c['updates_min']:,}–{c['updates_max']:,} | {c['skipped_frac']:.1%} |")
        L.append("")
    L.append(f"Mean starting correct share: {o['cells'][0]['share0_mean']:.3f}. Runtime: {o['runtime_s']:.1f} s on CPU (Apple M5).")
    L += ["", f"Plots: `stepsize_sweep.png` (panels A–C), `stepsize_sweep_hist_step.png`, `stepsize_sweep_hist_skip.png` (+ `.pdf`). "
          "Per-problem start and final shares: `per_problem.npz`. Rebuild plots and this file without simulating: "
          "`python stepsize_sweep.py --report`."]
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def boot_stat(stat, xs, rng):
    """stat(*arrays) on (n_seeds, n_problems) arrays; percentile 95% CI resampling seeds."""
    n = len(xs[0])
    b = [stat(*(x[i] for x in xs)) for i in rng.integers(0, n, (N_BOOT, n))]
    return float(stat(*xs)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def drift_stats(pp):
    """Main analysis at the 0.99 stop. Neutral drift (the correct share a martingale) predicts
    mean(final - start) = 0, and var(final) = var(start) + E[(final - start)^2], which can grow up
    to var(start) + E[start(1 - start)] (every problem resolved to 0 or 1). rho = E[(final - start)^2]
    / E[start(1 - start)] is the fraction of that maximal spread reached."""
    s0 = pp["share0"]
    rng = np.random.default_rng(777)
    rows = []
    for mi, mode in enumerate(MODES):
        for gi, Gs in enumerate(GS):
            for li, lr in enumerate(LRS):
                s1 = pp["share1"][mi, gi, li]
                rows.append(dict(
                    mode=mode, G=Gs, lr=lr,
                    drift=boot_stat(lambda a, b: (b - a).mean(), (s0, s1), rng),
                    var1=boot_stat(lambda b: b.var(), (s1,), rng),
                    slope=boot_stat(slope_fn, (s0, s1), rng),
                    rho=float(((s1 - s0) ** 2).mean() / (s0 * (1 - s0)).mean())))
    binned = []
    for mi, mode in enumerate(MODES):
        for lr in HIST_LRS:
            for gi, Gs in enumerate(GS):
                s1 = pp["share1"][mi, gi, LRS.index(lr)]
                cells = []
                for lo, hi in zip(BINS[:-1], BINS[1:]):
                    m = (s0 >= lo) & (s0 < hi)
                    cells.append((int(m.sum()), float((s1 - s0)[m].mean())))
                binned.append(dict(mode=mode, lr=lr, G=Gs, cells=cells))
    return dict(rows=rows, binned=binned, var0=float(s0.var()), mean0=float(s0.mean()),
                max_neutral_var=float(s0.var() + (s0 * (1 - s0)).mean()))


BINS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0001]


def slope_fn(a, b):
    """OLS slope of (final - start) on start. Neutral drift: E[final - start | start] = 0, so slope 0."""
    x, y = a.ravel(), (b - a).ravel()
    xc = x - x.mean()
    return (xc * (y - y.mean())).sum() / (xc * xc).sum()


HIST_LRS = [0.05, 0.5]


def plot_hist(pp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s0 = pp["share0"].ravel()
    bins = np.linspace(0, 1, 21)
    for mi, mode in enumerate(MODES):
        fig, ax = plt.subplots(len(HIST_LRS), len(GS), figsize=(12, 6.5), sharex=True, sharey=True)
        for r, lr in enumerate(HIST_LRS):
            for c, Gs in enumerate(GS):
                a = ax[r, c]
                s1 = pp["share1"][mi, GS.index(Gs), LRS.index(lr)].ravel()
                a.hist(s1, bins=bins, color=COLORS[Gs], alpha=0.85, edgecolor="white", linewidth=1,
                       label="final (at 0.99 stop)")
                a.hist(s0, bins=bins, histtype="step", color="#555555", linewidth=1.5, label="start")
                a.axvline(s0.mean(), color="#555555", ls="--", lw=1)
                a.axvline(s1.mean(), color="#222222", lw=1.5)
                a.text(0.97, 0.95, f"mean Δ = {(s1 - s0).mean():+.3f}\nvar = {s1.var():.3f} (start {s0.var():.3f})",
                       transform=a.transAxes, ha="right", va="top", fontsize=8.5, color="#222222")
                a.grid(True, axis="y", color="#e6e6e6", lw=0.8)
                for s in ("top", "right"):
                    a.spines[s].set_visible(False)
                a.tick_params(colors="#444444", labelsize=9)
                if r == 0:
                    a.set_title(f"G = {Gs}", fontsize=11, color="#222222")
                if c == 0:
                    a.set_ylabel(f"lr = {lr}\nproblems (of 200)", fontsize=10, color="#222222")
                if r == len(HIST_LRS) - 1:
                    a.set_xlabel("correct share = P(correct) / P(accepted)", fontsize=10, color="#222222")
        ax[0, 0].legend(frameon=False, fontsize=8.5, loc="center right")
        fig.suptitle(f"Final correct shares at the 0.99 stop vs start, mode '{mode}' (dashed = start mean, solid = final mean)",
                     fontsize=11, color="#222222")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"stepsize_sweep_hist_{mode}.{ext}"), dpi=160)
        plt.close(fig)


def panel_c_text(o, D):
    """Panel C measures how far the drift has gone, not bias. Numbers are computed, not typed."""
    pp = dict(np.load(os.path.join(OUT, "per_problem.npz")))
    s0 = pp["share0"]
    rho = {(r["mode"], r["G"], r["lr"]): r["rho"] for r in D["rows"]}
    xs = [(c["locked_wrong"][0], rho[(c["mode"], c["G"], c["lr"])]) for c in o["cells"]]
    corr = float(np.corrcoef(np.array(xs).T)[0, 1])
    lw = {G: [c["locked_wrong"][0] for c in o["cells"] if c["G"] == G] for G in GS}
    return ("- **Panel C measures the rate of drift, not bias.** P(locked-wrong) counts problems whose correct share has already reached "
            "the boundary at 0. Most problems start near that boundary: the mean start share is "
            f"{s0.mean():.2f}, and {np.mean(s0 < 0.2):.0%} of problems start below 0.2. So even unbiased (neutral) drift sends problems to 0 "
            "first, and the faster the shares spread, the more of them get there by the stop. That is why C falls with G "
            f"(range over lr and mode: G = 4 {min(lw[4]):.3f}–{max(lw[4]):.3f}, G = 8 {min(lw[8]):.3f}–{max(lw[8]):.3f}, "
            f"G = 16 {min(lw[16]):.3f}–{max(lw[16]):.3f}). It tracks the spread ρ from the main analysis: the Pearson correlation "
            f"across the {len(xs)} cells is {corr:.2f}. "
            "Whether the drift is biased is answered by the slope test in the main analysis, not by panel C.")


def drift_md(D):
    R = D["rows"]
    L = ["## Main analysis: drift of the correct share at the 0.99 stop", "",
         "Neutral drift means the correct share is a martingale: on average it stays where it started, while noise spreads it out. "
         "Neutral drift predicts:",
         f"- mean(final − start) = 0;",
         f"- var(final) grows from var(start) = {D['var0']:.4f} toward at most var(start) + E[start(1 − start)] = {D['max_neutral_var']:.4f}, "
         "which is reached only when every problem has resolved to 0 or 1;",
         "- more spread at smaller G (noisier groups).", "",
         "ρ = E[(final − start)²] / E[start(1 − start)] is the share of that maximal spread reached (0 = no movement, 1 = fully resolved). "
         "CIs: percentile bootstrap over the 10 seeds.", "",
         "A mean drift near 0 does not establish neutral drift: neutral drift needs E[final − start | start] = 0 at *every* start share. "
         "The slope column tests that. It is the OLS slope of (final − start) on start share across the 200 problems: 0 under neutral drift, "
         "> 0 when problems that start as the majority among accepted answers gain and minorities lose (rich-get-richer). "
         "The algorithm never sees correctness (reward = verdict, and all accepted answers are treated alike), so any drift in the "
         "correct share can only come from where the correct answer starts, not from its being correct.", ""]
    n_zero = sum(r["drift"][1] <= 0 <= r["drift"][2] for r in R)
    n_neg = sum(r["drift"][2] < 0 for r in R)
    order = {m: sum(1 for lr in LRS if (lambda v: v[4] > v[8] > v[16])(
        {r["G"]: r["var1"][0] for r in R if r["mode"] == m and r["lr"] == lr})) for m in MODES}
    n_slope = sum(r["slope"][1] > 0 for r in R)
    L += [f"Summary (computed from the table below): the mean-drift CI contains 0 in {n_zero}/{len(R)} cells and lies entirely below 0 in {n_neg}/{len(R)}. "
          f"The slope CI lies entirely above 0 (rich-get-richer, not neutral) in {n_slope}/{len(R)} cells. "
          f"var(final) orders G = 4 > G = 8 > G = 16 at {order['step']}/{len(LRS)} learning rates in mode step and {order['skip']}/{len(LRS)} in mode skip.", ""]
    for mode in MODES:
        L += [f"### Mode: {mode}", "", "| G | lr | mean(final − start) [95% CI] | slope of (final − start) on start [95% CI] | var(final) [95% CI] | ρ |", "|---|---|---|---|---|---|"]
        for r in R:
            if r["mode"] == mode:
                d, v, k = r["drift"], r["var1"], r["slope"]
                L.append(f"| {r['G']} | {r['lr']} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | {k[0]:+.3f} [{k[1]:+.3f}, {k[2]:+.3f}] | "
                         f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}] | {r['rho']:.3f} |")
        L.append("")
    hdr = " | ".join(f"[{lo:.2f}, {min(hi, 1):.2f})" for lo, hi in zip(BINS[:-1], BINS[1:]))
    L += ["### Mean (final − start) by start share (histogram cells)", "",
          "Each entry: mean change, with the number of problems in that start-share bin (of 200) in brackets. Neutral drift: 0 in every bin.", "",
          f"| mode | lr | G | {hdr} |", "|---|---|---|" + "---|" * (len(BINS) - 1)]
    for b in D["binned"]:
        L.append(f"| {b['mode']} | {b['lr']} | {b['G']} | " + " | ".join(f"{m:+.3f} ({n})" for n, m in b["cells"]) + " |")
    L.append("")
    return L


def report(out=None):
    """Rebuild plots and README.md from the saved JSON + per_problem.npz (no simulation)."""
    if out is None:
        with open(os.path.join(OUT, "stepsize_sweep.json")) as f:
            out = json.load(f)
    pp = dict(np.load(os.path.join(OUT, "per_problem.npz")))
    D = drift_stats(pp)
    plot(out)
    plot_hist(pp)
    write_md(out, D)


if __name__ == "__main__":
    import sys
    report() if "--report" in sys.argv[1:] else main()

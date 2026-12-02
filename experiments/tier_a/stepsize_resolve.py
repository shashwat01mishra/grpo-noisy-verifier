"""
Step-size sweep, secondary analysis: run each seed until every problem's correct share has resolved
(share > 0.99 or < 0.01), or CAP sampled batches.

Same testbed, grid, Adam settings and sampling streams as stepsize_sweep.py (U5b's testbed, lr x
G in {4, 8, 16} x seeds 0-9), in three modes:
  step         Adam steps on every batch (tabular default; momentum moves rows with zero gradient);
  skip         if every advantage in the batch (all 20 groups) is 0, no Adam step (as in
               experiments/pilot/core.py train_step);
  skip_row     per problem: a row whose group had all-zero advantages is frozen for that batch
               (its theta, Adam m, v and step count t are untouched); other rows step.
Per run, a skipped or frozen batch still counts toward CAP.

Why this is secondary: after the 0.99 accepted-mass point almost every group is all-accepted with zero
advantage, so most of what resolves after it comes from Adam momentum, not from gradient signal.
The step / skip / skip_row comparison shows how much.

Reported per cell: fraction of runs at CAP; batches to full resolution (runs that resolved) and the
part of it after the 0.99 point; per-problem first time resolved; fraction of problems resolved at the
end; P(locked-correct | resolved) - mean start share of those same problems.

Implementation: for one (G, mode) all 90 runs (9 lr x 10 seeds) advance together as one array. Each
run keeps its own generator default_rng(50_000 + seed), drawn in blocks (identical to drawing batch by
batch). Check: in modes step and skip, the shares and batch count at the first 0.99 point must equal
results/stepsize_sweep/per_problem.npz and stepsize_sweep.json exactly.

Run:  ../l1/.venv/bin/python stepsize_resolve.py            full grid, CAP = 200,000
      ../l1/.venv/bin/python stepsize_resolve.py --time N   time N batches of the slowest (G, mode), print an estimate
      ../l1/.venv/bin/python stepsize_resolve.py --report   rebuild README.md / plot from the saved JSON
"""
import json
import os
import sys
import time

import numpy as np

import tier_a_i4_u5 as U
from stepsize_sweep import LRS, GS, SEEDS, COLORS, MARKERS, N_BOOT

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "stepsize_sweep")
MODES = ["step", "skip", "skip_row"]
CAP = 200_000
MASS = 0.99
HI, LO = 0.99, 0.01
BLOCK = 500
B1, B2, EPS = 0.9, 0.999, 1e-8
P, A = U.TA.P, U.TA.A


def run_stack(Gs, mode, cap=CAP, log=None):
    runs = [(lr, s) for lr in LRS for s in SEEDS]
    R = len(runs)
    envs = {s: U.u5_env(s) for s in SEEDS}
    theta0 = np.stack([envs[s][0] for _, s in runs])
    correct = np.stack([envs[s][1] for _, s in runs])
    r = np.stack([envs[s][2] for _, s in runs])
    lr = np.array([l for l, _ in runs])[:, None, None]
    gens = [np.random.default_rng(50_000 + s) for _, s in runs]
    th = theta0.copy()
    m = np.zeros_like(th); v = np.zeros_like(th); t = np.zeros((R, P))
    ri, pi_idx = np.arange(R)[:, None], np.arange(P)[None, :]
    share = lambda p: p[ri, pi_idx, correct] / (p * r).sum(-1)

    pi0 = U.softmax(theta0.reshape(-1, A)).reshape(R, P, A)
    s0 = share(pi0)
    active = np.ones(R, bool)
    n = np.zeros(R, int)                         # batches sampled per run
    n99 = np.full(R, -1); s99 = np.full((R, P), np.nan)
    first_res = np.full((R, P), -1)              # batches before a problem was first resolved
    n_res = np.full(R, -1)
    ub = None
    it = 0
    t0 = time.time()
    while active.any():
        k = it % BLOCK
        if k == 0:
            ub = np.stack([g.random((BLOCK, P, Gs)) for g in gens], 1)   # (BLOCK, R, P, Gs)
        pi = U.softmax(th.reshape(-1, A)).reshape(R, P, A)
        sh = share(pi)
        res = (sh > HI) | (sh < LO)
        newly = (first_res < 0) & res & active[:, None]
        first_res[newly] = np.broadcast_to(n[:, None], first_res.shape)[newly]
        hit99 = active & (n99 < 0) & ((pi * r).sum(-1) >= MASS).all(1)
        n99[hit99] = n[hit99]; s99[hit99] = sh[hit99]
        done = active & res.all(1)
        n_res[done] = n[done]
        active &= ~done & (n < cap)
        if not active.any():
            break
        # sampled_grad, vectorised over runs (exact: advantages are dyadic for G in {4, 8, 16})
        u = ub[k]
        cdf = pi.cumsum(-1)
        a = np.minimum((u[..., None] > cdf[..., None, :]).sum(-1), A - 1)       # (R, P, Gs)
        rr = np.take_along_axis(r, a, -1)
        adv = rr - rr.mean(-1, keepdims=True)
        g = (np.eye(A)[a] * adv[..., None]).sum(-2) / Gs                      # (R, P, A)
        if mode == "step":
            upd = np.ones((R, P), bool)
        elif mode == "skip":
            upd = np.repeat(g.reshape(R, -1).any(1)[:, None], P, 1)
        else:
            upd = g.any(-1)
        upd &= active[:, None]
        t = t + upd
        m = np.where(upd[..., None], B1 * m + (1 - B1) * g, m)
        v = np.where(upd[..., None], B2 * v + (1 - B2) * g * g, v)
        tt = np.maximum(t, 1)[..., None]
        mh = m / (1 - B1 ** tt)
        vh = v / (1 - B2 ** tt)
        th = np.where(upd[..., None], th + lr * mh / (np.sqrt(vh) + EPS), th)
        n += active
        it += 1
        if log and it % 20000 == 0:
            log(f"  G={Gs} {mode}: batch {it:,}, active runs {active.sum()}/{R}, {time.time() - t0:.0f}s")
    pi = U.softmax(th.reshape(-1, A)).reshape(R, P, A)
    return dict(runs=runs, s0=s0, s_end=share(pi), n=n, n99=n99, s99=s99, n_res=n_res,
                first_res=first_res, iters=it, seconds=time.time() - t0)


def ratio_ci(num, den, rng):
    """sum(num) / sum(den) over (seeds, problems); percentile CI resampling seeds."""
    est = num.sum() / den.sum()
    idx = rng.integers(0, len(num), (N_BOOT, len(num)))
    b = num[idx].sum((1, 2)) / np.maximum(den[idx].sum((1, 2)), 1e-12)
    return float(est), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarise(Gs, mode, d, rng):
    rows = []
    for lr in LRS:
        k = [i for i, (l, _) in enumerate(d["runs"]) if l == lr]
        s0, se = d["s0"][k], d["s_end"][k]
        res = (se > HI) | (se < LO)
        lc = (se > HI).astype(float)
        nres, n99, n = d["n_res"][k], d["n99"][k], d["n"][k]
        ok = nres >= 0
        fr = d["first_res"][k]
        rows.append(dict(
            mode=mode, G=Gs, lr=lr,
            cap_frac=float(np.mean(~ok)),
            resolved_frac=float(res.mean()),
            batches_to_resolve=[int(x) for x in nres[ok]],
            batches_after_99=[int(x) for x in (nres - n99)[ok]],
            first_res_median=(float(np.median(fr[fr >= 0])) if (fr >= 0).any() else None),
            lc_given_res_minus_start=(ratio_ci((lc - s0) * res, res.astype(float), rng) if res.any() else None),
            n_resolved=int(res.sum()),
            locked_wrong_frac=float((se < LO).mean()), locked_correct_frac=float((se > HI).mean()),
            n99=[int(x) for x in n99]))
    return rows


def validate(Gs, mode, d):
    """At the first 0.99 point, the stacked run must equal stepsize_sweep.py's runs."""
    if mode not in ("step", "skip"):
        return None
    pp = np.load(os.path.join(OUT, "per_problem.npz"))
    with open(os.path.join(OUT, "stepsize_sweep.json")) as f:
        sw = json.load(f)
    worst, upd_ok = 0.0, True
    for li, lr in enumerate(LRS):
        k = [i for i, (l, _) in enumerate(d["runs"]) if l == lr]
        ref = pp["share1"][["step", "skip"].index(mode), GS.index(Gs), li]
        worst = max(worst, float(np.abs(d["s99"][k] - ref).max()))
        c = next(c for c in sw["cells"] if c["mode"] == mode and c["G"] == Gs and c["lr"] == lr)
        upd_ok &= (int(d["n99"][k].min()) == c["updates_min"]) and (int(d["n99"][k].max()) == c["updates_max"])
    return dict(max_abs_share_diff=worst, updates_min_max_equal=bool(upd_ok))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(4242)
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    cells, checks, timing = [], [], []
    for mode in MODES:
        for Gs in GS:
            d = run_stack(Gs, mode, log=log)
            chk = validate(Gs, mode, d)
            cells += summarise(Gs, mode, d, rng)
            timing.append(dict(mode=mode, G=Gs, batches=d["iters"], seconds=d["seconds"]))
            if chk:
                checks.append(dict(mode=mode, G=Gs, **chk))
            log(f"G={Gs} {mode}: {d['iters']:,} batches, {d['seconds']:.0f}s, check={chk}")
            for c in cells[-len(LRS):]:
                lcr = c["lc_given_res_minus_start"]
                log(f"    lr={c['lr']:<6} cap={c['cap_frac']:.1f} resolved={c['resolved_frac']:.3f} "
                    f"LC|res-start={'nan' if lcr is None else f'{lcr[0]:+.3f}'} "
                    f"to_resolve_med={np.median(c['batches_to_resolve']) if c['batches_to_resolve'] else 'NA'}")
    out = dict(config=dict(lrs=LRS, Gs=GS, modes=MODES, seeds=SEEDS, cap=CAP, mass=MASS, hi=HI, lo=LO,
                           n_boot=N_BOOT), cells=cells, checks=checks, timing=timing, runtime_s=time.time() - t0)
    with open(os.path.join(OUT, "resolve.json"), "w") as f:
        json.dump(out, f, indent=1)
    report(out)
    log(f"total {out['runtime_s']:.0f}s")


def report(o=None):
    if o is None:
        with open(os.path.join(OUT, "resolve.json")) as f:
            o = json.load(f)
    plot(o)
    write_md(o)


def plot(o):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("cap_frac", "Runs at the 200k cap"),
              ("resolved_frac", "Problems resolved at the end"),
              ("lc_given_res_minus_start", "P(locked-correct | resolved)\n− start share of those problems")]
    titles = {"step": "step (momentum on zero batches)", "skip": "skip (whole batch, as pilot)",
              "skip_row": "skip_row (freeze zero rows)"}
    fig, ax = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey="row")
    for j, mode in enumerate(MODES):
        for i, (key, ylab) in enumerate(panels):
            a = ax[i, j]
            for Gs in GS:
                cs = [c for c in o["cells"] if c["mode"] == mode and c["G"] == Gs]
                x = [c["lr"] for c in cs]
                if key == "lc_given_res_minus_start":
                    pts = [(c["lr"], c[key]) for c in cs if c[key] is not None]
                    if not pts:
                        continue
                    x = [p[0] for p in pts]
                    a.fill_between(x, [p[1][1] for p in pts], [p[1][2] for p in pts], color=COLORS[Gs], alpha=0.15, lw=0)
                    y = [p[1][0] for p in pts]
                else:
                    y = [c[key] for c in cs]
                a.plot(x, y, color=COLORS[Gs], lw=2, marker=MARKERS[Gs], ms=6, markeredgecolor="white",
                       markeredgewidth=1, label=f"G = {Gs}")
            if key == "lc_given_res_minus_start":
                a.axhline(0, color="#888888", lw=1, ls="--")
            a.set_xscale("log")
            a.grid(True, color="#e6e6e6", lw=0.8)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            a.tick_params(colors="#444444", labelsize=9)
            if j == 0:
                a.set_ylabel(ylab, fontsize=10, color="#222222")
            if i == 0:
                a.set_title(titles[mode], fontsize=11, color="#222222")
            if i == 2:
                a.set_xlabel("Adam learning rate (log scale)", fontsize=10, color="#222222")
    ax[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Secondary: run until every correct share is > 0.99 or < 0.01 (cap 200,000 batches); 10 seeds × 20 problems per point",
                 fontsize=11, color="#222222")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"resolve.{ext}"), dpi=160)
    plt.close(fig)


def write_md(o):
    c = o["config"]
    f = lambda t: "—" if t is None else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    med = lambda xs: "—" if not xs else f"{int(np.median(xs)):,}"
    L = ["# Step-size sweep, secondary: run until the correct shares resolve", "",
         "Generated by `experiments/tier_a/stepsize_resolve.py`. Plot: `resolve.png` / `.pdf`. Raw: `resolve.json`. "
         "The main analysis is in `README.md` (drift at the 0.99 accepted-mass stop).", "",
         "## Why this is secondary", "",
         "After accepted mass reaches 0.99, almost every group is all-accepted and has zero advantage. Whatever resolves after that "
         "point comes mostly from Adam momentum, not from gradient signal. The three modes separate the two:",
         "- **step** keeps stepping on zero batches, so momentum keeps moving the rows.",
         "- **skip** drops the Adam step only when the whole batch (all 20 groups) is zero, as in `pilot/core.py`.",
         "- **skip_row** freezes each row whose own group was all-zero (theta, m, v, t untouched), so a row moves only on "
         "batches where its group carried a nonzero advantage.", "",
         "## Setting", "",
         f"- Same testbed, grid, Adam settings and sampling streams as `stepsize_sweep.py`. A run (one seed: 20 problems) "
         f"stops when every problem's correct share is > {c['hi']} or < {c['lo']}, or at {c['cap']:,} batches. Skipped or frozen batches count.",
         "- **Time to resolution**: batches until every problem in the run is resolved (runs that resolved only). "
         "'After 0.99' is the part of it that came after the first batch at which accepted mass was ≥ 0.99 on every problem.",
         "- **P(locked-correct | resolved) − start share**: over the problems resolved at the end, the fraction locked-correct minus "
         "the mean start share *of those same problems*. 95% CI: percentile bootstrap over seeds.",
         "- **Caveat on that statistic when runs are capped.** Under neutral drift it is 0 only if every problem resolves "
         "(optional stopping). With a deadline, problems that start near 0 resolve fastest and mostly to 0, so conditioning on "
         "'resolved by the cap' pulls it below 0 even without bias. Read it together with the resolved fraction.", "",
         "## Implementation check", ""]
    for ch in o["checks"]:
        L.append(f"- mode {ch['mode']}, G = {ch['G']}: at the first 0.99 point, max |share − `stepsize_sweep.py`'s share| = "
                 f"{ch['max_abs_share_diff']:.1e}; batch-count min/max equal: {'yes' if ch['updates_min_max_equal'] else 'NO'}")
    L += ["", "## Summary (computed from the tables below)", ""]
    for mode in MODES:
        cs = [x for x in o["cells"] if x["mode"] == mode]
        L.append(f"- **{mode}**: runs at cap {min(x['cap_frac'] for x in cs):.0%}–{max(x['cap_frac'] for x in cs):.0%} per cell; "
                 f"problems resolved at end {min(x['resolved_frac'] for x in cs):.3f}–{max(x['resolved_frac'] for x in cs):.3f}; "
                 f"P(LC | resolved) − start share {min(x['lc_given_res_minus_start'][0] for x in cs):+.3f} to "
                 f"{max(x['lc_given_res_minus_start'][0] for x in cs):+.3f}.")
    fr = [float(np.median(x["batches_after_99"]) / np.median(x["batches_to_resolve"])) for x in o["cells"] if x["batches_to_resolve"]]
    if fr:
        L.append(f"- In the {len(fr)} cells where at least one run fully resolved, the median number of batches after the 0.99 point is at least "
                 f"{min(fr):.1%} of the median time to resolution. Resolution happens almost entirely in the regime where nearly "
                 "every group has zero advantage.")
    hi = [x for x in o["cells"] if x["resolved_frac"] >= 0.9]
    if hi:
        L.append(f"- In the {len(hi)} cells where ≥ 90% of problems resolved (where the deadline caveat bites least), "
                 f"P(LC | resolved) − start share is {min(x['lc_given_res_minus_start'][0] for x in hi):+.3f} to "
                 f"{max(x['lc_given_res_minus_start'][0] for x in hi):+.3f}; its CI contains 0 in "
                 f"{sum(x['lc_given_res_minus_start'][1] <= 0 <= x['lc_given_res_minus_start'][2] for x in hi)}/{len(hi)} of them.")
    L += ["", "## Results", ""]
    for mode in MODES:
        L += [f"### Mode: {mode}", "",
              "| G | lr | runs at cap | problems resolved at end | locked-correct / locked-wrong | batches to resolve (median, resolved runs) | of which after 0.99 (median) | per-problem first resolution (median batch) | P(LC \\| resolved) − start share [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x in o["cells"]:
            if x["mode"] != mode:
                continue
            fr = "—" if x["first_res_median"] is None else f"{int(x['first_res_median']):,}"
            L.append(f"| {x['G']} | {x['lr']} | {x['cap_frac']:.0%} | {x['resolved_frac']:.3f} | "
                     f"{x['locked_correct_frac']:.3f} / {x['locked_wrong_frac']:.3f} | {med(x['batches_to_resolve'])} | "
                     f"{med(x['batches_after_99'])} | {fr} | {f(x['lc_given_res_minus_start'])} |")
        L.append("")
    tt = sum(x["seconds"] for x in o["timing"])
    L.append(f"Runtime: {tt:.0f} s of simulation on CPU (Apple M5); per (G, mode): " +
             ", ".join(f"{x['mode']}/G{x['G']} {x['seconds']:.0f}s ({x['batches']:,} batches)" for x in o["timing"]) + ".")
    with open(os.path.join(OUT, "RESOLVE.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    if "--report" in sys.argv[1:]:
        report()
    elif "--time" in sys.argv[1:]:
        N = int(sys.argv[sys.argv.index("--time") + 1])
        for Gs in GS:
            d = run_stack(Gs, "skip_row", cap=N)
            per = d["seconds"] / d["iters"]
            print(f"G={Gs}: {per * 1e3:.3f} ms/batch for 90 stacked runs -> worst case {per * CAP / 60:.1f} min per mode", flush=True)
    else:
        main()

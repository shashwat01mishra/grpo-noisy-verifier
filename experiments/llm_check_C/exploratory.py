"""
EXPLORATORY (post hoc) checks on Run C data. Nothing here was preregistered; no verdicts, no PASS/FAIL.
Reads results/llm_check_C/{pool.json, runC/samples_step{0,250}.jsonl, runC/run.log, runC_analysis.json}.
Writes results/llm_check_C/exploratory/{exploratory.json, freeze.png, power.png, README.md}.
No training or sampling. Run from the repo root:
    experiments/l1/.venv/bin/python -I experiments/llm_check_C/exploratory.py

  1a  Which x the Spearman (W* rise vs x) in runC_analysis.json used (x0, the step-0 draw), recomputed with x_pre.
  1b  Gating by rejected mass 1 - J0 = R0/32 (F2: the accepted-answer gap drifts at a rate proportional to 1 - J).
  1c  Freeze timing: first step after which every training group of a question has all-equal rewards.
  1d  Power: questions needed for the Fit 1 slope CI to exclude 0 with 80% probability.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_runC as A  # noqa: E402  (statistics helpers and loader only; its main() is not run)
import matplotlib.pyplot as plt  # noqa: E402  (Agg backend set by analyze_runC)

OUT = os.path.join(A.RC, "exploratory")
NS, B, SEED, PSEED = A.NS, A.B, A.SEED, 2025
POWER_K, POWER_GRID, POWER_TARGET = 4000, list(range(32, 1025, 8)), 0.8
CHECK_K, CHECK_B = 400, 1000
ROBUST_TAIL = 5          # post-hoc: a freeze resting on >= 5 consecutive all-equal groups (about 20 steps)


def boot(rng, ids, fn):
    T = np.array(ids)
    return [fn(list(rng.choice(T, len(T), replace=True))) for _ in range(B)]


def ols_slope(xs, ys):
    X = np.column_stack([np.ones(len(xs)), xs])
    if np.linalg.matrix_rank(X) < 2:
        return None
    return np.linalg.lstsq(X, np.asarray(ys, float), rcond=None)[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    pool, tr, ho, q, recs = A.load()
    an = json.load(open(os.path.join(A.RC, "runC_analysis.json")))
    pq = pool["questions"]
    rng = np.random.default_rng(SEED)
    xs = lambda i, a: math.log((q[i][a]["C"] + 0.5) / (q[i][a]["W"] + 0.5))
    xpre = {i: pq[str(i)]["x"] for i in tr}
    x0 = {i: xs(i, 0) for i in tr}
    dx = {i: xs(i, 250) - x0[i] for i in tr}
    out = dict(label="EXPLORATORY (post hoc); not preregistered", n_train=len(tr), bootstrap=dict(B=B, seed=SEED))

    # ---------------- 1a  Spearman W* rise vs x: which x
    wrise = {i: (q[i][250]["W"] - q[i][0]["W"]) / NS for i in tr}
    sp = lambda xv: (lambda ids: A.spearman([wrise[i] for i in ids], [xv[i] for i in ids]))
    pair = boot(rng, tr, lambda s: (sp(x0)(s), sp(xpre)(s)))
    stored = an["H_global"]["spearman_Wrise_x"]
    out["1a"] = dict(
        x_used_in_runC_analysis="x0: log((C+0.5)/(W+0.5)) from the step-0 sample (analyze_runC.py lines 119 and 164)",
        stored=dict(rho=stored["rho"], ci=stored["ci"], source="runC_analysis.json H_global.spearman_Wrise_x"),
        x0=dict(rho=sp(x0)(tr), ci=A.ci([p[0] for p in pair])),
        x_pre=dict(rho=sp(xpre)(tr), ci=A.ci([p[1] for p in pair])),
        diff_xpre_minus_x0=dict(value=sp(xpre)(tr) - sp(x0)(tr),
                                ci=A.ci([p[1] - p[0] for p in pair if p[0] is not None and p[1] is not None])),
        note="W rise = (W250 - W0)/32 shares the step-0 count W0 with x0, so sampling noise in W0 alone pushes rho(x0) "
             "negative (regression to the mean); x_pre is an independent draw and does not share that noise.")
    assert abs(out["1a"]["x0"]["rho"] - stored["rho"]) < 1e-12

    # ---------------- 1b  gating by rejected mass
    rej0 = {i: q[i][0]["R"] / NS for i in tr}
    mfrac = lambda C, W: max(C, W) / (C + W)
    pol = {i: mfrac(q[i][250]["C"], q[i][250]["W"]) - mfrac(q[i][0]["C"], q[i][0]["W"]) for i in tr}
    # no-training reference: two independent base-model draws (pre-screen and step 0), same policy
    ref_adx = {i: abs(x0[i] - xpre[i]) for i in tr}
    ref_pol = {i: mfrac(q[i][0]["C"], q[i][0]["W"]) - mfrac(pq[str(i)]["C"], pq[str(i)]["W"]) for i in tr}
    rs = lambda a, b: (lambda ids: A.spearman([a[i] for i in ids], [b[i] for i in ids]))
    adx = {i: abs(dx[i]) for i in tr}
    g = {}
    for name, a, b in (("rej0_vs_abs_dx", rej0, adx), ("rej0_vs_pol_change", rej0, pol),
                       ("ref_rej0_vs_abs_x0_minus_xpre", rej0, ref_adx), ("ref_rej0_vs_pol_x0_minus_pre", rej0, ref_pol)):
        g[name] = dict(rho=rs(a, b)(tr), ci=A.ci(boot(rng, tr, rs(a, b))))
    med = float(np.median(list(rej0.values())))
    lo = [i for i in tr if rej0[i] <= med]
    hi = [i for i in tr if rej0[i] > med]
    split = {}
    for name, ids in (("high_rej0", hi), ("low_rej0", lo)):
        f = ols_slope([xpre[i] for i in ids], [dx[i] for i in ids])
        bs = [ols_slope([xpre[i] for i in s], [dx[i] for i in s]) for s in
              (list(rng.choice(np.array(ids), len(ids), replace=True)) for _ in range(B))]
        split[name] = dict(n=len(ids), slope=float(f[1]), intercept=float(f[0]), ci_slope=A.ci([b[1] for b in bs if b is not None]),
                           n_singular_dropped=sum(b is None for b in bs),
                           mean_rej0=float(np.mean([rej0[i] for i in ids])), mean_abs_dx=float(np.mean([adx[i] for i in ids])))
    out["1b"] = dict(definition="1 - J0 = R0/32 from the step-0 draw (J = accepted mass under V_C: C or W*)",
                     spearman=g, median_rej0=med,
                     split_rule="high: 1 - J0 > median; low: 1 - J0 <= median (two questions tie at the median)",
                     split_fits=split,
                     pol_definition="max(C,W)/(C+W) at step 250 minus at step 0 (C + W > 0 for every training question at both)")

    # ---------------- 1c  freeze timing
    st = {}
    for r in recs:
        if r["kind"] == "step":
            st[r["step"]] = r                      # last record per step
    seq = {i: [] for i in tr}
    for s in sorted(st):
        for x in st[s]["groups"]:
            seq[x["idx"]].append(dict(step=s, **{k: x[k] for k in ("C", "W", "R", "all_equal")}))
    s250 = lambda i: q[i][250]["C"] / (q[i][250]["C"] + q[i][250]["W"])
    s0 = lambda i: q[i][0]["C"] / (q[i][0]["C"] + q[i][0]["W"])
    fr = {}
    for i in tr:
        tail = 0
        for x in reversed(seq[i]):
            if not x["all_equal"]:
                break
            tail += 1
        d = dict(n_groups=len(seq[i]), tail_groups=tail, frozen=tail > 0, x_pre=xpre[i], share_C_step0=s0(i), share_C_step250=s250(i))
        if tail:
            t = seq[i][-tail:]
            d.update(freeze_step=t[0]["step"], kind=("all accepted" if all(x["R"] == 0 for x in t) else
                                                     "all rejected" if all(x["R"] == 8 for x in t) else "mixed"))
            f0 = t[0]
            d["share_C_at_freeze"] = f0["C"] / (f0["C"] + f0["W"]) if f0["C"] + f0["W"] else None
            cw = sum(x["C"] for x in t), sum(x["W"] for x in t)
            d["share_C_tail_pooled"] = cw[0] / sum(cw) if sum(cw) else None
        fr[i] = d

    def cmp(ids):
        ok = [i for i in ids if fr[i].get("share_C_at_freeze") is not None]
        if not ok:
            return dict(n=0)
        mad = lambda key: (lambda s: float(np.mean([abs(fr[i][key] - fr[i]["share_C_step250"]) for i in s])))
        ref = lambda s: float(np.mean([abs(fr[i]["share_C_step0"] - fr[i]["share_C_step250"]) for i in s]))
        return dict(n=len(ok),
                    mad_freeze_vs_250=mad("share_C_at_freeze")(ok), ci=A.ci(boot(rng, ok, mad("share_C_at_freeze"))),
                    mad_tailpooled_vs_250=mad("share_C_tail_pooled")(ok), ci_tail=A.ci(boot(rng, ok, mad("share_C_tail_pooled"))),
                    ref_mad_step0_vs_250=ref(ok), ci_ref=A.ci(boot(rng, ok, ref)))

    frozen = [i for i in tr if fr[i]["frozen"]]
    robust = [i for i in frozen if fr[i]["tail_groups"] >= ROBUST_TAIL]
    fz = robust
    out["1c"] = dict(
        definition="freeze step = step of the first group in the final unbroken run of all-equal training groups for that "
                   "question (run.log step records, last record per step); no such run = not frozen",
        robust_rule=f"post hoc: a freeze is 'robust' if that run has >= {ROBUST_TAIL} groups (each question gets a group "
                    "about every 4 steps)",
        n_frozen=len(frozen), n_not_frozen=len(tr) - len(frozen), n_robust=len(robust),
        nonrobust_freeze_step_range=([min(fr[i]["freeze_step"] for i in frozen if i not in robust),
                                      max(fr[i]["freeze_step"] for i in frozen if i not in robust)]
                                     if len(frozen) > len(robust) else None),
        robust_freeze_step_range=([min(fr[i]["freeze_step"] for i in robust), max(fr[i]["freeze_step"] for i in robust)]
                                  if robust else None),
        robust_kinds={k: sum(fr[i]["kind"] == k for i in robust) for k in ("all accepted", "all rejected", "mixed")},
        spearman_xpre_vs_freeze_step_robust=dict(
            rho=A.spearman([xpre[i] for i in fz], [fr[i]["freeze_step"] for i in fz]) if len(fz) > 2 else None,
            ci=A.ci(boot(rng, fz, lambda s: A.spearman([xpre[i] for i in s], [fr[i]["freeze_step"] for i in s]))) if len(fz) > 2 else None),
        spearman_abs_xpre_vs_freeze_step_robust=dict(
            rho=A.spearman([abs(xpre[i]) for i in fz], [fr[i]["freeze_step"] for i in fz]) if len(fz) > 2 else None,
            ci=A.ci(boot(rng, fz, lambda s: A.spearman([abs(xpre[i]) for i in s], [fr[i]["freeze_step"] for i in s]))) if len(fz) > 2 else None),
        share_match_all_frozen=cmp(frozen), share_match_robust=cmp(robust),
        per_question={str(i): fr[i] for i in tr},
        note="Frozen groups give no gradient for that question, but the shared LoRA weights keep moving with other "
             "questions' updates, so a frozen question's shares can still drift.")

    # ---------------- 1d  power for Fit 1
    X = np.array([xpre[i] for i in tr]); Y = np.array([dx[i] for i in tr])
    b0, b1 = ols_slope(X, Y)
    res = Y - (b0 + b1 * X)
    sig = float(np.sqrt(res @ res / (len(tr) - 2)))
    se32 = sig / np.sqrt(((X - X.mean()) ** 2).sum())
    tq = _t975
    prng = np.random.default_rng(PSEED)

    def power(n, slope, err, K):
        xs_ = prng.choice(X, (K, n), replace=True)
        e = prng.normal(0, sig, (K, n)) if err == "normal" else prng.choice(res, (K, n), replace=True)
        ys_ = b0 + slope * xs_ + e
        xm = xs_ - xs_.mean(1, keepdims=True); ym = ys_ - ys_.mean(1, keepdims=True)
        sxx = (xm ** 2).sum(1)
        bh = (xm * ym).sum(1) / sxx
        r_ = ym - bh[:, None] * xm
        se = np.sqrt((r_ ** 2).sum(1) / (n - 2) / sxx)
        return float(np.mean(bh - tq(n - 2) * se > 0))

    curves, nstar = {}, {}
    for label, slope, err in (("b_hat_normal", b1, "normal"), ("b_hat_resampled_residuals", b1, "resid"),
                              ("half_b_hat_normal", b1 / 2, "normal")):
        pw = [power(n, slope, err, POWER_K) for n in POWER_GRID]
        curves[label] = pw
        nstar[label] = next((n for n, p in zip(POWER_GRID, pw) if p >= POWER_TARGET), None)

    def boot_power(n, K):          # check of the t-interval against the percentile pairs bootstrap the analysis used
        hits = 0
        for _ in range(K):
            xs_ = prng.choice(X, n, replace=True); ys_ = b0 + b1 * xs_ + prng.normal(0, sig, n)
            idx = prng.integers(0, n, (CHECK_B, n))
            xb, yb = xs_[idx], ys_[idx]
            xm = xb - xb.mean(1, keepdims=True)
            sxx = (xm ** 2).sum(1)
            ok = sxx > 0
            sl = (xm * (yb - yb.mean(1, keepdims=True))).sum(1)[ok] / sxx[ok]
            hits += np.percentile(sl, 2.5) > 0
        return hits / K

    n_chk = nstar["b_hat_normal"]
    out["1d"] = dict(
        assumptions=["true slope = Fit 1 point estimate (and, as a sensitivity row, half of it); intercept = Fit 1 estimate",
                     "x_pre drawn with replacement from the 32 observed training x_pre values",
                     "errors i.i.d. N(0, residual SD of Fit 1), or resampled Fit 1 residuals",
                     "CI = OLS t-interval (95%), in place of the 10,000-replicate percentile bootstrap, for speed; "
                     f"checked at n* against a {CHECK_B}-replicate pairs bootstrap ({CHECK_K} simulated datasets)",
                     "every question measured as in Run C (32 samples at steps 0 and 250, one training run)"],
        fit1_slope=float(b1), fit1_intercept=float(b0), residual_sd=sig,
        t_interval_n32=[float(b1 - tq(30) * se32), float(b1 + tq(30) * se32)],
        bootstrap_interval_n32=an["amendment2"]["fit1"]["ci"]["x_pre"],
        grid=POWER_GRID, K=POWER_K, seed=PSEED, curves=curves, n_star=nstar,
        power_at_n32=dict((k, v[0]) for k, v in curves.items()),
        bootstrap_check=dict(n=n_chk, power=(boot_power(n_chk, CHECK_K) if n_chk else None)))

    with open(os.path.join(OUT, "exploratory.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True, default=float)
    fig_freeze(tr, fr, out)
    fig_power(out)
    readme(out)
    print(json.dumps({k: out[k] for k in ("1a",)}, default=float)[:400])
    print("1b", json.dumps(out["1b"]["spearman"]), json.dumps({k: (v["n"], v["slope"], v["ci_slope"]) for k, v in split.items()}))
    print("1c", out["1c"]["n_frozen"], out["1c"]["n_robust"], json.dumps(out["1c"]["share_match_robust"]))
    print("1d", out["1d"]["n_star"], out["1d"]["bootstrap_check"], out["1d"]["t_interval_n32"])


def _t975(df):
    """0.975 quantile of Student's t (Cornish-Fisher expansion; error < 1e-4 for df >= 10)."""
    z = 1.959963984540054
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    g4 = (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4


# ------------------------------------------------------------------ figures
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def fig_freeze(tr, fr, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    top = 270
    for i in tr:
        d = fr[i]
        y = d["freeze_step"] if d["frozen"] else top
        robust = d["frozen"] and d["tail_groups"] >= ROBUST_TAIL
        a1.scatter(d["x_pre"], y, s=48, zorder=3, edgecolor=A.COL["C"] if d["frozen"] else MUTED, lw=1.3,
                   facecolor=A.COL["C"] if robust else "white", marker="o" if d["frozen"] else "D")
    a1.axhline(255, color=GRID, lw=1)
    a1.set_yticks([0, 50, 100, 150, 200, 250, top]); a1.set_yticklabels(["0", "50", "100", "150", "200", "250", "not\nfrozen"])
    a1.set_xlabel("x_pre (pre-screen draw)"); a1.set_ylabel("freeze step")
    a1.set_title("When each training question froze")
    a1.scatter([], [], s=48, facecolor=A.COL["C"], edgecolor=A.COL["C"], label=f"frozen, ≥ {ROBUST_TAIL} all-equal groups")
    a1.scatter([], [], s=48, facecolor="white", edgecolor=A.COL["C"], lw=1.3, label=f"frozen, < {ROBUST_TAIL} groups")
    a1.scatter([], [], s=48, facecolor="white", edgecolor=MUTED, lw=1.3, marker="D", label="not frozen by step 249")
    a1.legend(frameon=False, fontsize=8, loc="center left")
    a1.grid(color=GRID, lw=0.6)
    for i in tr:
        d = fr[i]
        if d.get("share_C_at_freeze") is None:
            continue
        robust = d["tail_groups"] >= ROBUST_TAIL
        a2.scatter(d["share_C_at_freeze"], d["share_C_step250"], s=48, zorder=3, edgecolor=A.COL["C"], lw=1.3,
                   facecolor=A.COL["C"] if robust else "white")
    a2.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="equal shares")
    a2.set_xlim(-0.04, 1.04); a2.set_ylim(-0.04, 1.04)
    a2.set_xlabel("C / (C + W) in the group at freeze (8 samples)"); a2.set_ylabel("C / (C + W) at step 250 (32 samples)")
    a2.set_title("Share at freeze vs at step 250")
    a2.legend(frameon=False, fontsize=8, loc="upper left")
    a2.grid(color=GRID, lw=0.6)
    fig.suptitle("Run C, EXPLORATORY (post hoc): freeze timing", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "freeze.png"), dpi=150, metadata={"Software": None})
    plt.close(fig)


def fig_power(out):
    d = out["1d"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (k, lab), c, ls in zip((("b_hat_normal", "slope = Fit 1 estimate, normal errors"),
                                ("b_hat_resampled_residuals", "slope = Fit 1 estimate, resampled residuals"),
                                ("half_b_hat_normal", "slope = half the estimate, normal errors")),
                               (A.COL["C"], A.COL["W"], A.COL["R"]), ("-", "--", "-")):
        ax.plot(d["grid"], d["curves"][k], color=c, lw=2, ls=ls, label=lab)
    ax.axhline(POWER_TARGET, color=MUTED, lw=1, ls=":")
    ax.axvline(32, color=MUTED, lw=1, ls=":")
    ax.text(34, 0.03, "Run C (n = 32)", color=MUTED, fontsize=8)
    ax.set_xlabel("training questions (n)"); ax.set_ylabel("P(Fit 1 slope CI excludes 0)")
    ax.set_ylim(0, 1); ax.set_xlim(0, max(d["grid"]))
    ax.set_title("Run C, EXPLORATORY (post hoc): power for the amplification slope", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "power.png"), dpi=150, metadata={"Software": None})
    plt.close(fig)


# ------------------------------------------------------------------ README
def readme(o):
    f, fci = A.f, A.fci
    a, b, c, d = o["1a"], o["1b"], o["1c"], o["1d"]
    sp = b["spearman"]; sf = b["split_fits"]
    m, mr = c["share_match_all_frozen"], c["share_match_robust"]
    L = ["# Run C: EXPLORATORY (post hoc) checks", "",
         "Everything on this page is exploratory. None of it was preregistered, and none of it changes the Run C verdicts in "
         "`results/llm_check_C/README.md`. Generated by `experiments/llm_check_C/exploratory.py` from saved Run C data (no new "
         "training or sampling). Every number is in `exploratory.json` (key in brackets). Bootstrap: 10000 replicates over "
         "questions, seed 2024, 95% percentile intervals. Figures: `freeze.png`, `power.png`.", "",
         "## 1a. Which x the W* rise Spearman used (exploratory)", "",
         f"`runC_analysis.json` `H_global.spearman_Wrise_x` used **x0**, the step-0 draw (`analyze_runC.py:119`, `:164`). Recomputed "
         f"here: with x0, ρ = {f(a['x0']['rho'], '+.3f')} {fci(a['x0']['ci'], '+.3f')}; with x_pre, the independent pre-screen draw, "
         f"ρ = {f(a['x_pre']['rho'], '+.3f')} {fci(a['x_pre']['ci'], '+.3f')}; difference (x_pre − x0) "
         f"{f(a['diff_xpre_minus_x0']['value'], '+.3f')} {fci(a['diff_xpre_minus_x0']['ci'], '+.3f')} [`1a`]. The CIs "
         "come from paired resamples here, so the x0 interval differs slightly from the stored one (same point estimate). "
         "The W rise shares the step-0 count W0 with x0, so sampling noise alone pushes ρ(x0) negative; x_pre has no such "
         "shared noise.", "",
         "## 1b. Gating by rejected mass 1 − J0 (exploratory)", "",
         "1 − J0 = R0/32 from the step-0 draw. F2's derivation gives a drift rate between accepted answers proportional "
         "to (1 − J), so questions with more rejected mass should diverge faster.", "",
         "| Spearman ρ | value | 95% CI |", "|---|---|---|",
         f"| 1 − J0 vs \\|Δx\\| (step 0 → 250) [`1b.spearman.rej0_vs_abs_dx`] | {f(sp['rej0_vs_abs_dx']['rho'], '+.3f')} | {fci(sp['rej0_vs_abs_dx']['ci'], '+.3f')} |",
         f"| 1 − J0 vs polarisation change [`1b.spearman.rej0_vs_pol_change`] | {f(sp['rej0_vs_pol_change']['rho'], '+.3f')} | {fci(sp['rej0_vs_pol_change']['ci'], '+.3f')} |",
         f"| reference, no training: 1 − J0 vs \\|x0 − x_pre\\| [`1b.spearman.ref_rej0_vs_abs_x0_minus_xpre`] | {f(sp['ref_rej0_vs_abs_x0_minus_xpre']['rho'], '+.3f')} | {fci(sp['ref_rej0_vs_abs_x0_minus_xpre']['ci'], '+.3f')} |",
         f"| reference, no training: 1 − J0 vs polarisation (step-0 minus pre-screen) [`1b.spearman.ref_rej0_vs_pol_x0_minus_pre`] | {f(sp['ref_rej0_vs_pol_x0_minus_pre']['rho'], '+.3f')} | {fci(sp['ref_rej0_vs_pol_x0_minus_pre']['ci'], '+.3f')} |", "",
         "The reference rows compare two independent draws from the untrained policy. When C + W is small, x is noisy, so "
         "|Δx| grows with 1 − J0 even without training; the reference rows estimate that noise.", "",
         f"Δx ~ x_pre fitted separately above and below the median 1 − J0 ({f(b['median_rej0'])}; {b['split_rule']}) [`1b.split_fits`]:", "",
         "| half | n | mean 1 − J0 | slope | 95% CI | mean \\|Δx\\| |", "|---|---|---|---|---|---|",
         f"| high 1 − J0 | {sf['high_rej0']['n']} | {f(sf['high_rej0']['mean_rej0'])} | {f(sf['high_rej0']['slope'], '+.3f')} | {fci(sf['high_rej0']['ci_slope'], '+.3f')} | {f(sf['high_rej0']['mean_abs_dx'])} |",
         f"| low 1 − J0 | {sf['low_rej0']['n']} | {f(sf['low_rej0']['mean_rej0'])} | {f(sf['low_rej0']['slope'], '+.3f')} | {fci(sf['low_rej0']['ci_slope'], '+.3f')} | {f(sf['low_rej0']['mean_abs_dx'])} |", "",
         "## 1c. Freeze timing (exploratory)", "",
         f"Definition: {c['definition']}. {c['robust_rule'][0].upper() + c['robust_rule'][1:]}.", "",
         f"Of {o['n_train']} training questions, {c['n_frozen']} end frozen and {c['n_not_frozen']} do not; {c['n_robust']} freezes "
         f"are robust ({', '.join(f'{v} {k}' for k, v in c['robust_kinds'].items())}) [`1c`]. Among the robust freezes, Spearman of "
         f"freeze step vs x_pre {f(c['spearman_xpre_vs_freeze_step_robust']['rho'], '+.3f')} "
         f"{fci(c['spearman_xpre_vs_freeze_step_robust']['ci'], '+.3f')}, vs |x_pre| "
         f"{f(c['spearman_abs_xpre_vs_freeze_step_robust']['rho'], '+.3f')} {fci(c['spearman_abs_xpre_vs_freeze_step_robust']['ci'], '+.3f')}.", "",
         "Does the race freeze? C / (C + W) at freeze against the step-250 draw, as a mean absolute difference (MAD). "
         "Reference: the same MAD between the step-0 and step-250 draws:", "",
         "| set | n | MAD, freeze group vs 250 | MAD, pooled frozen run vs 250 | reference MAD, step 0 vs 250 |", "|---|---|---|---|---|",
         f"| all frozen | {m['n']} | {f(m['mad_freeze_vs_250'])} {fci(m['ci'])} | {f(m['mad_tailpooled_vs_250'])} {fci(m['ci_tail'])} | {f(m['ref_mad_step0_vs_250'])} {fci(m['ci_ref'])} |",
         f"| robust | {mr['n']} | {f(mr['mad_freeze_vs_250'])} {fci(mr['ci'])} | {f(mr['mad_tailpooled_vs_250'])} {fci(mr['ci_tail'])} | {f(mr['ref_mad_step0_vs_250'])} {fci(mr['ci_ref'])} |", "",
         f"The freeze group has 8 samples, so its share carries binomial noise of its own. Robust freezes happen at steps "
         f"{c['robust_freeze_step_range'][0]}–{c['robust_freeze_step_range'][1]}. The other freezes happen at steps "
         f"{c['nonrobust_freeze_step_range'][0]}–{c['nonrobust_freeze_step_range'][1]}, where 'at freeze' and 'at step 250' are "
         f"nearly the same time [`1c.*_freeze_step_range`]. {c['note']}", "",
         "## 1d. Power for the Fit 1 slope (exploratory)", "",
         "Assumptions: " + "; ".join(d["assumptions"]) + ".", "",
         f"Fit 1: slope {f(d['fit1_slope'], '+.3f')}, residual SD {f(d['residual_sd'])}. At n = 32 the t-interval is "
         f"{fci(d['t_interval_n32'], '+.3f')} against the bootstrap interval {fci(d['bootstrap_interval_n32'], '+.3f')} "
         f"(`runC_analysis.json`) [`1d`]. Simulated power at n = 32: " + ", ".join(k + " " + f(v, ".2f") for k, v in d["power_at_n32"].items()) + ".", "",
         "| scenario | smallest n with power ≥ 0.8 (grid step 8) |", "|---|---|"]
    for k, lab in (("b_hat_normal", "slope = Fit 1 estimate, normal errors"),
                   ("b_hat_resampled_residuals", "slope = Fit 1 estimate, resampled residuals"),
                   ("half_b_hat_normal", "slope = half the estimate, normal errors")):
        ns = d["n_star"][k]
        L.append(f"| {lab} | {ns if ns else '> ' + str(max(d['grid']))} |")
    bc = d["bootstrap_check"]
    L += ["", f"Check at n = {bc['n']} with the percentile pairs bootstrap instead of the t-interval: power {f(bc['power'], '.2f')} "
          f"[`1d.bootstrap_check`]. The estimate itself is uncertain: its bootstrap CI runs from "
          f"{f(d['bootstrap_interval_n32'][0], '+.3f')} to {f(d['bootstrap_interval_n32'][1], '+.3f')}, so the required n could be "
          "much larger (true slope near 0) or smaller (true slope near the upper bound).", ""]
    with open(os.path.join(OUT, "README.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

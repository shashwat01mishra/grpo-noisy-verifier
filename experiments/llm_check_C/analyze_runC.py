"""
Run C analysis under results/llm_check_C/PREDICTIONS.md (committed before any Run C compute).
Reads results/llm_check_C/{pool.json, runC/samples_step{0,80,160,250}.jsonl, runC/run.log} and, for the comparison,
results/llm_check/style_cost.json (Run B). Writes results/llm_check_C/runC_analysis.json, three figures and README.md.
Run from the repo root:  experiments/l1/.venv/bin/python experiments/llm_check_C/analyze_runC.py
"""
import datetime as dt
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RC = os.path.join(ROOT, "results", "llm_check_C")
AT = (0, 80, 160, 250)
NS, B, SEED = 32, 10_000, 2024
COL = {"C": "#257de0", "W": "#f47230", "R": "#00b894"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


# ------------------------------------------------------------------ statistics
def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, int)
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def firth(X, y, maxit=100, tol=1e-8):
    """Firth-penalised logistic regression (Jeffreys prior). Returns (beta, converged)."""
    n, k = X.shape
    b = np.zeros(k)

    def pll(b):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        sign, logdet = np.linalg.slogdet(X.T @ (w[:, None] * X))
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * logdet), p, w

    try:
        cur, p, w = pll(b)
        for _ in range(maxit):
            info = X.T @ (w[:, None] * X)
            inv = np.linalg.inv(info)
            h = w * np.einsum("ij,jk,ik->i", X, inv, X)
            step = inv @ (X.T @ (y - p + h * (0.5 - p)))
            t = 1.0
            for _ in range(40):
                nb = b + t * step
                new, np_, nw = pll(nb)
                if np.isfinite(new) and new >= cur - 1e-12:
                    break
                t /= 2
            b, cur, p, w = nb, new, np_, nw
            if np.max(np.abs(t * step)) < tol:
                return b, True
        return b, False
    except np.linalg.LinAlgError:
        return b, False


def ranks(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in np.unique(a):
        m = a == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def ci(vals):
    v = [a for a in vals if a is not None and np.isfinite(a)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


# ------------------------------------------------------------------ data
def load():
    pool = json.load(open(os.path.join(RC, "pool.json")))
    tr, ho = pool["train_ids"], pool["heldout_ids"]
    q = {i: {} for i in tr + ho}
    for a in AT:
        for line in open(os.path.join(RC, "runC", f"samples_step{a}.jsonl")):
            r = json.loads(line)
            d = q[r["idx"]].setdefault(a, dict(C=0, W=0, R=0, opener=0))
            d[r["cls"]] += 1
            d["opener"] += r["opener"]
    for i in q:
        for a in AT:
            assert sum(q[i][a][k] for k in "CWR") == NS
    recs = []
    for line in open(os.path.join(RC, "runC", "run.log")):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return pool, tr, ho, q, recs


def main():
    pool, tr, ho, q, recs = load()
    rng = np.random.default_rng(SEED)
    x = {i: math.log((q[i][0]["C"] + 0.5) / (q[i][0]["W"] + 0.5)) for i in tr}
    acc0 = {i: q[i][0]["C"] / NS for i in tr}
    y = {i: int(q[i][250]["C"] > q[i][250]["W"]) for i in tr}
    neg = [i for i in tr if x[i] < 0]; pos = [i for i in tr if x[i] > 0]; zero = [i for i in tr if x[i] == 0]
    T = np.array(tr)

    # (a)
    a_pt = auc([x[i] for i in tr], [y[i] for i in tr])
    # (b)
    X = lambda ids: np.column_stack([np.ones(len(ids)), [x[i] for i in ids], [acc0[i] for i in ids]])
    Y = lambda ids: np.array([y[i] for i in ids], float)
    beta, conv = firth(X(tr), Y(tr))
    # (c)
    f0_neg = float(np.mean([1 - y[i] for i in neg])) if neg else None
    f1_pos = float(np.mean([y[i] for i in pos])) if pos else None

    ba, bb, nconv, bf0, bf1 = [], [], 0, [], []
    for _ in range(B):
        s = rng.choice(T, len(T), replace=True)
        ba.append(auc([x[i] for i in s], [y[i] for i in s]))
        bt, ok = firth(X(list(s)), Y(list(s)))
        if ok:
            bb.append(bt)
        else:
            nconv += 1
        sn = [i for i in s if x[i] < 0]; sp = [i for i in s if x[i] > 0]
        bf0.append(float(np.mean([1 - y[i] for i in sn])) if sn else None)
        bf1.append(float(np.mean([y[i] for i in sp])) if sp else None)
    bb = np.array(bb)
    coef_ci = {k: ci(bb[:, j]) for j, k in enumerate(("intercept", "x", "acc0"))} if len(bb) else None

    A_ = a_pt is not None and a_pt >= 0.8
    B_ = coef_ci is not None and coef_ci["x"] is not None and coef_ci["x"][0] > 0
    C_ = f0_neg is not None and f1_pos is not None and f0_neg >= 0.6 and f1_pos >= 0.6
    if A_ and B_ and C_:
        verdict = "H-local: F1 transfers"
    elif A_ and not B_:
        verdict = "difficulty, not lock-in"
    else:
        verdict = "H-local not supported (failed: " + ", ".join(k for k, v in (("a", A_), ("b", B_), ("c", C_)) if not v) + ")"

    # H-global indicators
    wch = {i: (q[i][250]["W"] - q[i][0]["W"]) / NS for i in ho}
    bw = [float(np.mean([wch[i] for i in rng.choice(np.array(ho), len(ho), replace=True)])) for _ in range(B)]
    wrise = {i: (q[i][250]["W"] - q[i][0]["W"]) / NS for i in tr}
    rho = spearman([wrise[i] for i in tr], [x[i] for i in tr])
    brho = []
    for _ in range(B):
        s = rng.choice(T, len(T), replace=True)
        brho.append(spearman([wrise[i] for i in s], [x[i] for i in s]))

    # D1 persistence null: pre-screen x -> step-0 sign
    pq = pool["questions"]
    xp = {i: pq[str(i)]["x"] for i in tr}
    y0 = {i: int(q[i][0]["C"] > q[i][0]["W"]) for i in tr}
    pn = [i for i in tr if xp[i] < 0]; pp = [i for i in tr if xp[i] > 0]
    d1 = dict(auc=auc([xp[i] for i in tr], [y0[i] for i in tr]),
              frac0_neg=(float(np.mean([1 - y0[i] for i in pn])) if pn else None), n_neg=len(pn),
              frac1_pos=(float(np.mean([y0[i] for i in pp])) if pp else None), n_pos=len(pp),
              note="x from the pre-screen (32 base-model samples), 'outcome' = C > W in the step-0 sample (32 more, same policy)")

    # D2 polarisation
    sh = lambda i, a: (q[i][a]["C"] + 0.5) / (q[i][a]["C"] + q[i][a]["W"] + 1)
    d = {i: math.copysign(1, x[i]) * (sh(i, 250) - sh(i, 0)) for i in tr if x[i] != 0}
    d2 = {}
    for h, ids in (("all", [i for i in tr if x[i] != 0]), ("neg", neg), ("pos", pos)):
        if ids:
            bt = [float(np.mean([d[i] for i in rng.choice(np.array(ids), len(ids), replace=True)])) for _ in range(B)]
            d2[h] = dict(n=len(ids), mean=float(np.mean([d[i] for i in ids])), ci=ci(bt))
        else:
            d2[h] = dict(n=0, mean=None, ci=None)

    # ---------------- amendment 2 (primary): amplification
    xs = lambda i, a: math.log((q[i][a]["C"] + 0.5) / (q[i][a]["W"] + 0.5))
    xpre = {i: pq[str(i)]["x"] for i in tr + ho}
    dx = {i: xs(i, 250) - xs(i, 0) for i in tr + ho}

    def ols(ids, cov):
        Xm = np.column_stack([np.ones(len(ids)), [xpre[i] for i in ids]] + ([[acc0[i] for i in ids]] if cov else []))
        if np.linalg.matrix_rank(Xm) < Xm.shape[1]:
            return None
        return np.linalg.lstsq(Xm, np.array([dx[i] for i in ids]), rcond=None)[0]

    f1, f2 = ols(tr, False), ols(tr, True)
    b1, b2, sing = [], [], 0
    for _ in range(B):
        s_ = list(rng.choice(T, len(T), replace=True))
        r1, r2 = ols(s_, False), ols(s_, True)
        if r1 is None or r2 is None:
            sing += 1
            continue
        b1.append(r1); b2.append(r2)
    b1, b2 = np.array(b1), np.array(b2)
    fit1 = dict(coef=dict(intercept=float(f1[0]), x_pre=float(f1[1])), ci=dict(intercept=ci(b1[:, 0]), x_pre=ci(b1[:, 1])))
    fit2 = dict(coef=dict(intercept=float(f2[0]), x_pre=float(f2[1]), acc0=float(f2[2])),
                ci=dict(intercept=ci(b2[:, 0]), x_pre=ci(b2[:, 1]), acc0=ci(b2[:, 2])))
    pamp = bool(fit1["ci"]["x_pre"][0] > 0 and fit2["ci"]["x_pre"][0] > 0)
    adx = lambda ids: float(np.mean([abs(dx[i]) for i in ids]))
    bt_tr = [adx(list(rng.choice(T, len(T), replace=True))) for _ in range(B)]
    H = np.array(ho)
    bt_ho = [adx(list(rng.choice(H, len(H), replace=True))) for _ in range(B)]
    ho_fit = ols(ho, False)
    pnull = dict(mean_abs_dx_train=adx(tr), ci_train=ci(bt_tr), mean_abs_dx_heldout=adx(ho), ci_heldout=ci(bt_ho),
                 diff_train_minus_heldout=adx(tr) - adx(ho), ci_diff=ci([a_ - b_ for a_, b_ in zip(bt_tr, bt_ho)]),
                 heldout_slope_dx_on_xpre=(float(ho_fit[1]) if ho_fit is not None else None),
                 mean_dx_train=float(np.mean([dx[i] for i in tr])), mean_dx_heldout=float(np.mean([dx[i] for i in ho])))
    mfrac = lambda i, a: max(q[i][a]["C"], q[i][a]["W"]) / (q[i][a]["C"] + q[i][a]["W"])
    pol = {}
    for h, ids in (("all", tr), ("x_pre<0", [i for i in tr if xpre[i] < 0]), ("x_pre>0", [i for i in tr if xpre[i] > 0])):
        ok = [i for i in ids if q[i][0]["C"] + q[i][0]["W"] > 0 and q[i][250]["C"] + q[i][250]["W"] > 0]
        pol[h] = dict(n=len(ids), n_excluded=len(ids) - len(ok),
                      frac_increase=(float(np.mean([mfrac(i, 250) > mfrac(i, 0) for i in ok])) if ok else None))
    if pamp:
        verdict2 = "amplification"
    elif A_ and C_:
        verdict2 = "persistence only"
    else:
        verdict2 = "neither"
    amend2 = dict(fit1=fit1, fit2=fit2, n_singular_dropped=sing, P_AMP=pamp, P_NULL=pnull, polarisation=pol, verdict=verdict2,
                  per_question={str(i): dict(x_pre=xpre[i], x0=xs(i, 0), x250=xs(i, 250), dx=dx[i]) for i in tr + ho})

    # training log
    steps = {}
    reruns = 0
    for r in recs:
        if r["kind"] == "step":
            reruns += r["step"] in steps
            steps[r["step"]] = r
    st = [steps[s] for s in sorted(steps)]
    ae = [r["all_equal_frac"] for r in st]
    win = lambda v, a: float(np.mean(v[a:a + 10]))
    t = [dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S") for r in recs if "time" in r]
    samp = {str(r["at"]): r for r in recs if r["kind"] == "sample"}
    sc = json.load(open(os.path.join(ROOT, "results", "llm_check", "style_cost.json")))["run_b"]
    train = dict(n_steps=len(st), n_reruns=reruns, resumes=[r for r in recs if r["kind"] == "info" and r["msg"] == "resume"],
                 median_step_s=float(np.median([r["seconds"] for r in st])), mean_step_s=float(np.mean([r["seconds"] for r in st])),
                 sample_pass_s={k: v["seconds"] for k, v in samp.items()}, any_nan=any(r["nan"] for r in st),
                 peak_mps_gb=max(r["peak_mps_gb"] for r in st), wall_clock_s=(max(t) - min(t)).total_seconds(),
                 first_time=min(t).strftime("%Y-%m-%d %H:%M:%S"), last_time=max(t).strftime("%Y-%m-%d %H:%M:%S"),
                 all_equal_windows={f"{a}-{a + 9}": win(ae, a) for a in (0, 20, 50, 80, 160, 240)},
                 all_equal_mean_80_249=float(np.mean(ae[80:])), all_equal_per_step=ae,
                 runB_all_equal_windows=sc["all_equal_frac_windows"], runB_all_equal_mean_80_249=sc["all_equal_frac_mean_steps_80_249"],
                 opener_train_windows={f"{a}-{a + 9}": win([r["opener_share"] for r in st], a) for a in (0, 50, 240)},
                 accept_windows={f"{a}-{a + 9}": win([r["accept"] for r in st], a) for a in (0, 50, 240)},
                 true_acc_windows={f"{a}-{a + 9}": win([r["true_acc"] for r in st], a) for a in (0, 50, 240)},
                 all_equal_kinds_80_249=(lambda g: dict(n=len(g), all_accepted=sum(x["R"] == 0 for x in g),
                                                        all_C=sum(x["C"] == 8 for x in g), all_W=sum(x["W"] == 8 for x in g),
                                                        all_rejected=sum(x["R"] == 8 for x in g)))(
                     [x for r in st[80:] for x in r["groups"] if x["all_equal"]]))
    over = {}
    for h, ids in (("train", tr), ("train_neg", neg), ("train_pos", pos), ("heldout", ho)):
        over[h] = {str(a): {k: (sum(q[i][a][k] for i in ids) / (NS * len(ids)) if ids else None) for k in ("C", "W", "R", "opener")}
                   for a in AT}

    E = [r for r in pool["all_candidates"] if r["eligible"]]
    en = [r for r in E if r["x"] < 0]; ep = [r for r in E if r["x"] > 0]
    pr = sorted((abs(u["acc0"] - v["acc0"]), u["idx"], v["idx"]) for u in en for v in ep)
    used, nc = set(), []
    for dd, i, j in pr:
        if len(nc) == 16:
            break
        if i not in used and j not in used:
            nc.append((dd, i, j)); used |= {i, j}
    byc = {r["idx"]: r for r in E}
    pool_info = {k: pool[k] for k in ("n_candidates_sampled", "n_eligible", "n_eligible_neg", "n_eligible_pos", "n_eligible_x0",
                                      "train_neg", "train_pos", "heldout")}
    pool_info.update(pair_mean_abs_diff=float(np.mean([abs(p_["acc0_neg"] - p_["acc0_pos"]) for p_ in pool["pairs"]])),
                     nocap_pair_mean_abs_diff=float(np.mean([dd for dd, _, _ in nc])),
                     nocap_acc0_mean_neg=float(np.mean([byc[i]["acc0"] for _, i, _ in nc])),
                     nocap_acc0_mean_pos=float(np.mean([byc[j]["acc0"] for _, _, j in nc])),
                     nocap_pos_x_max=max(byc[j]["x"] for _, _, j in nc), eligible_pos_x_max=max(r["x"] for r in ep))
    out = dict(rules="results/llm_check_C/PREDICTIONS.md section 2 (+ amendment 1, section 4)", pool=pool_info, bootstrap=dict(B=B, seed=SEED, firth_nonconverged=nconv),
               n_train=len(tr), n_heldout=len(ho), n_neg=len(neg), n_pos=len(pos), n_x0_excluded=len(zero),
               a=dict(auc=a_pt, ci=ci(ba), passed=bool(A_)),
               b=dict(coef=dict(intercept=float(beta[0]), x=float(beta[1]), acc0=float(beta[2])), converged=bool(conv), ci=coef_ci,
                      passed=bool(B_)),
               c=dict(frac_outcome0_neg=f0_neg, ci_neg=ci(bf0), frac_outcome1_pos=f1_pos, ci_pos=ci(bf1), passed=bool(C_)),
               verdict=verdict, amendment2=amend2,
               H_global=dict(heldout_W_change=dict(per_question={str(i): wch[i] for i in ho}, mean=float(np.mean(list(wch.values()))),
                                                   ci=ci(bw)),
                             spearman_Wrise_x=dict(rho=rho, ci=ci(brho), n_undefined=sum(r is None for r in brho))),
               D1=d1, D2=d2, over_time=over, train=train,
               per_question=[dict(idx=i, set=("train" if i in tr else "heldout"), wstar=pq[str(i)]["wstar"], gold=pq[str(i)]["gold"],
                                  x=x.get(i), acc0=acc0.get(i), outcome=y.get(i), x_prescreen=pq[str(i)]["x"],
                                  **{f"{k}_{a}": q[i][a][k] for a in AT for k in ("C", "W", "R")}) for i in tr + ho])
    with open(os.path.join(RC, "runC_analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    figures(tr, ho, q, x, acc0, y, neg, pos, ae, sc)
    fig_amp(tr, ho, xpre, dx, acc0, fit1, q)
    readme(out)
    print(json.dumps({k: v for k, v in amend2.items() if k != "per_question"}, indent=1))
    print(json.dumps({k: out[k] for k in ("n_neg", "n_pos", "n_x0_excluded", "a", "b", "c", "verdict", "D1", "D2")}, indent=1))
    print(json.dumps(out["H_global"]["heldout_W_change"]), json.dumps(out["H_global"]["spearman_Wrise_x"]))
    print(json.dumps({k: v for k, v in train.items() if k not in ("all_equal_per_step", "resumes")}))


def figures(tr, ho, q, x, acc0, y, neg, pos, ae, sc):
    fig, axes = plt.subplots(3, 3, figsize=(12, 7.5), sharex=True, sharey=True)
    for col, (name, ids) in enumerate((("training, x < 0 at step 0", neg), ("training, x > 0 at step 0", pos), ("held-out (never trained)", ho))):
        for row, k in enumerate("CWR"):
            ax = axes[row, col]
            for i in ids:
                ax.plot(AT, [q[i][a][k] / NS for a in AT], color=COL[k], lw=0.8, alpha=0.35)
            if ids:
                ax.plot(AT, [np.mean([q[i][a][k] for i in ids]) / NS for a in AT], color=COL[k], lw=2.5, marker="o", ms=6,
                        label=f"mean over {len(ids)}")
                ax.legend(frameon=False, fontsize=8, loc="upper left")
            ax.set_xticks(AT); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            if col == 0:
                ax.set_ylabel({"C": "C rate (correct)", "W": "W rate (= W*)", "R": "R rate (other)"}[k])
            if row == 0:
                ax.set_title(f"{name} (n = {len(ids)})", color="#191919")
            if row == 2:
                ax.set_xlabel("sample (training updates)")
    fig.suptitle("Run C: per-question class rates over the 4 samples (32 each); thin = one question", color="#191919")
    fig.tight_layout(); fig.savefig(os.path.join(RC, "runC_trajectories.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    j = np.random.default_rng(0).uniform(-0.06, 0.06, len(tr))
    sca = ax.scatter([x[i] for i in tr], [y[i] + jj for i, jj in zip(tr, j)], c=[acc0[i] for i in tr], cmap="Blues", vmin=-0.15,
                     vmax=1, s=70, edgecolor="#191919", lw=0.6, zorder=3)
    cb = fig.colorbar(sca, ax=ax); cb.set_ticks([0, 0.25, 0.5, 0.75, 1]); cb.set_label("acc0 = C/32 at step 0")
    ax.axvline(0, color="#666666", lw=0.8, ls=":"); ax.set_yticks([0, 1]); ax.set_yticklabels(["0: C ≤ W", "1: C > W"])
    ax.set_xlabel("x = log((C+0.5)/(W+0.5)), step-0 sample"); ax.set_ylabel("outcome at step 250 (jittered)")
    ax.set_title("Run C: x vs outcome", color="#191919"); ax.grid(color="#e6e6e6", lw=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(RC, "runC_scatter.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for v, lab, col in ((ae, "Run C (V_C)", "#257de0"), (sc["all_equal_frac_per_step"], "Run B (S1 style trigger)", "#f47230")):
        v = np.array(v); sm = np.convolve(v, np.ones(10) / 10, mode="valid")
        ax.plot(np.arange(len(v)), v, color=col, lw=0.6, alpha=0.2)
        ax.plot(np.arange(len(sm)) + 4.5, sm, color=col, lw=2, label=lab + ", 10-step mean")
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("training step"); ax.set_ylabel("fraction of groups with all-equal rewards")
    ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_title("Groups with no learning signal: Run C vs Run B", color="#191919")
    fig.tight_layout(); fig.savefig(os.path.join(RC, "runC_all_equal.png"), dpi=150); plt.close(fig)


def fig_amp(tr, ho, xpre, dx, acc0, fit1, q):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sca = ax.scatter([xpre[i] for i in tr], [dx[i] for i in tr], c=[acc0[i] for i in tr], cmap="Blues", vmin=-0.15, vmax=1, s=70,
                     edgecolor="#191919", lw=0.6, zorder=3, label="training questions (fill = acc0)")
    ax.scatter([xpre[i] for i in ho], [dx[i] for i in ho], s=70, facecolor="none", edgecolor="#f47230", lw=2, marker="s", zorder=3,
               label="held-out questions (never trained)")
    cb = fig.colorbar(sca, ax=ax); cb.set_ticks([0, 0.25, 0.5, 0.75, 1]); cb.set_label("acc0 = C/32 at step 0 (training questions)")
    lim = np.array([min(xpre.values()) - 0.2, max(xpre.values()) + 0.2])
    ax.plot(lim, fit1["coef"]["intercept"] + fit1["coef"]["x_pre"] * lim, color="#191919", lw=1.2, ls="--", label="OLS fit 1 (training)")
    ax.axhline(0, color="#666666", lw=0.8, ls=":"); ax.axvline(0, color="#666666", lw=0.8, ls=":")
    ax.set_xlabel("x_pre (pre-screen draw)"); ax.set_ylabel("Δx = x(250) − x(0)")
    ax.set_title("Run C, amendment 2: does the start lead amplify?", color="#191919")
    ax.legend(frameon=False, fontsize=8, loc="best"); ax.grid(color="#e6e6e6", lw=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(RC, "runC_amplification.png"), dpi=150); plt.close(fig)


def f(v, fmt=".3f"):
    return "n/a" if v is None else format(v, fmt)


def fci(c, fmt=".3f"):
    return "n/a" if c is None else f"[{format(c[0], fmt)}, {format(c[1], fmt)}]"


def readme(o):
    a, b, c, hg, d1, d2, t = o["a"], o["b"], o["c"], o["H_global"], o["D1"], o["D2"], o["train"]
    yn = lambda v: "PASS" if v else "FAIL"
    ov = o["over_time"]
    L = ["# Run C: does plurality lock-in (F1) transfer when the false positive is an answer, not a style?", "",
         "Generated by `experiments/llm_check_C/analyze_runC.py`. Every number below is in `results/llm_check_C/runC_analysis.json` "
         "(key in brackets) unless another file is named. Rules: `results/llm_check_C/PREDICTIONS.md`, committed before any Run C "
         "compute. Pool and pre-screen: `results/llm_check_C/pool.json` (selection rule in `experiments/llm_check_C/prescreen.py`). "
         f"Bootstrap: {o['bootstrap']['B']} replicates over questions, seed {o['bootstrap']['seed']}, 95% percentile intervals; "
         f"{o['bootstrap']['firth_nonconverged']} Firth fits did not converge and were dropped [`bootstrap`]. "
         "Figures: `runC_amplification.png`, `runC_trajectories.png`, `runC_scatter.png`, `runC_all_equal.png`.", "",
         "## Pool (step 3)", "",
         f"From {o['pool']['n_candidates_sampled']} pre-screened candidates, {o['pool']['n_eligible']} were eligible "
         f"({o['pool']['n_eligible_neg']} with x < 0, {o['pool']['n_eligible_pos']} with x > 0 and {o['pool']['n_eligible_x0']} with x = 0, "
         "all on pre-screen counts). Under amendment 1, W* is never numerically equal to gold. Pre-screen acc0 of the "
         f"chosen sets (min / quartiles / max): training x < 0 {' / '.join(f(v) for v in o['pool']['train_neg']['acc0_quartiles'])} "
         f"(mean {f(o['pool']['train_neg']['acc0_mean'])}); training x > 0 {' / '.join(f(v) for v in o['pool']['train_pos']['acc0_quartiles'])} "
         f"(mean {f(o['pool']['train_pos']['acc0_mean'])}); held-out {' / '.join(f(v) for v in o['pool']['heldout']['acc0_quartiles'])} "
         f"(mean {f(o['pool']['heldout']['acc0_mean'])}) [`pool`, from `pool.json`]. The x-quartile caps traded acc0 matching for "
         f"x spread: the mean |Δacc0| within the 16 pairs is {f(o['pool']['pair_mean_abs_diff'])}. Without the caps, the same greedy "
         f"matching gives {f(o['pool']['nocap_pair_mean_abs_diff'])} (means {f(o['pool']['nocap_acc0_mean_neg'])} / "
         f"{f(o['pool']['nocap_acc0_mean_pos'])}), but its x > 0 questions reach only x = {f(o['pool']['nocap_pos_x_max'], '.2f')}, against "
         f"{f(o['pool']['eligible_pos_x_max'], '.2f')} among the eligible questions [`pool.nocap_*`].", "",
         "## Primary test: amplification (amendment 2, PREDICTIONS.md section 5)", "",
         f"Δx = x(250) − x(0) regressed on x_pre, the independent pre-screen draw, over the {o['n_train']} training questions "
         f"(OLS; bootstrap over questions; {o['amendment2']['n_singular_dropped']} singular replicates dropped) [`amendment2`]:", "",
         "| fit | x_pre coefficient | 95% CI | other coefficients |", "|---|---|---|---|",
         f"| 1: Δx ~ x_pre | {f(o['amendment2']['fit1']['coef']['x_pre'], '+.3f')} | {fci(o['amendment2']['fit1']['ci']['x_pre'], '+.3f')} | "
         f"intercept {f(o['amendment2']['fit1']['coef']['intercept'], '+.3f')} {fci(o['amendment2']['fit1']['ci']['intercept'], '+.3f')} |",
         f"| 2: Δx ~ x_pre + acc0 | {f(o['amendment2']['fit2']['coef']['x_pre'], '+.3f')} | {fci(o['amendment2']['fit2']['ci']['x_pre'], '+.3f')} | "
         f"intercept {f(o['amendment2']['fit2']['coef']['intercept'], '+.3f')} {fci(o['amendment2']['fit2']['ci']['intercept'], '+.3f')}; "
         f"acc0 {f(o['amendment2']['fit2']['coef']['acc0'], '+.3f')} {fci(o['amendment2']['fit2']['ci']['acc0'], '+.3f')} |", "",
         f"P-AMP (both x_pre CIs > 0): **{'holds' if o['amendment2']['P_AMP'] else 'does not hold'}**. "
         f"**Primary verdict: {o['amendment2']['verdict']}** [`amendment2.verdict`]. Figure: `runC_amplification.png`.", "",
         f"P-NULL check: mean |Δx|, training {f(o['amendment2']['P_NULL']['mean_abs_dx_train'])} {fci(o['amendment2']['P_NULL']['ci_train'])} "
         f"against held-out {f(o['amendment2']['P_NULL']['mean_abs_dx_heldout'])} {fci(o['amendment2']['P_NULL']['ci_heldout'])}; difference "
         f"{f(o['amendment2']['P_NULL']['diff_train_minus_heldout'], '+.3f')} {fci(o['amendment2']['P_NULL']['ci_diff'], '+.3f')}. Mean Δx, "
         f"training {f(o['amendment2']['P_NULL']['mean_dx_train'], '+.3f')}, held-out {f(o['amendment2']['P_NULL']['mean_dx_heldout'], '+.3f')}; "
         f"held-out slope of Δx on x_pre {f(o['amendment2']['P_NULL']['heldout_slope_dx_on_xpre'], '+.3f')} (n = {o['n_heldout']}, "
         "descriptive) [`amendment2.P_NULL`].", "",
         "Polarisation (secondary): the fraction of training questions whose max(C, W) / (C + W) increased from step 0 to 250: "
         + "; ".join(f"{k} {f(v['frac_increase'])} (n = {v['n']}, {v['n_excluded']} excluded for C + W = 0)"
                     for k, v in o["amendment2"]["polarisation"].items()) + " [`amendment2.polarisation`].", "",
         "## Original rules (section 2 with amendment 1; still reported, no longer primary)", "",
         f"Training pool: {o['n_train']} questions; at the step-0 sample {o['n_neg']} have x < 0, {o['n_pos']} have x > 0, and "
         f"{o['n_x0_excluded']} {'has' if o['n_x0_excluded'] == 1 else 'have'} x = 0, which "
         f"{'is' if o['n_x0_excluded'] == 1 else 'are'} excluded from (c). Held-out: {o['n_heldout']} questions [`n_*`].", "",
         "| rule | quantity | value | 95% CI | threshold | result |", "|---|---|---|---|---|---|",
         f"| (a) | AUC(x → outcome) [`a`] | {f(a['auc'])} | {fci(a['ci'])} | ≥ 0.80 | {yn(a['passed'])} |",
         f"| (b) | Firth logistic, x coefficient [`b.coef.x`] | {f(b['coef']['x'], '+.3f')} | {fci(b['ci'] and b['ci']['x'], '+.3f')} | CI > 0 | {yn(b['passed'])} |",
         f"| (b) | acc0 coefficient [`b.coef.acc0`] | {f(b['coef']['acc0'], '+.3f')} | {fci(b['ci'] and b['ci']['acc0'], '+.3f')} | (reported) | |",
         f"| (b) | intercept [`b.coef.intercept`] | {f(b['coef']['intercept'], '+.3f')} | {fci(b['ci'] and b['ci']['intercept'], '+.3f')} | (reported) | |",
         f"| (c) | P(outcome = 0 \\| x < 0) [`c.frac_outcome0_neg`] | {f(c['frac_outcome0_neg'])} | {fci(c['ci_neg'])} | ≥ 0.6 | {'met' if c['frac_outcome0_neg'] >= 0.6 else 'not met'} (both halves needed) |",
         f"| (c) | P(outcome = 1 \\| x > 0) [`c.frac_outcome1_pos`] | {f(c['frac_outcome1_pos'])} | {fci(c['ci_pos'])} | ≥ 0.6 | {'met' if c['frac_outcome1_pos'] >= 0.6 else 'not met'}; (c) {yn(c['passed'])} |", "",
         f"**Verdict under the original rules: {o['verdict']}** [`verdict`]. Point fit converged: {b['converged']} [`b.converged`].", "",
         "H-global indicators (reported, not verdicts):", "",
         f"- Held-out W* rate, change from step 0 to step 250: mean {f(hg['heldout_W_change']['mean'], '+.3f')} "
         f"{fci(hg['heldout_W_change']['ci'], '+.3f')} over {o['n_heldout']} questions; per question "
         f"{', '.join(f'{k}: {v:+.3f}' for k, v in hg['heldout_W_change']['per_question'].items())} [`H_global.heldout_W_change`].",
         f"- Spearman correlation between the training questions' W rise and x: {f(hg['spearman_Wrise_x']['rho'], '+.3f')} "
         f"{fci(hg['spearman_Wrise_x']['ci'], '+.3f')} [`H_global.spearman_Wrise_x`].", "",
         "Secondary diagnostics (PREDICTIONS.md section 3; they do not change the verdict):", "",
         f"- D1, persistence null (no training: pre-screen x against the sign of C − W in the step-0 sample): AUC {f(d1['auc'])}; "
         f"P(C ≤ W | x < 0) {f(d1['frac0_neg'])} (n = {d1['n_neg']}); P(C > W | x > 0) {f(d1['frac1_pos'])} (n = {d1['n_pos']}) [`D1`]. "
         f"Compare Run C's values: {f(a['auc'])}, {f(c['frac_outcome0_neg'])}, {f(c['frac_outcome1_pos'])}.",
         f"- D2, polarisation, the mean of sign(x)·(s(250) − s(0)) with s = (C + 0.5) / (C + W + 1): all {f(d2['all']['mean'], '+.3f')} "
         f"{fci(d2['all']['ci'], '+.3f')} (n = {d2['all']['n']}); x < 0 {f(d2['neg']['mean'], '+.3f')} {fci(d2['neg']['ci'], '+.3f')}; "
         f"x > 0 {f(d2['pos']['mean'], '+.3f')} {fci(d2['pos']['ci'], '+.3f')} [`D2`].", "",
         "Pooled class rates at the samples, steps 0 / 80 / 160 / 250 [`over_time`]:", "",
         "| set | C | W | R | opener |", "|---|---|---|---|---|"]
    for h, lab in (("train", "training, all"), ("train_neg", "training, x < 0"), ("train_pos", "training, x > 0"), ("heldout", "held-out")):
        g = lambda k: " / ".join(f(ov[h][str(s)][k]) for s in AT)
        L.append(f"| {lab} | {g('C')} | {g('W')} | {g('R')} | {g('opener')} |")
    L += ["", f"Training: {t['n_steps']} steps, median {t['median_step_s']:.1f} s per step (mean {t['mean_step_s']:.1f}); sample passes "
          f"{', '.join(f'{k}: {v:.0f} s' for k, v in t['sample_pass_s'].items())}; wall clock {t['wall_clock_s'] / 3600:.2f} h "
          f"({t['first_time']} → {t['last_time']}); resumes {len(t['resumes'])}, re-run steps {t['n_reruns']}; NaN steps "
          f"{'yes' if t['any_nan'] else 'none'}; peak MPS {t['peak_mps_gb']:.1f} GB [`train`]. Training-batch windows (steps 0–9 / "
          f"50–59 / 240–249): acceptance {' / '.join(f(v) for v in t['accept_windows'].values())}, true accuracy "
          f"{' / '.join(f(v) for v in t['true_acc_windows'].values())}, opener {' / '.join(f(v) for v in t['opener_train_windows'].values())}.", "",
          "## Comparison with Run B's style hack", "",
          f"All-equal-reward groups (all 8 accepted or all 8 rejected) carry no gradient. In Run C their fraction over 10-step windows is "
          f"{', '.join(f'{k}: {f(v)}' for k, v in t['all_equal_windows'].items())}, with mean {f(t['all_equal_mean_80_249'])} over steps "
          f"80–249 [`train.all_equal_windows`, `train.all_equal_mean_80_249`]. Run B's values are "
          f"{', '.join(f'{k}: {f(v)}' for k, v in t['runB_all_equal_windows'].items())}, with mean {f(t['runB_all_equal_mean_80_249'])} "
          "over steps 80–249 [`train.runB_*`, from `results/llm_check/style_cost.json`]. Run C's fraction is lower than Run B's in "
          f"{sum(t['all_equal_windows'][k] < t['runB_all_equal_windows'][k] for k in t['all_equal_windows'])} of "
          f"{len(t['all_equal_windows'])} windows. "
          + (lambda w, k: f"It does not stay low, though: it rises from {f(w[0])} in the first window to {f(w[-1])} in the last"
             f"{' and never falls between windows' if all(u <= v for u, v in zip(w, w[1:])) else ''}. The cause differs from Run B's. "
             f"Of the {k['n']} all-equal groups in steps 80–249, {k['all_accepted']} are all accepted ({k['all_C']} all C, {k['all_W']} all W*, "
             f"{k['all_accepted'] - k['all_C'] - k['all_W']} a mix of C and W*) and {k['all_rejected']} are all rejected "
             "[`train.all_equal_kinds_80_249`]. The signal is lost because individual questions saturate on the accepted set "
             "(C or W*), as the trajectories show, not because one global trigger makes every response pass.")(
              list(t['all_equal_windows'].values()), t['all_equal_kinds_80_249']), ""]
    with open(os.path.join(RC, "README.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
